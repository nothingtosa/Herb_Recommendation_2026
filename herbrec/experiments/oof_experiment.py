"""三折OOF → 相似处方检索 → 门控融合 → Top-50重排序。"""
import argparse
import json
import os
from pathlib import Path
import time
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from herbrec.experiments.baseline import resolve_device
from herbrec.data.loader import load_data,make_labels,split_train,write_submission
from herbrec.evaluation.evaluation import blend_scores,evaluate,paired_bootstrap_delta,predictions,record_f1
from herbrec.experiments.experiment import prepare_output,save_json,name_vectors,model_scores
from herbrec.models.multilabel import direct_features
from herbrec.models.retrieval import PrescriptionRetriever
from herbrec.models.statistical import StatisticalRecommender
from herbrec.models.stacking import (experts,gate_features,AdaptiveGate,CandidateRanker,fit_gate,gate_predict,
                      fit_ranker,rank_features,rank_predict)
from herbrec.training.training import fit_neural

from herbrec.paths import ROOT


def folds(ids,seed,count=3):
    shuffled=np.array(ids,dtype=np.int64)
    np.random.default_rng(seed).shuffle(shuffled)
    if len(ids)<count or count<2:
        raise ValueError('折数须至少2且不超过记录数')
    return [sorted(v.tolist()) for v in np.array_split(shuffled,count)]


def contexts(stat,features,ids,expert,similarity):
    support=np.array([stat.set_counts[stat.lookup[tuple(sorted(features[u]))]]
                      if tuple(sorted(features[u])) in stat.lookup else 0 for u in ids])
    lengths=np.array([len(features[u]) for u in ids])
    return gate_features(expert,support,lengths,similarity)


def static_scores(expert,retrieval_weight):
    reference=.7*expert[:,0]+.3*expert[:,1]
    return (1-retrieval_weight)*reference+retrieval_weight*expert[:,2]


def adaptive_scores(expert,context,gate,selection,device):
    static=static_scores(expert,selection['retrieval_weight'])
    return blend_scores(static,gate_predict(gate,context,expert,device),selection['gate_weight'])


class BaseModels:
    def __init__(self,args,features,labels,herbs,symptoms,sn,hn,device):
        self.args,self.features,self.labels=args,features,labels
        self.herbs,self.symptoms,self.sn,self.hn,self.device=herbs,symptoms,sn,hn,device

    def fit(self,ids,directory):
        directory.mkdir(parents=True,exist_ok=True)
        stat=StatisticalRecommender().fit(self.features,self.labels,ids,len(self.symptoms),len(self.herbs),False)
        stat.save(directory/'statistical.npz')
        retriever=PrescriptionRetriever().fit(self.features,self.labels,ids,self.sn.numpy(),len(self.herbs))
        retriever.save(directory/'retrieval.npz')
        config=dict(self.args.neural_config,name='mlp')
        x=torch.from_numpy(direct_features(self.features,ids,len(self.symptoms))).to(self.device)
        y=make_labels(ids,self.labels,len(self.herbs),self.device)
        fit_neural(config,x,y,list(range(len(ids))),None,self.sn,self.hn,self.args.seed,
                   self.args.batch_size,self.args.base_epochs,1,directory)

    def predict(self,ids,directory):
        stat=StatisticalRecommender.load(directory/'statistical.npz')
        retrieval=PrescriptionRetriever.load(directory/'retrieval.npz')
        checkpoint=torch.load(directory/'mlp.pt',weights_only=True)
        x=torch.from_numpy(direct_features(self.features,ids,len(self.symptoms))).to(self.device)
        neural=model_scores(checkpoint,x,list(range(len(ids))),self.sn,self.hn,self.args.batch_size)
        neighbor,similarity=retrieval.predict(self.features,ids,self.device)
        expert=experts([stat.predict(self.features,ids,symptom_smoothing=1,exact_smoothing=0),neural,neighbor])
        return expert,contexts(stat,self.features,ids,expert,similarity)

    def oof(self,ids,directory):
        lookup={u:i for i,u in enumerate(ids)}
        expert=np.zeros((len(ids),3,len(self.herbs)),np.float32)
        context=np.zeros((len(ids),9),np.float32)
        assignments=np.full(len(ids),-1,np.int32)
        groups=folds(ids,self.args.seed,self.args.folds)
        manifests=[]
        for fold,heldout in enumerate(groups):
            excluded=set(heldout); train=[u for u in ids if u not in excluded]
            assert not set(train)&excluded
            path=directory/f'fold_{fold}'
            print(json.dumps({'oof_stage':str(directory),'fold':fold,'train':len(train),'predict':len(heldout)}),flush=True)
            self.fit(train,path)
            e,c=self.predict(heldout,path)
            rows=[lookup[u] for u in heldout]
            expert[rows],context[rows],assignments[rows]=e,c,fold
            manifests.append({'fold':fold,'train_ids':train,'prediction_ids':heldout})
        assert (assignments>=0).all()
        save_json(directory/'folds.json',manifests)
        np.savez_compressed(directory/'predictions.npz',user_ids=ids,fold=assignments,expert=expert,context=context)
        return expert,context


def cross_gate(context,expert,targets,epochs,args,device):
    result=np.zeros((len(context),expert.shape[2]),np.float32)
    all_rows=list(range(len(context)))
    for heldout in folds(all_rows,args.seed+7,args.folds):
        excluded=set(heldout);train=[i for i in all_rows if i not in excluded]
        model,_,_=fit_gate(context[train],expert[train],targets[train],None,device,args.seed,epochs)
        result[heldout]=gate_predict(model,context[heldout],expert[heldout],device)
    return result


def stages(expert,context,gate,ranker,selection,device):
    result={'reference':.7*expert[:,0]+.3*expert[:,1],
            'retrieval':expert[:,2], 'retrieval_blend':static_scores(expert,selection['retrieval_weight'])}
    result['adaptive']=adaptive_scores(expert,context,gate,selection,device)
    result['reranked']=rank_predict(ranker,rank_features(expert,context,result['adaptive']),
                                    selection['rank_strength'],expert.shape[2],device)
    return result


def export(directory,scores,ids):
    for name,score in scores.items():
        filename='submission.csv' if name=='reranked' else f'submission_{name}.csv'
        write_submission(directory/filename,predictions(score,ids))


def run(args):
    if min(args.base_epochs,args.gate_epochs,args.rank_epochs,args.batch_size,args.threads)<1:
        raise ValueError('轮数和批量等参数须为正')
    device=resolve_device(args.device);torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    prepare_output(args.output_dir)
    features,labels,test,herbs,symptoms=load_data(args.data_dir)
    sn,hn=name_vectors(args,herbs,symptoms)
    base=BaseModels(args,features,labels,herbs,symptoms,sn,hn,device)
    if args.predict_from:
        manifest=json.loads((args.predict_from/'ensemble.json').read_text(encoding='utf-8'))
        if manifest['herbs']!=herbs or manifest['symptoms']!=symptoms:
            raise ValueError('词表与训练模型不一致')
        state=torch.load(args.predict_from/'final/meta.pt',weights_only=True)
        gate=AdaptiveGate().to(device);gate.load_state_dict(state['gate'])
        ranker=CandidateRanker(len(herbs)).to(device);ranker.load_state_dict(state['ranker'])
        ids=sorted(test);e,c=base.predict(ids,args.predict_from/'final/base')
        export(args.output_dir,stages(e,c,gate,ranker,manifest['selection'],device),ids)
        return
    started=time.perf_counter()
    previous=json.loads((args.reference_dir/'report.json').read_text(encoding='utf-8'))
    args.neural_config=previous['best_neural']['config']
    if args.base_epochs==65:
        args.base_epochs=previous['best_neural']['best_epoch']
    development,audit=split_train(labels,.1,args.seed)
    train,val=split_train({u:labels[u] for u in development},.1,args.seed+1)
    save_json(args.output_dir/'splits.json',{'train':train,'validation':val,'audit':audit,'seed':args.seed})
    print(json.dumps({'device':str(device),'train':len(train),'validation':len(val),'audit':len(audit),'folds':args.folds}),flush=True)
    e,c=base.oof(train,args.output_dir/'oof_train')
    y=make_labels(train,labels,len(herbs),'cpu').numpy()
    base.fit(train,args.output_dir/'validation_base')
    ve,vc=base.predict(val,args.output_dir/'validation_base')
    vy=make_labels(val,labels,len(herbs),'cpu').numpy()
    retrieval_search=[{'weight':float(w),'score':float(record_f1(static_scores(ve,float(w)),vy).mean())}
                      for w in np.linspace(0,1,11)]
    selected={'retrieval_weight':max(retrieval_search,key=lambda r:r['score'])['weight']}
    gate,gate_epoch,gate_history=fit_gate(c,e,y,(vc,ve,vy),device,args.seed,args.gate_epochs)
    gate_val=gate_predict(gate,vc,ve,device)
    gate_search=[{'weight':float(w),'score':float(record_f1(blend_scores(static_scores(ve,selected['retrieval_weight']),gate_val,float(w)),vy).mean())}
                 for w in np.linspace(0,1,11)]
    selected['gate_weight']=max(gate_search,key=lambda r:r['score'])['weight']
    selected['gate_epochs']=gate_epoch
    # 排序训练不用门控在自身训练记录上的拟合输出。
    cross=cross_gate(c,e,y,gate_epoch,args,device)
    train_adaptive=blend_scores(static_scores(e,selected['retrieval_weight']),cross,selected['gate_weight'])
    val_adaptive=blend_scores(static_scores(ve,selected['retrieval_weight']),gate_val,selected['gate_weight'])
    ranker,rank_selection,rank_history=fit_ranker(rank_features(e,c,train_adaptive),y,
                                                (rank_features(ve,vc,val_adaptive),vy),device,args.seed,args.rank_epochs)
    selected.update(rank_epochs=rank_selection['epoch'],rank_strength=rank_selection['strength'])
    validation=stages(ve,vc,gate,ranker,selected,device)
    # 到此冻结选择；以下audit不参与任何超参数或轮数选择。
    ae,ac=base.predict(audit,args.output_dir/'validation_base')
    ay=make_labels(audit,labels,len(herbs),'cpu').numpy()
    audit_scores=stages(ae,ac,gate,ranker,selected,device)
    torch.save({'gate':{k:v.cpu() for k,v in gate.state_dict().items()},
                'ranker':{k:v.cpu() for k,v in ranker.state_dict().items()}},args.output_dir/'validation_meta.pt')
    seen={tuple(sorted(features[u])) for u in train}
    report={'protocol':'OOF only on train; meta fit only on OOF; cross-fit gate for rank training; validation selects all settings; audit report only',
            'limitations':['historically reused dataset, not a new external test set','base training volume differs between OOF, validation and full refit'],
            'selection':selected,'sizes':{'train':len(train),'validation':len(val),'audit':len(audit)},
            'seed':args.seed,'folds':args.folds,'base_config':args.neural_config,'base_epochs':args.base_epochs,
            'retrieval_search':retrieval_search,'gate_search':gate_search,'gate_history':gate_history,'rank_history':rank_history,
            'validation':{k:evaluate(v,vy,val,features,seen) for k,v in validation.items()},
            'audit':{k:evaluate(v,ay,audit,features,seen) for k,v in audit_scores.items()},
            'paired_comparison':paired_bootstrap_delta(audit_scores['reranked'],audit_scores['reference'],ay),
            'environment':{'torch':str(torch.__version__),'device':str(device),'cuda':torch.version.cuda}}
    save_json(args.output_dir/'report.json',report)
    for name,users,truth,values in [('validation',val,vy,validation),('audit',audit,ay,audit_scores)]:
        np.savez_compressed(args.output_dir/f'{name}_scores.npz',user_ids=users,targets=truth,**values)
    save_json(args.output_dir/'selection.json',selected)
    print(json.dumps({'selection':selected,'audit':{k:v['overall']['f1_at_5'] for k,v in report['audit'].items()}}),flush=True)
    # 方案冻结后，为全部标签重新生成OOF，再按固定轮数重训门控、排序与基础模型。
    ids=sorted(labels);fe,fc=base.oof(ids,args.output_dir/'oof_full')
    fy=make_labels(ids,labels,len(herbs),'cpu').numpy()
    final_gate,_,_=fit_gate(fc,fe,fy,None,device,args.seed,gate_epoch)
    cross=cross_gate(fc,fe,fy,gate_epoch,args,device)
    final_adaptive=blend_scores(static_scores(fe,selected['retrieval_weight']),cross,selected['gate_weight'])
    final_ranker,_,_=fit_ranker(rank_features(fe,fc,final_adaptive),fy,None,device,args.seed,selected['rank_epochs'])
    final_dir=args.output_dir/'final';final_dir.mkdir(exist_ok=True)
    torch.save({'gate':{k:v.cpu() for k,v in final_gate.state_dict().items()},
                'ranker':{k:v.cpu() for k,v in final_ranker.state_dict().items()}},final_dir/'meta.pt')
    base.fit(ids,final_dir/'base')
    manifest={'format_version':3,'selection':selected,'herbs':herbs,'symptoms':symptoms,'seed':args.seed}
    save_json(args.output_dir/'ensemble.json',manifest)
    test_ids=sorted(test);te,tc=base.predict(test_ids,final_dir/'base')
    export(args.output_dir,stages(te,tc,final_gate,final_ranker,selected,device),test_ids)
    report['elapsed_seconds']=round(time.perf_counter()-started,2)
    save_json(args.output_dir/'report.json',report)
    print(f'OOF路线完成: {args.output_dir / "submission.csv"}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name,default in [('data-dir',ROOT/'data'),('features-dir',ROOT/'features'),('reference-dir',ROOT/'result_optimized'),('output-dir',ROOT/'result_oof')]:
        p.add_argument('--'+name,type=Path,default=default)
    p.add_argument('--predict-from',type=Path)
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    for name,value in [('seed',20261210),('folds',3),('base-epochs',65),('gate-epochs',30),('rank-epochs',12),('batch-size',256),('threads',4)]:
        p.add_argument('--'+name,type=int,default=value)
    run(p.parse_args())
