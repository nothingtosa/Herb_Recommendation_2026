"""在八个连续区段上筛选校正强度，再与真实 contrast.csv 的历史配方比较。"""
from herbrec.paths import EXTERNAL_DATA
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from herbrec.models.chapter_model import indexed, corrected, estimates, recipes
from herbrec.experiments.cross_domain import ROOT, read
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.experiments.domain_experiment import compare
from herbrec.evaluation.evaluation import normalize_scores, predictions, record_f1
from herbrec.experiments.experiment import prepare_output, save_json
from herbrec.experiments.external_experiment import adapted, external_table
from herbrec.models.statistical import symptom_matrix
from herbrec.experiments.transfer_submission import read_candidate


def fast_metric(score, truth):
    # 第五名同分时按课程约定重新做稳定排序。
    ids=np.argpartition(-score,5,axis=1)[:,:6]
    s=np.take_along_axis(score,ids,axis=1)
    ties=(s[:,:5].min(axis=1)==s[:,5])
    top=ids[:,:5].copy()
    if ties.any():
        top[ties]=np.argsort(-score[ties],axis=1,kind='stable')[:,:5]
    hits=np.take_along_axis(truth,top,axis=1).sum(1)
    return float((2*hits/(5+truth.sum(1))).mean())


def proxy(corpus, f, labels, ns, nh, excluded):
    ids=sorted(labels)
    assert ids==list(range(len(ids)))
    x=symptom_matrix(f,ids,ns)
    y=make_labels(ids,labels,nh,'cpu').numpy()
    weighted=2*y/(5+y.sum(1,keepdims=True))
    valid=np.array([tuple(sorted(labels[i])) not in excluded for i in ids])
    configs=list(recipes())
    scores=[]
    for i,block in enumerate(np.array_split(np.arange(len(ids)),8)):
        keep=np.ones(len(x),bool)
        keep[block]=False
        train=np.flatnonzero(keep)
        tx=x[keep]
        profile=(tx.T@weighted[keep]+5*weighted[keep].mean(0))/(tx.sum(0)[:,None]+5)
        audit=block[valid[block]]
        q=x[audit]
        base=normalize_scores(q @ profile)
        parts=estimates(corpus,train.tolist(),block.tolist(),q,base)
        values=[fast_metric(corrected(parts,r),y[audit]) for r in configs]
        scores.append(values)
        print('fold',i,len(audit),values[0],flush=True)
    values=np.asarray(scores)
    development=values[::2].mean(0)
    pick=int(development.argmax())
    gains=(values[:,pick]-values[:,0])
    report=dict(recipes=configs,scores=scores,pick=pick,selected=configs[pick],
                fold_deltas=gains.tolist(),dev_gain=float(gains[::2].mean()),
                check_gain=float(gains[1::2].mean()),check_positive=int((gains[1::2]>0).sum()))
    print({k:v for k,v in report.items() if k not in ('recipes','scores')},flush=True)
    return report


def run(args):
    torch.set_num_threads(4)
    f,labels,test,herbs,symptoms=load_data(ROOT/'data')
    ns,nh=len(symptoms),len(herbs)
    rows=read(EXTERNAL_DATA / 'shizhen_pairs.json')['rows']
    ix=read(EXTERNAL_DATA / 'chapter_index.json')
    corpus=indexed(rows,ix['values'],ns,nh)
    ext=read(EXTERNAL_DATA / 'external_pairs.json')['pairs']
    excluded={tuple(r['y']) for r in rows}|{tuple(b) for a,b in ext}
    table=external_table(ext,ns,nh)
    out=args.output_dir
    prepare_output(out)
    report={'reference':'result_shizhen_v2/contrast.csv','index':ix['report'],
            'protocol':'Eight chronological folds with a statistical proxy, even indices tune and odds check. Exclude exact external drug sets. Historical splits reused for ensemble checks.'}
    report['proxy']=proxy(corpus,f,labels,ns,nh,excluded)
    save_json(out/'report.json',report)
    selected=report['proxy']['selected']
    alternatives={'selected':selected,
                  'index_only':{'index':1.,'global':0.,'residual':0.,'frequency':0.},
                  'weighted':{'index':1.,'global':.5,'residual':0.,'frequency':.5}}
    report['choices']=alternatives
    for part in ['tail','blocks','audit','test']:
        with np.load(ROOT/'result_external_reference'/(part+'.npz')) as z:
            train,query=z['train'].tolist(),z['query'].tolist()
            ref=normalize_scores(z['corrected'])
        assert not set(train)&set(query)
        tx=symptom_matrix(f,train,ns)
        q=symptom_matrix(f,query,ns)
        shift=adapted(q,tx,table,ref)['hybrid']
        shift[q.sum(1)==1]=0
        parts=estimates(corpus,train,query,q,ref+.25*shift)
        old=parts[0]
        report[part]={}
        if part!='test':
            y=make_labels(query,labels,nh,'cpu').numpy()
            clean=np.array([tuple(sorted(labels[i])) not in excluded for i in query])
            expected=read(ROOT/'result_shizhen_v2/report.json')[part]['contrast']['candidate']
            np.testing.assert_allclose(record_f1(old,y).mean(),expected,atol=1.e-7)
        else:
            assert query==sorted(test)
            prior=read_candidate(ROOT/report['reference'],query,nh)
            if predictions(old,query)!=prior:
                raise ValueError('无法复现 10.28% 提交')
        for name,recipe in alternatives.items():
            new=corrected(parts,recipe)
            if part!='test':
                result=compare(new,old,y,query,labels)
                result['clean']=compare(new[clean],old[clean],y[clean],np.array(query)[clean].tolist(),labels)
                print(part,name,round(result['delta'],6),round(result['clean']['delta'],6),flush=True)
            else:
                pred=predictions(new,query)
                diff=[len(set(pred[i])-set(prior[i])) for i in query]
                filename='submission.csv' if name=='selected' else name+'.csv'
                path=out/filename
                write_submission(path,pred)
                assert read_candidate(path,query,nh)==pred
                result=dict(file=filename,rows=len(query),changed=sum(i>0 for i in diff),
                            replacements=sum(diff),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                print(name,result,flush=True)
            report[part][name]=result
        save_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'result_chapter')
    run(p.parse_args())
