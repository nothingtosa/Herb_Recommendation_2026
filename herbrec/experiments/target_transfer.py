"""在连续八折上检验用无标签症状估计药品流行度变化的可迁移性。"""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import torch

from herbrec.experiments.cross_domain import ROOT, full_scores, read
from herbrec.data.loader import load_data, write_submission, make_labels
from herbrec.experiments.domain_experiment import compare
from herbrec.evaluation.evaluation import predictions, record_f1
from herbrec.experiments.experiment import prepare_output, save_json, name_vectors
from herbrec.models.feedback_calibration import enrichment
from herbrec.experiments.feedback_experiment import previous_scores, score_inputs
from herbrec.models.statistical import symptom_matrix
from herbrec.experiments.transfer_submission import read_candidate


def transfer(x, y, q):
    # 每种症状对药品倾向的贡献。按查询删去自身症状避免重复计算。
    rate = (q.sum(0)*(len(x)/len(q))+20)/(x.sum(0)+20)
    change = np.log(rate).clip(-1.5,1.5)
    scaled = x/np.sqrt(x.sum(1,keepdims=True))
    effects = change[:,None]*((scaled-scaled.mean(0)).T @ y)/(y.sum(0)+80)
    residual = (effects.sum(0) - q @ effects).clip(-.30,.30)
    lift = enrichment(x,y,q)
    return {'unchanged':0.,'half':.5*lift,'direct':lift,'context':residual,
            'balanced':.5*(residual+lift)}


def study(f, labels, ns, nh):
    # 用固定平滑统计估计每折的基础打分，避免依赖曾用过全量数据的权重。
    all_ids = sorted(labels)
    x = symptom_matrix(f,all_ids,ns)
    y = make_labels(all_ids,labels,nh,'cpu').numpy()
    weighted = 2*y/(5+y.sum(1,keepdims=True))
    results = []
    for i, rows in enumerate(np.array_split(np.arange(len(all_ids)),8)):
        train = np.ones(len(x),bool)
        train[rows] = False
        tx, ty, val = x[train], weighted[train], x[rows]
        profile = (tx.T @ ty + 8*ty.mean(0))/(tx.sum(0)[:,None]+8)
        scores = val @ profile
        rates = transfer(tx,y[train],val)
        metrics = {k:float(record_f1(scores*np.exp(v),y[rows]).mean()) for k,v in rates.items()}
        results.append(metrics)
        print(i,metrics,flush=True)
    def means(folds):
        return {k:float(np.mean([row[k] for row in folds])) for k in results[0]}
    dev, held = means(results[::2]), means(results[1::2])
    selected = max(dev,key=dev.get)
    return dict(folds=results, development=dev, check=held, selected=selected,
                check_wins=sum(row[selected]>row['unchanged'] for row in results[1::2]))


def run(args):
    out = args.output_dir
    prepare_output(out)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    args.batch_size = 256
    device = torch.device(args.device)
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    sn, hn = name_vectors(args,herbs,symptoms)
    ns, nh = len(symptoms),len(herbs)
    report = study(f, labels, ns, nh)
    report['protocol'] = ('8 contiguous folds on a statistical proxy. Even indices select, odd indices check. '
                          'Historical splits reused for actual ensemble. No target labels.')
    save_json(out/'report.json',report)
    print('Selection',report['selected'],report['development'],report['check'],flush=True)
    # 即使代理模型选中不修改，也导出预先指定的直接校正，标为探索方案。
    pick = report['selected'] if report['selected']!='unchanged' else 'direct'
    report['export_recipe'] = pick

    def correct(train,query,pair):
        history, *_ = score_inputs(f,labels,train,query,herbs,symptoms,pair,device)
        tx = symptom_matrix(f,train,ns)
        q = symptom_matrix(f,query,ns)
        y = make_labels(train,labels,nh,'cpu').numpy()
        adjustment = transfer(tx,y,q)[pick]
        return history[-1], history[-1]*np.exp(adjustment)

    for folder in ['result_domain_validation','result_block_control','result_block_confirm']:
        split = read(ROOT/folder/'split.json')
        query = split['audit']
        old, new = correct(split['train'],query,previous_scores(folder,query))
        truth = make_labels(query,labels,nh,'cpu').numpy()
        report[folder] = compare(new,old,truth,query,labels)
        print(folder,report[folder],flush=True)
        save_json(out/'report.json',report)
    ids, _, runs = full_scores(args,device,f,labels,test,herbs,symptoms,sn,hn,
                               read(ROOT/'result_transfer/choice.json')['recipe'])
    old, new = correct(sorted(labels),ids,[runs['old'],runs['guarded']])
    previous = read_candidate(ROOT/'result_domain_experts/submission.csv',ids,nh)
    if previous != predictions(old,ids):
        raise ValueError('无法逐行重现上轮提交')
    pred = predictions(new,ids)
    path = out/'submission.csv'
    write_submission(path,pred)
    assert read_candidate(path,ids,nh)==pred
    diff = [len(set(pred[u])-set(previous[u])) for u in ids]
    report['file'] = dict(rows=len(ids), changed=sum(d>0 for d in diff), replacements=sum(diff),
                          sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    print(report['file'],flush=True)
    save_json(out/'report.json',report)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--features-dir',type=Path,default=ROOT/'features')
    p.add_argument('--output-dir',type=Path,default=ROOT/'result_target_transfer')
    run(p.parse_args())
