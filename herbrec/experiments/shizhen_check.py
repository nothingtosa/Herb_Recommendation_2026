"""用连续分段复核方书来源校正。代理模型只用各折的课程训练数据。"""
from herbrec.paths import EXTERNAL_DATA
from pathlib import Path

import numpy as np
import torch

from herbrec.experiments.cross_domain import ROOT, read
from herbrec.data.loader import load_data, make_labels
from herbrec.evaluation.evaluation import normalize_scores, record_f1
from herbrec.experiments.experiment import save_json
from herbrec.experiments.shizhen_experiment import population_model, alternatives
from herbrec.models.statistical import symptom_matrix


def run():
    torch.set_num_threads(4)
    f,labels,_,herbs,symptoms=load_data(ROOT/'data')
    data=read(EXTERNAL_DATA / 'shizhen_pairs.json')['rows']
    ext={tuple(r['y']) for r in data}|{tuple(b) for a,b in read(EXTERNAL_DATA / 'external_pairs.json')['pairs']}
    ns,nh=len(symptoms),len(herbs)
    corpus=population_model(data,ns,nh)
    ids=sorted(labels)
    x=symptom_matrix(f,ids,ns)
    y=make_labels(ids,labels,nh,'cpu').numpy()
    values=y*(2/(5+y.sum(1,keepdims=True)))
    report=[]
    for block in np.array_split(np.arange(len(ids)),6):
        keep=np.ones(len(ids),bool)
        keep[block]=False
        tx=x[keep]
        truth=y[block]
        train=np.where(keep)[0].tolist()
        query=block.tolist()
        q=x[block]
        profile=(tx.T@values[keep]+5*values[keep].mean(0))/(tx.sum(0)[:,None]+5)
        ref=normalize_scores(q@profile)
        variants=alternatives(corpus,data,tx,q,ref,train,query)
        clean=np.array([tuple(sorted(labels[u])) not in ext for u in query])
        assert all(i==u for i,u in enumerate(ids))
        base=record_f1(ref,truth)
        sums={}
        for name,weight in [('transfer',.5),('contrast',.75),('calibrated',.5)]:
            f1=record_f1(ref+weight*variants[name],truth)
            sums[name]=float((f1-base)[clean].mean())
        report.append(dict(start=query[0],end=query[-1],n=int(clean.sum()),reference=float(base[clean].mean()),delta=sums))
        print(report[-1],flush=True)
    stats={k:dict(positive=sum(r['delta'][k]>0 for r in report),
                  mean_delta=float(np.mean([r['delta'][k] for r in report]))) for k in sums}
    print(stats)
    save_json(ROOT / 'experiments' / 'reports' / 'shizhen_check.json',dict(folds=report,stats=stats,
        limitation='Unweighted mean of six historical folds on a statistical proxy. Near-duplicate external formulas may remain.'))


if __name__=='__main__':
    run()
