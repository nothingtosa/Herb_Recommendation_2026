"""聚合 ShizhenGPT 方剂的症状条件分布，与历史多症状增强模型对照。"""
from herbrec.paths import EXTERNAL_DATA
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from herbrec.experiments.cross_domain import ROOT, read
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.experiments.domain_experiment import compare
from herbrec.evaluation.evaluation import normalize_scores, predictions, record_f1
from herbrec.experiments.experiment import prepare_output, save_json
from herbrec.experiments.external_experiment import external_table, adapted
from herbrec.models.statistical import symptom_matrix
from herbrec.experiments.transfer_submission import read_candidate


def source_weights(rows, train, query):
    # 公开方书的印刷编号仅用于粗分来源，整批查询共享一套统计，未按测试行查找药物。
    # 用已知训练区间估计每段位置，OCR 缺号和区段边界均降权。
    index = np.asarray([r['number'] or -1 for r in rows])
    if min(query)>max(train):
        floor = 3.05*(max(train)+1)
        matched = np.clip((index-floor+900)/1800,0,1)
    elif np.mean(np.diff(sorted(query))==1)>.95:
        matched = np.zeros(len(rows))
        for block in np.split(sorted(query),np.flatnonzero(np.diff(sorted(query))>1)+1):
            start,stop=3.05*block[0],3.05*block[-1]
            matched = np.maximum(matched, np.clip(np.minimum(index-start,stop-index)/900+1,0,1))
    else:
        matched = np.ones(len(rows))
    return np.where(index<0,.18,.045+.955*matched).astype(np.float32)


def population_model(rows,ns,nh):
    x=symptom_matrix([r['literal'] or r['x'] for r in rows],range(len(rows)),ns)
    y=np.zeros((len(rows),nh),np.float32)
    for i,r in enumerate(rows):
        y[i,r['y']]=2/(5+len(r['y']))
    reliable=np.array([min(1.,(3/max(1,r['hits']))**.5)*(.55 if not r['literal'] else 1) for r in rows],np.float32)
    modern=np.array([r['metric'] or not r['dictionary'] for r in rows])
    return x,y,reliable,modern


def pooled(x,y,w,q,base):
    # 只用单症状的聚合计数，稀疏证据向原模型收缩。
    count=x.T@w
    profile=normalize_scores((x*w[:,None]).T@y)
    support=np.where(count>=3,count/(count+12),0.)
    amount=q*support
    conf=amount.sum(1,keepdims=True)/q.sum(1,keepdims=True)
    estimate=normalize_scores(amount@profile)
    return conf*(estimate-base)


def drift(tx,q):
    # 只使用无标签的症状流行率变化。平滑低频词，再聚合为逐条门控系数。
    p=(tx.sum(0)+12)/(len(tx)+24)
    logratio=np.log((q.sum(0)+12*p+2)/((len(q)+12)*p+2)).clip(-1,2)
    z=(q@logratio)/np.sqrt(q.sum(1))
    return (1/(1+np.exp(1.45-2.4*z)))[:,None]


def contrast(x,y,w,prior,q,base):
    """同一批 OCR 方剂内比较相对变化，让两侧共同的识别偏差尽量抵消。"""
    def table(weight):
        return (x*weight[:,None]).T @ y
    # 去除固定底噪、无编号记录和只出现过一两次的症状对应信号。
    active=np.where(prior>.18,prior,0.)
    other=np.where(prior<.18,1.,0.)
    if not other.any() or not active.any():
        return np.zeros_like(base)
    total=table(w*other)
    local=table(w*active)
    n=x.T@(w*active)
    m=x.T@(w*other)
    local_prior=normalize_scores(local.sum(0,keepdims=True))
    old_prior=normalize_scores(total.sum(0,keepdims=True))
    a=normalize_scores(local+8*local_prior)
    b=normalize_scores(total+8*old_prior)
    log_ratio=np.log((a+.012)/(b+.012)).clip(-.8,.8)
    confidence=(n>=3)*n/(n+20)*m/(m+25)
    effect=(q @ (confidence[:,None]*log_ratio))/q.sum(1,keepdims=True)
    return normalize_scores(base*np.exp(effect))-base


def alternatives(corpus, rows, tx, q, base, train, query):
    x,y,quality,modern=corpus
    prior=source_weights(rows,train,query)
    gate=drift(tx,q)
    contemporary=pooled(x,y,quality*modern,q,base)
    old=pooled(x,y,quality*(~modern),q,base)
    local=pooled(x,y,quality*(~modern)*prior,q,base)
    diff=contrast(x,y,quality*(~modern),prior,q,base)
    # 对季节/词汇差异大的批次加强现代条目信号；常见症状平缓切换。
    strong=np.clip((gate-.20)/.65,0,1)
    return dict(classic=old, regional=local, modern=gate*contemporary,
                mix=(1-gate)*old+gate*contemporary,
                transfer=(1-gate)*local+gate*contemporary,
                contrast=diff,
                calibrated=(1-strong)*(.55*diff+.45*local)+strong*contemporary)


def benchmark(base, variants, truth, mask):
    rows=[]
    for mode,diff in variants.items():
        for weight in [.15,.3,.5,.7]:
            f1=record_f1(base+diff*weight,truth)
            rows.append(dict(mode=mode,weight=weight,nonoverlap=float(f1[mask].mean()),all=float(f1.mean())))
    return rows


def run(args):
    torch.set_num_threads(4)
    out=args.output_dir
    prepare_output(out)
    f,labels,test,herbs,symptoms=load_data(ROOT/'data')
    ns,nh=len(symptoms),len(herbs)
    ext=read(EXTERNAL_DATA / 'external_pairs.json')['pairs']
    table=external_table(ext,ns,nh)
    data=read(args.source)
    rows=data.pop('rows')
    corpus=population_model(rows,ns,nh)
    formulas={tuple(r['y']) for r in rows}
    overlap=formulas | {tuple(b) for a,b in ext}
    mapped={j for b in formulas for j in b}
    training={j for b in labels.values() for j in b}
    data.update(unique=len(rows),symptoms=len({i for r in rows for i in r['x']}),herbs=len(mapped),
                additional=len(mapped-training),course_formula_matches=sum(tuple(sorted(b)) in formulas for b in labels.values()))
    report=dict(data=data,reference='result_external_fixed',protocol='Historical splits. Nonoverlap excludes identical complete herb sets in both corpora. Approximate matches may remain.')
    print(data,flush=True)
    for part in ['validation','audit','tail','blocks','test']:
        with np.load(args.cache/(part+'.npz')) as z:
            train,query=z['train'].tolist(),z['query'].tolist()
            corrected=normalize_scores(z['corrected'])
        assert not set(train)&set(query)
        tx=symptom_matrix(f,train,ns)
        q=symptom_matrix(f,query,ns)
        change=adapted(q,tx,table,corrected)['hybrid']
        change[q.sum(1)==1]=0
        base=corrected+.25*change
        variants=alternatives(corpus,rows,tx,q,base,train,query)
        if part!='test':
            truth=make_labels(query,labels,nh,'cpu').numpy()
            mask=np.array([tuple(sorted(labels[u])) not in overlap for u in query])
        if part=='validation':
            grid=benchmark(base,variants,truth,mask)
            best=max(grid,key=lambda r:r['nonoverlap'])
            # 分布迁移实验固定使用按来源与症状混合的估计，另存供对照。
            choices={'selected':best,'transfer':dict(mode='transfer',weight=.5),
                     'contrast':dict(mode='contrast',weight=.75),
                     'calibrated':dict(mode='calibrated',weight=.5)}
            report.update(grid=grid,choices=choices)
            print('selection',best,flush=True)
        report[part]={}
        if part=='test':
            assert query==sorted(test)
            original=read_candidate(ROOT/'result_external_fixed/submission.csv',query,nh)
            if predictions(base,query)!=original:
                raise ValueError('原表重建不一致')
        for key,recipe in choices.items():
            values=base+recipe['weight']*variants[recipe['mode']]
            if part!='test':
                result=compare(values,base,truth,query,labels)
                clean=compare(values[mask],base[mask],truth[mask],np.array(query)[mask].tolist(),labels)
                result['nonoverlap']=clean
                print(part,key,'all',round(result['delta'],6),'nonoverlap',clean['n'],round(clean['delta'],6),flush=True)
            else:
                pred=predictions(values,query)
                path=out/('submission.csv' if key=='selected' else key+'.csv')
                write_submission(path,pred)
                assert read_candidate(path,query,nh)==pred
                diff=[len(set(pred[i])-set(original[i])) for i in query]
                result=dict(file=path.name,rows=len(query),changed=sum(d>0 for d in diff),
                            replaced=sum(diff),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                print(key,result,flush=True)
            report[part][key]=result
        save_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cache',type=Path,default=ROOT/'result_external_reference')
    p.add_argument('--source',type=Path,default=EXTERNAL_DATA / 'shizhen_pairs.json')
    p.add_argument('--output-dir',type=Path,default=ROOT/'result_shizhen')
    run(p.parse_args())
