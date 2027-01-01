"""按症状迁移外部处方的条件概率和相对关联强度。"""
from herbrec.paths import EXTERNAL_DATA
import argparse
import hashlib
from pathlib import Path
import numpy as np
import torch

from herbrec.experiments.cross_domain import ROOT, read
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.experiments.domain_experiment import compare
from herbrec.evaluation.evaluation import predictions, record_f1, normalize_scores
from herbrec.experiments.experiment import prepare_output, save_json
from herbrec.models.statistical import symptom_matrix
from herbrec.experiments.transfer_submission import read_candidate


def external_table(pairs, ns, nh):
    if not pairs:
        raise ValueError('外部数据为空')
    x = symptom_matrix([a for a,b in pairs],range(len(pairs)),ns)
    y = np.zeros((len(pairs),nh),np.float32)
    for i,(_,b) in enumerate(pairs):
        y[i,b] = 2/(5+len(b))
    counts = x.sum(0)
    # 以外部数据的边际频率为先验。药品频率很低时限制相对倍数。
    marginal = y.mean(0)
    posterior = (x.T @ y + 15*marginal)/(counts[:,None]+15)
    association = np.log((posterior+.001)/(marginal+.001)).clip(-1.2,1.6)
    return counts, normalize_scores(posterior), association


def adapted(q, tx, table, ref):
    n, scores, effect = table
    support = n/(n+25)
    a = q*support
    strength = a.sum(1,keepdims=True)/q.sum(1,keepdims=True)
    raw = normalize_scores(a @ scores)
    relative = normalize_scores(ref*np.exp((q @ effect)/q.sum(1,keepdims=True)))
    rarity = ((q @ (80/(80+tx.sum(0))))/q.sum(1))[:,None]
    return {'direct':strength*(raw-ref), 'association':strength*(relative-ref),
            'rare':strength*rarity*(raw-ref),
            'hybrid':strength*(.5*raw+.5*relative-ref)}


def score_grid(ref, variants, truth, keep):
    if not keep.any():
        raise ValueError('无独立外部对照样本')
    scores = []
    for name, change in variants.items():
        for w in [.1,.25,.5,.8]:
            f = record_f1(ref+w*change,truth)
            scores.append(dict(mode=name,weight=w,all=float(f.mean()),clean=float(f[keep].mean())))
    return scores


def run(args):
    torch.set_num_threads(4)
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    ns, nh = len(symptoms),len(herbs)
    out = args.output_dir
    source = read(args.pairs)
    pairs = source.pop('pairs')
    table = external_table(pairs,ns,nh)
    ext_f = {tuple(b) for a,b in pairs}
    ext_pair = {(tuple(a),tuple(b)) for a,b in pairs}
    ext_h = {i for a,b in pairs for i in b}
    train_h = {i for ids in labels.values() for i in ids}
    source.update(symptoms=int((table[0]>0).sum()), herbs=len(ext_h),
        new_herbs=len(ext_h-train_h), known_formula_rows=sum(tuple(sorted(b)) in ext_f for b in labels.values()),
        known_pairs=sum((tuple(sorted(f[u])),tuple(sorted(b))) in ext_pair for u,b in labels.items()))
    report = dict(source=source, reference=args.reference, multi_only=args.multi_only,
                  protocol='Select by validation excluding all external formula overlaps. Historical splits reused. Multi-only exploration followed subgroup review.')
    print(source,flush=True)
    prepare_output(out)
    for part in ['validation','audit','tail','blocks','test']:
        with np.load(args.cache/(part+'.npz')) as z:
            train, query = z['train'].tolist(), z['query'].tolist()
            ref = normalize_scores(z[args.reference])
            experts = z['experts']
        assert not set(train)&set(query)
        tx = symptom_matrix(f,train,ns)
        q = symptom_matrix(f,query,ns)
        variants = adapted(q,tx,table,ref)
        if args.multi_only:
            for change in variants.values():
                change[q.sum(1)==1] = 0
        if part!='test':
            truth = make_labels(query,labels,nh,'cpu').numpy()
            clean = np.array([tuple(sorted(labels[u])) not in ext_f for u in query])
        if part=='validation':
            grid = score_grid(ref,variants,truth,clean)
            pick = max(grid,key=lambda a:a['clean'])
            if args.frozen:
                original = read(args.frozen)
                if original['reference'] != args.reference or original['source'] != source:
                    raise ValueError('冻结配置来源与本次实验不一致')
                recipe = original['selected']
                pick = next(v for v in grid if v['mode']==recipe['mode'] and v['weight']==recipe['weight'])
                report['frozen_from'] = str(args.frozen)
            report.update(search=grid,selected=pick)
            print('Selected',pick,flush=True)
        values = ref+pick['weight']*variants[pick['mode']]
        if part!='test':
            scores = compare(values,ref,truth,query,labels)
            scores.update(clean_n=int(clean.sum()),clean_ref=float(record_f1(ref,truth)[clean].mean()),
                          clean_candidate=float(record_f1(values,truth)[clean].mean()),
                          experts=float(record_f1(experts,truth).mean()))
            report[part]=scores
            print(part,scores,flush=True)
        else:
            assert query==sorted(test)
            old = read_candidate(ROOT/'result_domain_experts/submission.csv',query,nh)
            adjusted = read_candidate(ROOT/'result_target_transfer/submission.csv',query,nh)
            assert predictions(experts,query)==old
            assert predictions(ref,query)==(old if args.reference=='experts' else adjusted)
            def export(v):
                pred = predictions(v,query)
                path = out/'submission.csv'
                write_submission(path,pred)
                assert read_candidate(path,query,nh)==pred
                return dict(rows=len(pred),changed_experts=sum(set(pred[i])!=set(old[i]) for i in query),
                    changed_transfer=sum(set(pred[i])!=set(adjusted[i]) for i in query),
                    new_herb_rows=sum(bool(set(row)-train_h) for row in pred.values()),
                    covered=int(((q @ table[0])>0).sum()),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            report['file']=export(values)
            print(report['file'],flush=True)
        save_json(out/'report.json',report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path,default=ROOT/'result_external')
    p.add_argument('--pairs',type=Path,default=EXTERNAL_DATA / 'external_pairs.json')
    p.add_argument('--cache',type=Path,default=ROOT/'result_external_reference')
    p.add_argument('--reference',choices=['experts','corrected'],default='experts')
    p.add_argument('--multi-only',action='store_true',help='仅对多症状样本应用外部信号')
    p.add_argument('--frozen',type=Path,help='沿用指定实验报告的融合方式与权重')
    run(p.parse_args())
