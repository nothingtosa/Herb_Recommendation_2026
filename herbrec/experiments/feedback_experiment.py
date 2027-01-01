"""检验症状漂移、药品先验校正和历史得分校准。"""
from pathlib import Path
import argparse
import hashlib

import numpy as np
import torch

from herbrec.experiments.cross_domain import ROOT, read, full_scores
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.experiments.domain_experiment import compare
from herbrec.evaluation.evaluation import predictions, record_f1
from herbrec.experiments.experiment import prepare_output, save_json, name_vectors
from herbrec.models.feedback_calibration import calibrate, simulate, enrichment
from herbrec.models.formula_experts import expert_scores
from herbrec.models.statistical import symptom_matrix
from herbrec.experiments.transfer_submission import read_candidate

PREVIOUS = ['result_oof', 'result_cross_domain', 'result_domain_experts']


def previous_scores(directory, query):
    folder = ROOT/directory
    split = read(folder/'split.json')
    extra = split.get('validation', [])
    rows = extra+split['audit']
    start = 0 if query == extra else len(extra)
    assert rows[start:start+len(query)] == query
    source = folder if extra else ROOT/'result_cross_domain'/directory
    with np.load(folder/'predictions.npz') as old, np.load(source/'scores.npz') as new:
        assert rows == old['user_ids'].tolist() == new['user_ids'].tolist()
        return [a[start:start+len(query)].copy() for a in [old['original'],new['guarded']]]


def score_inputs(f, labels, train, query, herbs, symptoms, pair, device):
    ns, nh = len(symptoms),len(herbs)
    bank, _ = expert_scores(f, {i:labels[i] for i in train}, train, query, ns, nh, device)
    last = .5*pair[1]+.5*bank['adapted']
    history = [*pair, last]
    x, q = [symptom_matrix(f, a, ns) for a in (train, query)]
    y = make_labels(train, labels, nh, 'cpu').numpy()
    lift = enrichment(x, y, q)
    contrib = 2*y/(5+y.sum(1, keepdims=True))
    # 平滑的单位症状贡献用于估算每行的总 F1 质量及短处方偏好。
    totals = (x.T @ contrib + 10*contrib.mean(0))/(x.sum(0)[:, None]+10)
    mean = (q @ totals)/q.sum(1, keepdims=True)
    prior = mean.sum(1,keepdims=True)
    base = (.4*bank['damped']+.3*bank['adapted']+.3*last)*prior
    prevalence = y.mean(0)
    # 限制极少药物的放大倍数。
    popularity = np.log((prevalence+.01)/.1).clip(-2,2)
    return history, base, lift, popularity, bank['damped']


def variants(last, base, lift, pop, damped, feedback):
    pooled = base/base.sum(1,keepdims=True)
    return {'reference':last, 'feedback':last*(1+feedback),
            'enrichment':last*np.exp(lift), 'common':last*np.exp(.10*pop),
            'rare':last*np.exp(-.10*pop), 'smooth':pooled,
            'combined':pooled*(1+feedback)*np.exp(.6*lift),
            'feedback_smooth':pooled*(1+feedback),
            'damped_blend':.5*(last+damped)}


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = args.output_dir
    prepare_output(out)
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    device = torch.device(args.device)
    args.batch_size = 256
    sn, hn = name_vectors(args, herbs, symptoms)
    report = {'uplifts_percent':args.uplifts,
        'assumed_history':PREVIOUS, 'baseline':.17427,
        'protocol':'Simulated aggregate feedback on disjoint formula halves. Validation selects. Other splits retrospective.'}
    selected = None
    for split, part in [('result_domain_validation','validation'),('result_domain_validation','audit'),
                        ('result_block_control','audit'),('result_block_confirm','audit')]:
        manifest = read(ROOT/split/'split.json')
        train, query = manifest['train'], manifest[part]
        pair = previous_scores(split, query)
        history, base, lift, pop, damped = score_inputs(
            f, labels, train, query, herbs, symptoms, pair, device)
        y = make_labels(query,labels,len(herbs),'cpu').numpy()
        feedback = simulate(base, history, y, query, labels)
        options = variants(history[-1],base,lift,pop,damped,feedback)
        metrics = {k:float(record_f1(v,y).mean()) for k,v in options.items()}
        if selected is None:
            selected = max(metrics,key=metrics.get)
            report['selected'] = selected
        name = part if split=='result_domain_validation' else split
        report[name] = dict(metrics=metrics,comparison=compare(options[selected],history[-1],y,query,labels))
        save_json(out/'report.json',report)
        print(name, metrics, flush=True)
    recipe = read(ROOT/'result_transfer/choice.json')['recipe']
    query, _, runs = full_scores(args, device, f, labels, test, herbs, symptoms, sn, hn, recipe)
    history,base,lift,pop,damped = score_inputs(f,labels,sorted(labels),query,herbs,symptoms,
                                              [runs['old'],runs['guarded']],device)
    for name,values in zip(PREVIOUS, history):
        expected = read_candidate(ROOT/name/'submission.csv', query, len(herbs))
        if predictions(values,query) != expected:
            raise ValueError(f'未重现旧表 {name}')
    rates = .17427*(1+np.array(args.uplifts)/100)
    delta, diagnostic = calibrate(base,history,rates)
    diagnostic['largest_effects'] = {herbs[k]:float(delta[k]) for k in np.argsort(-abs(delta))[:12]}
    report['calibration'] = diagnostic
    print(diagnostic,flush=True)
    options = variants(history[-1],base,lift,pop,damped,delta)
    report['files'] = {}
    # 主方案只由调参集决定。另留一份汇总反馈实验表以便对比。
    for name in dict.fromkeys([selected,'feedback']):
        if name=='reference':
            continue
        path = out/('submission.csv' if name==selected else 'feedback.csv')
        pred = predictions(options[name],query)
        write_submission(path,pred)
        assert read_candidate(path,query,len(herbs)) == pred
        diff = [len(set(pred[u])-set(expected[u])) for u in query]
        report['files'][path.name] = dict(recipe=name, rows=len(query), changed=sum(d>0 for d in diff),
            replacements=sum(diff),sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    save_json(out/'report.json',report)
    print(report['files'],flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    p.add_argument('--features-dir', type=Path, default=ROOT/'features')
    p.add_argument('--output-dir', type=Path, default=ROOT/'result_feedback')
    p.add_argument('--uplifts', type=float, nargs=3, default=[4.78,7.30,8.02])
    run(p.parse_args())
