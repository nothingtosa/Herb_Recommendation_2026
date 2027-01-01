"""在两个连续留出设计上复核固定的跨模型融合，并用全量模型生成候选表。"""
from pathlib import Path
from types import SimpleNamespace
import json
import hashlib
import numpy as np
import torch
from herbrec.experiments.baseline import resolve_device
from herbrec.data.loader import load_data, make_labels, pad_symptoms, write_submission
from herbrec.experiments.experiment import model_scores, name_vectors, prepare_output, save_json
from herbrec.evaluation.evaluation import normalize_scores, predictions, paired_bootstrap_delta
from herbrec.evaluation.metrics import f1_at_5
from herbrec.experiments.oof_experiment import BaseModels, static_scores
from herbrec.models.stacking import CandidateRanker, rank_features, rank_predict
from herbrec.training.training import fit_neural
from herbrec.experiments.transfer_submission import read_candidate, switch_mask
from herbrec.experiments.block_transfer import score_bank, assemble

from herbrec.paths import ROOT
OUTPUT = ROOT / 'result_cross_domain'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def combine(old, attention, diverse, low_support):
    # 排序器只输出候选的对数打分。归一化后再融合，保留候选集以外的药。
    rank = normalize_scores(np.exp((old-old.max(1, keepdims=True)) * .6))
    attention = normalize_scores(attention)
    blend = .5*rank + .5*attention
    guarded = .65*rank + .35*attention
    guarded[low_support] = .5*guarded[low_support] + .5*diverse[low_support]
    return {'old':old, 'attention':attention, 'blend':blend, 'guarded':guarded}


def run():
    args = SimpleNamespace(features_dir=ROOT/'features', batch_size=256)
    device = resolve_device('auto')
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    sn, hn = name_vectors(args, herbs, symptoms)
    previous = read(ROOT/'result_advanced/report.json')
    config = next(c for c in previous['candidates'] if c['config']['kind']=='attention')
    recipe = read(ROOT/'result_transfer/choice.json')['recipe']
    prepare_output(OUTPUT)
    report = {}
    for directory in ['result_block_control','result_block_confirm']:
        source = ROOT / directory
        split = read(source/'split.json')
        train, held = split['train'], split['audit']
        assert not set(train) & set(held) and set(train).union(held)==set(labels)
        x = pad_symptoms(f, train, device)
        y = make_labels(train, labels, len(herbs), device)
        state = fit_neural(config['config'], x, y, list(range(len(train))), None, sn, hn,
                           previous['args']['seed'], 256, config['best_epoch'], 1, OUTPUT/directory)
        attention = model_scores(state, pad_symptoms(f,held,device), list(range(len(held))), sn, hn, 256)
        with np.load(source/'predictions.npz') as data:
            assert data['user_ids'].tolist()==held
            old = data['original']
        bank = score_bank(f, {u: labels[u] for u in train}, train, held, len(symptoms), len(herbs))
        runs = combine(old, attention, assemble(bank,recipe), switch_mask(f,train,held))
        del bank
        truth = {u:labels[u] for u in held}
        target = make_labels(held,labels,len(herbs),'cpu').numpy()
        scores = {name:f1_at_5(predictions(values,held),truth) for name,values in runs.items()}
        report[directory] = {'count':len(held), 'scores':scores,
            'deltas':{k:paired_bootstrap_delta(runs[k],old,target) for k in ['blend','guarded']}}
        np.savez_compressed(OUTPUT/directory/'scores.npz', user_ids=held, **runs)
        print(directory, scores, flush=True)
    save_json(OUTPUT/'comparison.json', report)
    ids, submitted, runs = full_scores(args, device, f, labels, test, herbs, symptoms, sn, hn, recipe)
    export(report, ids, submitted, runs, herbs)


def full_scores(args, device, f, labels, test, herbs, symptoms, sn, hn, recipe):
    # 从原版全量权重恢复打分，要求重现实际提交过的每个 Top-5。
    ids = sorted(test)
    prior = ROOT/'result_oof'
    base = BaseModels(args,f,labels,herbs,symptoms,sn,hn,device)
    e,c = base.predict(ids,prior/'final/base')
    params = read(prior/'selection.json')
    assert params['gate_weight']==0
    mixed = static_scores(e,params['retrieval_weight'])
    ranker = CandidateRanker(len(herbs)).to(device)
    ranker.load_state_dict(torch.load(prior/'final/meta.pt',weights_only=True)['ranker'])
    old = rank_predict(ranker,rank_features(e,c,mixed),params['rank_strength'],len(herbs),device)
    submitted = read_candidate(prior/'submission.csv',ids,len(herbs))
    assert predictions(old,ids)==submitted
    state = torch.load(ROOT/'result_advanced/final/attention.pt',weights_only=True)
    attention = model_scores(state,pad_symptoms(test,ids,device),list(range(len(ids))),sn,hn,256)
    bank = score_bank(f,labels,sorted(labels),ids,len(symptoms),len(herbs))
    runs = combine(old,attention,assemble(bank,recipe),switch_mask(f,sorted(labels),ids))
    return ids, submitted, runs


def export(report, ids, submitted, runs, herbs):
    # 只优先推荐两个区段设计均有正分差的候选，再比较最差分差。
    worst = {k:min(v['scores'][k]-v['scores']['old'] for v in report.values())
             for k in ['blend','guarded']}
    pick = max(worst,key=worst.get)
    files = {}
    for key in ['blend','guarded']:
        filename = OUTPUT/('submission.csv' if key==pick else key+'.csv')
        write_submission(filename,predictions(runs[key],ids))
        candidate = read_candidate(filename,ids,len(herbs))
        diff = np.array([len(set(candidate[u])-set(submitted[u])) for u in ids])
        files[filename.name] = dict(model=key, rows=len(ids), changed=int((diff>0).sum()),
                                    replaced=int(diff.sum()), absolute_gain_ceiling=float(np.mean(2*diff/(5+diff))),
                                    sha256=hashlib.sha256(filename.read_bytes()).hexdigest())
    report['selection'] = dict(candidate=pick, min_deltas=worst, positive_both=bool(worst[pick]>0),
                               limitation='Retrospective local comparison on reused data. No hidden platform labels.')
    report['files'] = files
    save_json(OUTPUT/'comparison.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    run()
