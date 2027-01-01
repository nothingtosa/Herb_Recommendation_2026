"""按处方整组留出，用折外域分类器让留出集的症状分布接近测试集。"""
import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from herbrec.experiments.block_benchmark import original
from herbrec.experiments.block_transfer import assemble, score_bank
from herbrec.experiments.cross_domain import ROOT, combine, read
from herbrec.data.loader import load_data, make_labels, pad_symptoms
from herbrec.experiments.experiment import name_vectors, model_scores, prepare_output, save_json
from herbrec.models.multilabel import direct_features
from herbrec.experiments.oof_experiment import BaseModels
from herbrec.experiments.shift_study import domain_weights, composition
from herbrec.training.training import fit_neural
from herbrec.experiments.transfer_submission import switch_mask


def grouped_split(ids, labels, weights, seed):
    """按组的平均密度比无放回抽样，避免大组按样本数二次加权。"""
    rng = np.random.default_rng(seed)
    groups = defaultdict(list)
    for i, uid in enumerate(ids):
        groups[tuple(sorted(labels[uid]))].append(i)
    buckets = list(groups.values())
    rates = np.array([weights[g].mean() for g in buckets])
    order = np.argsort(rng.exponential(size=len(rates)) / rates)
    val, audit, train = [], [], []
    for k in order:
        dest = min((val, audit), key=len) if len(val)+len(audit) < round(len(ids)*.2) else train
        dest.extend(ids[i] for i in buckets[k])
    parts = [sorted(v) for v in (train, val, audit)]
    assert sorted(sum(parts, [])) == sorted(ids)
    assert sum(len({frozenset(labels[u]) for u in v}) for v in parts) == len(groups)
    return dict(zip(('train', 'validation', 'audit'), parts))


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = args.output_dir
    prepare_output(out)
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    ids = sorted(labels)
    x = direct_features(f, ids, len(symptoms))
    target = direct_features(f, sorted(test), len(symptoms))
    weights, info = domain_weights(x, target)
    split = grouped_split(ids, labels, weights, 20261215)
    train = split['train']
    held = split['validation'] + split['audit']
    save_json(out/'split.json', split)
    info['formula_overlap'] = 0
    for name, rows in [('all', ids), *split.items(), ('test', sorted(test))]:
        xx = direct_features(f, rows, len(symptoms))
        distance = np.abs(xx[:, :-1].mean(0)-target[:, :-1].mean(0)).sum()
        info[name] = dict(count=len(rows), prevalence_L1=float(distance), **composition(f, train, rows))
    save_json(out/'diagnostics.json', info)
    print(info, flush=True)
    prior = read(ROOT/'result_oof/report.json')
    args.seed, args.folds = prior['seed'], prior['folds']
    args.neural_config, args.base_epochs = prior['base_config'], prior['base_epochs']
    args.batch_size, args.selection = 256, prior['selection']
    assert args.selection['gate_weight'] == 0
    device = torch.device(args.device)
    sn, hn = name_vectors(args, herbs, symptoms)
    subset = {u: labels[u] for u in train}
    base = BaseModels(args, f, subset, herbs, symptoms, sn, hn, device)
    original(base, args, train, held, out)
    with np.load(out/'predictions.npz') as saved:
        assert saved['user_ids'].tolist() == held
        old = saved['original']
    previous = read(ROOT/'result_advanced/report.json')
    config = next(c for c in previous['candidates'] if c['config']['kind']=='attention')
    state = fit_neural(config['config'], pad_symptoms(f, train, device),
                       make_labels(train, subset, len(herbs), device), list(range(len(train))),
                       None, sn, hn, previous['args']['seed'], 256, config['best_epoch'], 1, out)
    attention = model_scores(state, pad_symptoms(f, held, device), list(range(len(held))), sn, hn, 256)
    recipe = read(ROOT/'result_transfer/choice.json')['recipe']
    bank = score_bank(f, subset, train, held, len(symptoms), len(herbs))
    scores = combine(old, attention, assemble(bank, recipe), switch_mask(f, train, held))
    np.savez(out/'scores.npz', user_ids=held, guarded=scores['guarded'])
    print('Saved reference scores', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=ROOT/'result_domain_validation')
    p.add_argument('--features-dir', type=Path, default=ROOT/'features')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    run(p.parse_args())
