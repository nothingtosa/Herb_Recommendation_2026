"""固定同一症状组合时，对高密度区段降权。复用原排序分数做回顾性比较。"""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from herbrec.data.loader import load_data, make_labels
from herbrec.evaluation.evaluation import paired_bootstrap_delta, record_f1, top5
from herbrec.experiments.experiment import save_json
from herbrec.evaluation.metrics import f1_at_5

from herbrec.paths import ROOT


def groups(features, ids):
    result = defaultdict(list)
    for i, u in enumerate(ids):
        result[tuple(sorted(features[u]))].append(i)
    return result


def adjust(features, train_ids, train_y, query, original):
    # 每条记录仍按 F1 的命中价值加权。局部密集区段由 n 票变为 sqrt(n) 票。
    blocks = np.asarray(train_ids) // 100
    contributions = 2 * train_y / (5 + train_y.sum(axis=1, keepdims=True))
    training = groups(features, train_ids)
    result = original.copy()
    for key, rows in groups(features, query).items():
        indices = training.get(key, [])
        if len(indices) < 30:
            continue
        _, inverse, counts = np.unique(blocks[indices], return_inverse=True, return_counts=True)
        if len(counts) < 5:
            continue
        weights = counts[inverse] ** -.5
        values = contributions[indices]
        initial = values.mean(0)
        balanced = np.average(values, axis=0, weights=weights)
        # 在原 Top-50 的对数分数上施加保守修正，低计数药品向原分数收缩。
        offset = .5 * np.log((balanced + .005) / (initial + .005))
        result[rows] += offset.clip(-.3, .3)
    return result


def main():
    torch.set_num_threads(4)
    features, labels, _, herbs, symptoms = load_data(ROOT/'data')
    report = {}
    for name in ['result_block_control', 'result_block_confirm']:
        folder = ROOT/name
        split = json.loads((folder/'split.json').read_text())
        train, held = split['train'], split['audit']
        assert not set(train).intersection(held)
        with np.load(folder/'predictions.npz') as data:
            assert data['user_ids'].tolist() == held
            old = data['original']
        y = make_labels(train, labels, len(herbs), 'cpu').numpy()
        new = adjust(features, train, y, held, old)
        truth = make_labels(held, labels, len(herbs), 'cpu').numpy()
        ranked = top5(new)
        actual = f1_at_5({u: r.tolist() for u, r in zip(held, ranked)},
                         {u:labels[u] for u in held})
        assert abs(actual-record_f1(new, truth).mean()) < 1e-6
        rates = {}
        for ids, values, part in [(train,y,'train'),(held,truth,'held')]:
            indices = groups(features,ids)[(symptoms.index('咳嗽'),)]
            rates[part] = {'count':len(indices),'with_桔梗':int(values[indices,herbs.index('桔梗')].sum())}
        report[name] = {'old':float(record_f1(old,truth).mean()), 'balanced':actual,
                        'changed':int(np.any(np.sort(top5(old),1)!=np.sort(ranked,1),axis=1).sum()),
                        'paired':paired_bootstrap_delta(new,old,truth),
                        'example_咳嗽':rates}
    output = ROOT/'result_shift'
    output.mkdir(exist_ok=True)
    save_json(output/'block_balance.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
