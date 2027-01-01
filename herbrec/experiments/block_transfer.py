"""约束同源处方的影响，用连续分块交叉验证选择跨区段的 Top-5 方案。"""
from herbrec.paths import ROOT
from collections import Counter
import argparse
import json
from pathlib import Path
import numpy as np
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.evaluation.evaluation import evaluate, normalize_scores, paired_bootstrap_delta, predictions, record_f1
from herbrec.experiments.experiment import prepare_output, save_json
import torch


def population(features, ids):
    return Counter(tuple(sorted(features[u])) for u in ids)


def group_matrix(keys, width):
    x = np.zeros((len(keys), width), np.float32)
    for i, key in enumerate(keys):
        x[i, list(key)] = 1
    return x


def score_bank(features, labels, ids, query, ns, nh):
    train_keys = [tuple(sorted(features[u])) for u in ids]
    query_keys = [tuple(sorted(features[u])) for u in query]
    unique = sorted(set(train_keys))
    asked = sorted(set(query_keys))
    lookup = {k: i for i, k in enumerate(unique)}
    reverse = {k: i for i, k in enumerate(asked)}
    inv = np.array([reverse[k] for k in query_keys])
    group = np.array([lookup[k] for k in train_keys])
    gx, q = group_matrix(unique, ns), group_matrix(asked, ns)
    x = gx[group]
    y = make_labels(ids, labels, nh, 'cpu').numpy()
    frequency = x.sum(0)
    idf = 1 + np.log((len(ids)+1)/(frequency+1))
    size = y.sum(1, keepdims=True)
    value = y * (2 / (5 + size))
    formula = [tuple(sorted(labels[u])) for u in ids]
    repeats = Counter(formula)
    damp = np.array([repeats[k] ** -.5 for k in formula], np.float32)[:, None]
    # 同一药在相邻记录中高度集中时，降低该区段对该药统计的影响。
    blocks = np.array(ids) // 100
    block_counts = np.zeros((blocks.max()+1, nh), np.float32)
    np.add.at(block_counts, blocks, y)
    expected = 100 * y.mean(0)
    burst = np.minimum(1., ((expected + 4) / (block_counts[blocks] + 3)) ** .65)
    count = np.bincount(group).astype(np.float32)
    match = np.array([lookup.get(k, -1) for k in asked])
    seen = match >= 0
    support = np.where(seen, count[match], 0)[:, None]
    # 单症状、组合、相近处方的有效贡献均按每条处方的计分公式计算。
    overlap = (q * idf) @ gx.T
    sim = overlap / np.maximum((q @ idf)[:, None] + (gx @ idf)[None, :] - overlap, 1e-6)
    local = sim ** 3
    local[np.arange(len(asked))[seen], match[seen]] = 0
    bank = {}
    for label, target in [('plain', y), ('weighted', value), ('dedup', value*damp),
                          ('diverse', value*burst), ('both', value*damp*burst)]:
        sums = np.zeros((len(unique), nh), np.float32)
        np.add.at(sums, group, target)
        prior = target.mean(0)
        single = (gx.T @ sums + 6*prior) / (frequency[:, None]+6)
        backoff = (q @ single) / q.sum(1, keepdims=True)
        exact = sums[match] * seen[:, None]
        near = (local @ sums + 3*backoff) / ((local @ count)[:, None]+3)
        for smoothing in (0, 6, 30):
            mix = (exact + smoothing*backoff) / np.maximum(support+smoothing, 1)
            mix[~seen] = backoff[~seen]
            bank[f'{label}_{smoothing}'] = normalize_scores(mix)[inv]
        # 近邻检索排除完整匹配，避免同一条罕见组合在两路被重复加权。
        bank[label+'_neighbors'] = normalize_scores((exact + 8*near) / (support+8))[inv]
        bank[label+'_single'] = normalize_scores(backoff)[inv]
    # 多输出岭回归保留共现症状的条件效应，低频症状向总体均值收缩。
    xm = x.mean(0)
    cov = x.T @ x - len(x)*np.outer(xm, xm)
    for penalty in (4, 32):
        target = value
        mean = target.mean(0)
        beta = np.linalg.solve(cov + penalty*np.eye(ns, dtype=np.float32),
                               x.T @ target - len(x)*np.outer(xm, mean))
        fitted = np.maximum(mean + (q-xm) @ beta, 0)
        bank[f'ridge_{penalty}'] = normalize_scores(fitted)[inv]
    return bank


def diagnostics(features, labels, train, val):
    keys = population(features, train)
    formulas = {tuple(sorted(labels[u])) for u in train}
    pairs = {(tuple(sorted(features[u])), tuple(sorted(labels[u]))) for u in train}
    return {'seen_symptoms': float(np.mean([tuple(sorted(features[u])) in keys for u in val])),
            'seen_formula': float(np.mean([tuple(sorted(labels[u])) in formulas for u in val])),
            'seen_both': float(np.mean([(tuple(sorted(features[u])), tuple(sorted(labels[u]))) in pairs for u in val]))}


def assemble(bank, recipe):
    return sum(bank[name]*weight for name, weight in recipe.items())


def run(out, control):
    torch.set_num_threads(4)
    features, labels, test, herbs, symptoms = load_data('data')
    ids = sorted(labels)
    dev, audit = ids[:round(.8*len(ids))], ids[round(.8*len(ids)):]
    prepare_output(out)
    study = []
    for i, block in enumerate(np.array_split(dev, 4)):
        val = block.tolist()
        held = set(val)
        train = [u for u in dev if u not in held]
        scores = score_bank(features, labels, train, val, len(symptoms), len(herbs))
        truth = make_labels(val, labels, len(herbs), 'cpu').numpy()
        result = {name: float(record_f1(score, truth).mean()) for name, score in scores.items()}
        study.append(dict(start=val[0], end=val[-1], metrics=result,
                          overlap=diagnostics(features, labels, train, val)))
        print(i, sorted(result.items(), key=lambda kv:-kv[1])[:4], flush=True)
        del scores
    means = {key: float(np.mean([row['metrics'][key] for row in study])) for key in result}
    # 每类取分块均分最高的一个，再平均以降低单次排序波动。
    families = [['plain_', 'weighted_'], ['dedup_', 'diverse_', 'both_'], ['ridge_']]
    recipe = {}
    for prefixes in families:
        best = max((key for key in means if key.startswith(tuple(prefixes))), key=means.get)
        recipe[best] = 1/3
    winner = max(means, key=means.get)
    save_json(out/'choice.json', dict(folds=study, means=means, recipe=recipe, winner=winner))
    print('Frozen', recipe, winner, flush=True)
    new = score_bank(features, labels, dev, audit, len(symptoms), len(herbs))
    y = make_labels(audit, labels, len(herbs), 'cpu').numpy()
    runs = {'diversified': assemble(new, recipe), 'blocked_best': new[winner],
            'plain': new['plain_0'], 'weighted': new['weighted_6']}
    with np.load(control/'predictions.npz') as archive:
        assert archive['user_ids'].tolist() == audit
        runs['old_submission_recipe'] = archive['original']
        runs['old_retrieval_blend'] = archive['mixed']
    seen = set(population(features, dev))
    previous = json.loads((ROOT / 'result_oof/splits.json').read_text())
    report = dict(audit_range=[audit[0],audit[-1]], count=len(audit),
                  random_overlap=diagnostics(features,labels,previous['train'],previous['audit']),
                  blocked_overlap=diagnostics(features,labels,dev,audit),
                  results={k:evaluate(v,y,audit,features,seen) for k,v in runs.items()},
                  deltas={k:paired_bootstrap_delta(runs[k],runs['old_submission_recipe'],y)
                          for k in ['diversified','blocked_best']})
    save_json(out/'report.json', report)
    print('Audit', {k:v['overall'] for k,v in report['results'].items()}, report['deltas'], flush=True)
    test_ids = sorted(test)
    final = score_bank(features, labels, ids, test_ids, len(symptoms), len(herbs))
    for name, score in [('diversified', assemble(final, recipe)), ('blocked_best', final[winner])]:
        write_submission(out/f'{name}.csv', predictions(score, test_ids))
    np.savez_compressed(out/'audit.npz', user_ids=audit, **runs)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, default=(ROOT / 'result_transfer'))
    p.add_argument('--control-dir', type=Path, default=(ROOT / 'result_block_control'))
    args = p.parse_args()
    run(args.output_dir, args.control_dir)
