"""诊断症状分布变化，并在两个连续留出实验中比较固定的密度比加权方案。"""
import argparse
import json
from pathlib import Path

from herbrec.experiments.baseline import resolve_device
import numpy as np
import torch
from torch.nn import functional as F

from herbrec.data.loader import load_data, make_labels
from herbrec.evaluation.evaluation import normalize_scores, paired_bootstrap_delta, record_f1
from herbrec.experiments.experiment import model_scores, name_vectors, prepare_output, save_json
from herbrec.models.multilabel import direct_features
from herbrec.experiments.oof_experiment import static_scores
from herbrec.models.stacking import CandidateRanker, rank_features, rank_predict
from herbrec.training.training import fit_neural

from herbrec.paths import ROOT


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def domain_weights(source, target, seed=2026):
    """等先验三折逻辑回归。只用症状判别记录来源，返回源域折外密度比。"""
    n, m = len(source), len(target)
    x = torch.as_tensor(np.vstack([source, target]), dtype=torch.float32)
    domain = torch.cat([torch.zeros(n), torch.ones(m)])
    rng = np.random.default_rng(seed)
    fold = np.r_[rng.permutation(n) % 3, rng.permutation(m) % 3]
    scores = np.empty(n + m)
    for k in range(3):
        train = fold != k
        xt, yt = x[train], domain[train]
        count = yt.sum()
        # 两侧总权重相等，logit 近似 log(P_target(x)/P_source(x))。
        w = torch.where(yt == 1, 0.5 / count, 0.5 / (len(yt)-count))
        beta = torch.zeros(x.shape[1], requires_grad=True)
        bias = torch.zeros((), requires_grad=True)
        optimizer = torch.optim.LBFGS([beta, bias], max_iter=50, line_search_fn='strong_wolfe')

        def loss():
            optimizer.zero_grad()
            logits = xt @ beta + bias
            value = F.binary_cross_entropy_with_logits(logits, yt, weight=w, reduction='sum')
            value = value + 0.00015 * beta.square().sum()
            value.backward()
            return value

        optimizer.step(loss)
        scores[~train] = (x[~train] @ beta + bias).detach().numpy()
    if not np.isfinite(scores).all():
        raise ValueError('来源分类器产生非有限分数')
    ordered = np.sort(scores[:n])
    wins = np.searchsorted(ordered, scores[n:], side='left')
    ties = np.searchsorted(ordered, scores[n:], side='right') - wins
    weights = np.exp(np.clip(scores[:n], -np.log(4), np.log(4)))
    weights /= weights.mean()
    return weights, {'auc': float(np.mean((wins + 0.5*ties) / n)),
                     'effective_n': float(weights.sum()**2 / np.dot(weights, weights)),
                     'source_n': n, 'target_n': m}


def composition(f, train, ids):
    seen = {tuple(sorted(f[u])) for u in train}
    return {'single': float(np.mean([len(f[u]) == 1 for u in ids])),
            'unseen': float(np.mean([tuple(sorted(f[u])) not in seen for u in ids]))}


def main(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    device = resolve_device(args.device)
    prepare_output(args.output_dir)
    f, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    sn, hn = name_vectors(args, herbs, symptoms)
    previous = read(ROOT/'result_oof/report.json')
    params = previous['selection']
    if params['gate_weight'] != 0:
        raise ValueError('此实验的原排序器来自零门控权重的 OOF 版本')

    def features(ids):
        return direct_features(f, ids, len(symptoms))

    ids = sorted(labels)
    test_x = features(sorted(test))
    train_x = features(ids)
    w, summary = domain_weights(train_x, test_x)
    summary.update(composition(f, ids, sorted(test)))
    summary['train_single'] = float(np.mean([len(f[u]) == 1 for u in ids]))
    summary['unseen_symptom_records'] = int((test_x[:, :-1][:, train_x[:, :-1].sum(0)==0].sum(1)>0).sum())
    for key, weights in [('raw', None), ('weighted', w)]:
        rates = np.average(train_x[:, :-1], axis=0, weights=weights)
        summary[key+'_sum_abs_prevalence_error'] = float(np.abs(rates-test_x[:, :-1].mean(0)).sum())
    report = {'train_to_test': summary, 'evaluation': {}, 'adaptation': {}}
    for name in ['result_oof', 'result_block_control', 'result_block_confirm']:
        folder = ROOT/name
        random_split = name == 'result_oof'
        split = read(folder/('splits.json' if random_split else 'split.json'))
        train, held = split['train'], split['audit']
        assert set(train).isdisjoint(held)
        hx = features(held)
        ew, info = domain_weights(hx, test_x)
        with np.load(folder/('audit_scores.npz' if random_split else 'predictions.npz')) as archive:
            assert archive['user_ids'].tolist() == held
            old = archive['reranked' if random_split else 'original']
        truth = make_labels(held, labels, len(herbs), 'cpu').numpy()
        values = record_f1(old, truth)
        info.update(composition(f, train, held))
        info.update(raw=float(values.mean()), weighted=float(np.average(values,weights=ew)))
        report['evaluation'][name] = info
    print(json.dumps(report), flush=True)
    save_json(args.output_dir/'report.json', report)

    for name in ['result_block_control', 'result_block_confirm']:
        folder = ROOT/name
        split = read(folder/'split.json')
        train, held = split['train'], split['audit']
        tx, hx = features(train), features(held)
        weights, info = domain_weights(tx, hx)
        model_dir = args.output_dir/name
        training_y = make_labels(train, labels, len(herbs), device)
        config = dict(previous['base_config'], name='weighted_mlp')
        ckpt = fit_neural(config, torch.from_numpy(tx).to(device), training_y,
                          list(range(len(train))), None, sn, hn, previous['seed'], 256,
                          previous['base_epochs'], 1, model_dir, sample_weights=weights)
        new_mlp = normalize_scores(model_scores(ckpt, torch.from_numpy(hx).to(device),
                                               list(range(len(held))), sn, hn, 256))
        from herbrec.experiments.oof_experiment import BaseModels
        base = BaseModels(args, f, {u:labels[u] for u in train}, herbs, symptoms, sn, hn, device)
        expert, context = base.predict(held, folder/'base')
        ranker = CandidateRanker(len(herbs)).to(device)
        ranker.load_state_dict(torch.load(folder/'ranker.pt', weights_only=True))

        def ranked(e, c):
            mixed = static_scores(e, params['retrieval_weight'])
            return rank_predict(ranker, rank_features(e, c, mixed), params['rank_strength'],
                                len(herbs), device)

        with np.load(folder/'predictions.npz') as archive:
            old_mlp, old = archive['mlp'], archive['original']
        np.testing.assert_allclose(old_mlp, expert[:, 1], atol=1e-6)
        original = ranked(expert, context)
        from herbrec.evaluation.evaluation import top5
        np.testing.assert_array_equal(top5(original), top5(old))
        expert[:, 1] = new_mlp
        # 排序器只读取前三个上下文字段（支持度、症状数、近邻相似度）。
        new = ranked(expert, context)
        truth = make_labels(held, labels, len(herbs), 'cpu').numpy()
        for tag, control, candidate in [('mlp', old_mlp, new_mlp), ('pipeline', old, new)]:
            info[tag] = {'control':float(record_f1(control, truth).mean()),
                         'weighted':float(record_f1(candidate, truth).mean()),
                         'paired':paired_bootstrap_delta(candidate,control,truth)}
        np.savez_compressed(model_dir/'audit.npz', user_ids=held, train_ids=train,
                            training_weights=weights, weighted_mlp=new_mlp, weighted_pipeline=new)
        report['adaptation'][name] = info
        save_json(args.output_dir/'report.json', report)
        print(name, json.dumps(info), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', choices=['cuda','cpu','auto'], default='auto')
    parser.add_argument('--features-dir', type=Path, default=ROOT/'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT/'result_shift')
    main_args = parser.parse_args()
    main_args.batch_size = 256
    main(main_args)
