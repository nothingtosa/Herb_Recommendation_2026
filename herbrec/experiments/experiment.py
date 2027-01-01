"""验证 → 统计模型 → 直接多标签分类 → 融合 → 全量重训与提交。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from herbrec.experiments.baseline import resolve_device
from herbrec.data.loader import load_data, load_name_vectors, make_labels, pad_symptoms, split_train, write_submission
from herbrec.evaluation.evaluation import blend_scores, evaluate, predictions, record_f1
from herbrec.models.multilabel import build_model, direct_features, predict_neural
from herbrec.models.statistical import StatisticalRecommender
from herbrec.training.training import fit_neural

from herbrec.paths import ROOT


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def prepare_output(path):
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f'结果目录非空，请指定新的 --output-dir: {path}')
    path.mkdir(parents=True, exist_ok=True)


def model_scores(checkpoint, inputs, rows, symptom_names, herb_names, batch_size):
    model = build_model(checkpoint['config'], symptom_names, herb_names).to(inputs.device)
    model.load_state_dict(checkpoint['state_dict'])
    return predict_neural(model, inputs, rows, batch_size)


def name_vectors(args, herbs, symptoms):
    return (load_name_vectors(args.features_dir / 'symptom_bge.npz', symptoms,
                              'symptom_ids', 'symptom_names'),
            load_name_vectors(args.features_dir / 'herb_bge.npz', herbs,
                              'item_ids', 'herb_names'))


def export_submissions(output_dir, user_ids, stat_scores, neural_scores, neural_weight):
    for filename, scores in [('submission_statistical.csv', stat_scores),
                             ('submission_neural.csv', neural_scores),
                             ('submission.csv', blend_scores(stat_scores, neural_scores, neural_weight))]:
        write_submission(output_dir / filename, predictions(scores, user_ids))


def predict_saved(args, device):
    manifest = json.loads((args.predict_from / 'ensemble.json').read_text(encoding='utf-8'))
    _, _, test, herbs, symptoms = load_data(args.data_dir)
    if herbs != manifest['herbs'] or symptoms != manifest['symptoms']:
        raise ValueError('当前词表与训练时不一致')
    sn, hn = name_vectors(args, herbs, symptoms)
    ids = sorted(test)
    stat = StatisticalRecommender.load(args.predict_from / manifest['statistical_file'])
    checkpoint = torch.load(args.predict_from / manifest['neural_file'], weights_only=True)
    x = torch.from_numpy(direct_features(test, ids, len(symptoms))).to(device)
    stat_scores = stat.predict(test, ids, **manifest['statistical_params'])
    neural_scores = model_scores(checkpoint, x, list(range(len(ids))), sn, hn, args.batch_size)
    export_submissions(args.output_dir, ids, stat_scores, neural_scores, manifest['neural_weight'])
    print(f'已加载模型并生成 {args.output_dir / "submission.csv"}', flush=True)


def run(args):
    if min(args.epochs, args.baseline_epochs, args.patience, args.batch_size, args.threads) <= 0:
        raise ValueError('轮数、耐心轮数、批量大小和线程数须为正')
    if not 0 < args.val_ratio < 1 or not 0 < args.audit_ratio < 1:
        raise ValueError('验证与独立评估比例须位于(0,1)')
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    prepare_output(args.output_dir)
    if args.predict_from:
        predict_saved(args, device)
        return
    started = time.perf_counter()
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    # 独立评估集先隔离，之后所有搜索只查看 train/validation。
    development, audit_ids = split_train(labels, args.audit_ratio, args.seed)
    train_ids, val_ids = split_train({u: labels[u] for u in development}, args.val_ratio, args.seed + 1)
    if min(len(train_ids), len(val_ids), len(audit_ids)) < 1:
        raise ValueError('数据量不足以构造三个互斥集合')
    assert not (set(train_ids) & set(val_ids) or set(train_ids) & set(audit_ids)
                or set(val_ids) & set(audit_ids))
    assert set(train_ids) | set(val_ids) | set(audit_ids) == set(labels)
    save_json(args.output_dir / 'splits.json', {'seed': args.seed, 'train': train_ids,
                                               'validation': val_ids, 'audit': audit_ids})
    all_ids = sorted(labels)
    row_for = {uid: row for row, uid in enumerate(all_ids)}
    train_rows, val_rows, audit_rows = [[row_for[u] for u in ids]
                                       for ids in [train_ids, val_ids, audit_ids]]
    y = make_labels(all_ids, labels, len(herbs), device)
    val_y, audit_y = y[val_rows].cpu().numpy(), y[audit_rows].cpu().numpy()
    direct_x = torch.from_numpy(direct_features(features, all_ids, len(symptoms))).to(device)
    sn, hn = name_vectors(args, herbs, symptoms)
    seen_sets = {tuple(sorted(features[u])) for u in train_ids}
    print(json.dumps({'device': str(device), 'torch': str(torch.__version__),
                      'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
                      'train': len(train_ids), 'validation': len(val_ids), 'audit': len(audit_ids)}), flush=True)

    # 第一阶段：统计模型。拟合时只传入训练记录的标签。
    train_labels = {u: labels[u] for u in train_ids}
    stat_candidates, best_stat, best_stat_model = [], None, None
    best_stat_val = None
    for weighted in [False, True]:
        stat = StatisticalRecommender().fit(features, train_labels, train_ids,
                                           len(symptoms), len(herbs), weighted)
        for smoothing in [1.0, 10.0, 50.0]:
            for exact in [None, 0.0, 5.0, 20.0]:
                params = {'symptom_smoothing': smoothing, 'use_exact': exact is not None,
                          'exact_smoothing': exact if exact is not None else 0.0}
                score = stat.predict(features, val_ids, **params)
                value = float(record_f1(score, val_y).mean())
                candidate = {'weighted': weighted, 'params': params, 'val_f1_at_5': value}
                stat_candidates.append(candidate)
                if best_stat is None or value > best_stat['val_f1_at_5']:
                    best_stat, best_stat_model, best_stat_val = candidate, stat, score
    validation_dir = args.output_dir / 'validation_models'
    validation_dir.mkdir()
    best_stat_model.save(validation_dir / 'statistical.npz')
    save_json(args.output_dir / 'statistical_search.json', stat_candidates)
    print(json.dumps({'best_statistical': best_stat}), flush=True)

    # 第二阶段：相同划分下的原双塔、线性BCE、线性F1加权、MLP F1加权。
    configs = [
        {'name': 'dual_tower', 'kind': 'dual_tower', 'lr': 0.001, 'dim': 32},
        {'name': 'linear_bce', 'kind': 'linear', 'lr': 0.01, 'weight_decay': 0.0001},
        {'name': 'linear_f1', 'kind': 'linear', 'lr': 0.01, 'weight_decay': 0.0001,
         'f1_weighted': True},
        {'name': 'mlp_f1', 'kind': 'mlp', 'lr': 0.003, 'weight_decay': 0.0001,
         'hidden_dim': 256, 'dropout': 0.15, 'f1_weighted': True},
    ]
    neural_candidates, best_neural = [], None
    best_neural_val, baseline_val, baseline_audit = None, None, None
    for config in configs:
        is_baseline = config['kind'] == 'dual_tower'
        x = pad_symptoms(features, all_ids, device) if is_baseline else direct_x
        checkpoint = fit_neural(config, x, y, train_rows, val_rows, sn, hn, args.seed,
                                args.batch_size, args.baseline_epochs if is_baseline else args.epochs,
                                args.baseline_epochs if is_baseline else args.patience, validation_dir)
        candidate = {'config': config, 'best_epoch': checkpoint['best_epoch'],
                     'val_f1_at_5': checkpoint['val_f1_at_5']}
        neural_candidates.append(candidate)
        values = model_scores(checkpoint, x, val_rows, sn, hn, args.batch_size)
        if is_baseline:
            baseline_val = values
            baseline_audit = model_scores(checkpoint, x, audit_rows, sn, hn, args.batch_size)
        elif best_neural is None or candidate['val_f1_at_5'] > best_neural['val_f1_at_5']:
            best_neural, best_neural_val = candidate, values

    # 第三阶段：只在验证集选融合权重，包含0/1，允许最佳方案退化为单模型。
    fusion_candidates = []
    for weight in np.linspace(0, 1, 11):
        scores = blend_scores(best_stat_val, best_neural_val, float(weight))
        fusion_candidates.append({'neural_weight': float(weight),
                                  'val_f1_at_5': float(record_f1(scores, val_y).mean())})
    best_fusion = max(fusion_candidates, key=lambda row: row['val_f1_at_5'])
    # 从此不再调整参数；audit仅生成报告，不参与选择。
    best_checkpoint = torch.load(validation_dir / f"{best_neural['config']['name']}.pt", weights_only=True)
    neural_audit = model_scores(best_checkpoint, direct_x, audit_rows, sn, hn, args.batch_size)
    stat_audit = best_stat_model.predict(features, audit_ids, **best_stat['params'])
    val_scores = {'dual_tower': baseline_val, 'statistical': best_stat_val,
                  'direct_multilabel': best_neural_val,
                  'fusion': blend_scores(best_stat_val, best_neural_val, best_fusion['neural_weight'])}
    audit_scores = {'dual_tower': baseline_audit, 'statistical': stat_audit,
                    'direct_multilabel': neural_audit,
                    'fusion': blend_scores(stat_audit, neural_audit, best_fusion['neural_weight'])}
    report = {
        'protocol': 'train/validation/audit are disjoint; all selection uses validation only; final refit uses all labeled records',
        'args': {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        'environment': {'torch': str(torch.__version__), 'numpy': np.__version__, 'device': str(device),
                        'cuda_runtime': torch.version.cuda,
                        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None},
        'data_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for directory, pattern in [(args.data_dir, '*.csv'), (args.features_dir, '*.npz')]
                        for p in sorted(directory.glob(pattern))},
        'sizes': {'train': len(train_ids), 'validation': len(val_ids), 'audit': len(audit_ids), 'test': len(test)},
        'best_statistical': best_stat, 'neural_candidates': neural_candidates,
        'best_neural': best_neural, 'fusion_candidates': fusion_candidates, 'selected_fusion': best_fusion,
        'validation': {name: evaluate(score, val_y, val_ids, features, seen_sets) for name, score in val_scores.items()},
        'audit': {name: evaluate(score, audit_y, audit_ids, features, seen_sets) for name, score in audit_scores.items()},
        'test_coverage': {'seen_combination': sum(tuple(sorted(v)) in seen_sets for v in test.values()) / len(test)},
    }
    save_json(args.output_dir / 'report.json', report)
    for filename, ids, truth, scores in [('validation_scores.npz', val_ids, val_y, val_scores),
                                          ('audit_scores.npz', audit_ids, audit_y, audit_scores)]:
        np.savez_compressed(args.output_dir / filename, user_ids=ids, targets=truth, **scores)
    print(json.dumps({'validation': {k: v['overall'] for k, v in report['validation'].items()},
                      'audit': {k: v['overall'] for k, v in report['audit'].items()},
                      'selected_fusion': best_fusion}), flush=True)

    # 第四阶段：用全部标签重训；轮数和超参数已由验证阶段固定。
    final_dir = args.output_dir / 'final'
    final_dir.mkdir()
    final_stat = StatisticalRecommender().fit(features, labels, all_ids, len(symptoms), len(herbs),
                                             best_stat['weighted'])
    final_stat.save(final_dir / 'statistical.npz')
    final_neural = fit_neural(best_neural['config'], direct_x, y, list(range(len(all_ids))), None,
                              sn, hn, args.seed, args.batch_size, best_neural['best_epoch'],
                              args.patience, final_dir)
    test_ids = sorted(test)
    test_x = torch.from_numpy(direct_features(test, test_ids, len(symptoms))).to(device)
    test_stat = final_stat.predict(test, test_ids, **best_stat['params'])
    test_neural = model_scores(final_neural, test_x, list(range(len(test_ids))), sn, hn, args.batch_size)
    manifest = {'format_version': 1, 'herbs': herbs, 'symptoms': symptoms,
                'statistical_file': 'final/statistical.npz',
                'statistical_params': best_stat['params'],
                'neural_file': f"final/{best_neural['config']['name']}.pt",
                'neural_weight': best_fusion['neural_weight'], 'normalization': 'per_row_sum',
                'selection_source': 'validation_only', 'seed': args.seed}
    save_json(args.output_dir / 'ensemble.json', manifest)
    export_submissions(args.output_dir, test_ids, test_stat, test_neural, best_fusion['neural_weight'])
    report['elapsed_seconds'] = round(time.perf_counter() - started, 2)
    report['final_neural_epochs'] = best_neural['best_epoch']
    report['final_test_seen_combination_rate'] = sum(tuple(sorted(v)) in final_stat.lookup for v in test.values()) / len(test)
    save_json(args.output_dir / 'report.json', report)
    print(f'实验完成: {args.output_dir / "report.json"}；提交文件: {args.output_dir / "submission.csv"}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_optimized')
    parser.add_argument('--predict-from', type=Path, help='加载已完成实验，仅预测，不重新训练')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=2026)
    parser.add_argument('--val-ratio', type=float, default=0.1, help='开发集中用于调参的比例')
    parser.add_argument('--audit-ratio', type=float, default=0.1, help='全部训练记录中独立评估的比例')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--baseline-epochs', type=int, default=50)
    parser.add_argument('--patience', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
