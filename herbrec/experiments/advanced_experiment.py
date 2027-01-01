"""在相同新划分上比较既有融合方案、集合注意力、药品GCN及两者组合。"""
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
from herbrec.data.loader import load_data, make_labels, pad_symptoms, split_train, write_submission
from herbrec.evaluation.evaluation import blend_scores, evaluate, paired_bootstrap_delta, predictions, record_f1
from herbrec.experiments.experiment import model_scores, name_vectors, prepare_output, save_json
from herbrec.models.multilabel import direct_features
from herbrec.models.statistical import StatisticalRecommender
from herbrec.training.training import fit_neural

from herbrec.paths import ROOT
ATTENTION_KINDS = ('attention', 'attention_graph')


def neural_inputs(config, direct, padded):
    return padded if config['kind'] in ATTENTION_KINDS else direct


def predict_bundle(args, manifest, directory, device, features, ids, herbs, symptoms):
    if manifest['herbs'] != herbs or manifest['symptoms'] != symptoms:
        raise ValueError('模型词表与当前词表不一致')
    sn, hn = name_vectors(args, herbs, symptoms)
    direct = torch.from_numpy(direct_features(features, ids, len(symptoms))).to(device)
    padded = pad_symptoms(features, ids, device)
    rows = list(range(len(ids)))
    stat = StatisticalRecommender.load(directory / manifest['statistical_file'])
    stat_scores = stat.predict(features, ids, **manifest['statistical_params'])
    control = torch.load(directory / manifest['control_file'], weights_only=True)
    control_scores = model_scores(control, direct, rows, sn, hn, args.batch_size)
    reference = blend_scores(stat_scores, control_scores, manifest['control_neural_weight'])
    output = {'reference': reference}
    if manifest['advanced_file']:
        advanced = torch.load(directory / manifest['advanced_file'], weights_only=True)
        inputs = neural_inputs(advanced['config'], direct, padded)
        output['advanced'] = model_scores(advanced, inputs, rows, sn, hn, args.batch_size)
        output['selected'] = blend_scores(reference, output['advanced'], manifest['advanced_weight'])
    else:
        output['selected'] = reference
    return output


def export(output_dir, scores, ids):
    for name, values in scores.items():
        filename = 'submission.csv' if name == 'selected' else f'submission_{name}.csv'
        write_submission(output_dir / filename, predictions(values, ids))


def run(args):
    if min(args.epochs, args.patience, args.batch_size, args.threads) <= 0:
        raise ValueError('轮数、耐心轮数、批量大小与线程数必须为正')
    device = resolve_device(args.device)
    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    prepare_output(args.output_dir)
    features, labels, test, herbs, symptoms = load_data(args.data_dir)
    if args.predict_from:
        manifest = json.loads((args.predict_from / 'ensemble.json').read_text(encoding='utf-8'))
        ids = sorted(test)
        export(args.output_dir, predict_bundle(args, manifest, args.predict_from, device,
                                               test, ids, herbs, symptoms), ids)
        print(f'已加载高级模型并生成 {args.output_dir / "submission.csv"}', flush=True)
        return
    started = time.perf_counter()
    reference_report = json.loads((args.reference_dir / 'report.json').read_text(encoding='utf-8'))
    control_config = dict(reference_report['best_neural']['config'], name='control_mlp')
    if control_config['kind'] not in ('mlp', 'linear'):
        raise ValueError('对照实验需要上一轮直接分类模型')
    control_epochs = reference_report['best_neural']['best_epoch']
    control_weight = reference_report['selected_fusion']['neural_weight']
    stat_params = reference_report['best_statistical']['params']
    stat_weighted = reference_report['best_statistical']['weighted']
    development, audit_ids = split_train(labels, args.audit_ratio, args.seed)
    train_ids, val_ids = split_train({u: labels[u] for u in development}, args.val_ratio, args.seed + 1)
    if not all([train_ids, val_ids, audit_ids]):
        raise ValueError('训练、验证和留出集均须非空')
    groups = list(map(set, [train_ids, val_ids, audit_ids]))
    if any(groups[i] & groups[j] for i in range(3) for j in range(i)):
        raise ValueError('训练/验证/留出集发生交集')
    save_json(args.output_dir / 'splits.json', {'seed': args.seed, 'train': train_ids,
                                               'validation': val_ids, 'audit': audit_ids})
    ids = sorted(labels)
    lookup = {u: i for i, u in enumerate(ids)}
    train_rows, val_rows, audit_rows = [[lookup[u] for u in group] for group in [train_ids, val_ids, audit_ids]]
    direct = torch.from_numpy(direct_features(features, ids, len(symptoms))).to(device)
    padded = pad_symptoms(features, ids, device)
    targets = make_labels(ids, labels, len(herbs), device)
    val_y, audit_y = targets[val_rows].cpu().numpy(), targets[audit_rows].cpu().numpy()
    sn, hn = name_vectors(args, herbs, symptoms)
    validation_dir = args.output_dir / 'validation_models'
    validation_dir.mkdir()
    print(json.dumps({'device': str(device), 'seed': args.seed, 'train': len(train_ids),
                      'validation': len(val_ids), 'audit': len(audit_ids),
                      'control_fixed_epochs': control_epochs}), flush=True)

    # 既有方案从头重训，仅使用本轮训练记录；不加载上一轮已接触留出标签的权重。
    stat = StatisticalRecommender().fit(features, {u: labels[u] for u in train_ids}, train_ids,
                                       len(symptoms), len(herbs), stat_weighted)
    stat.save(validation_dir / 'statistical.npz')
    control = fit_neural(control_config, direct, targets, train_rows, None, sn, hn, args.seed,
                          args.batch_size, control_epochs, args.patience, validation_dir)
    control_val = model_scores(control, direct, val_rows, sn, hn, args.batch_size)
    stat_val = stat.predict(features, val_ids, **stat_params)
    reference_val = blend_scores(stat_val, control_val, control_weight)
    val_scores = {'reference': reference_val, 'control_mlp': control_val, 'statistical': stat_val}
    configs = [dict(name=kind, kind=kind, lr=.001 if kind != 'graph' else .002,
                    hidden_dim=256, dropout=.15, weight_decay=.0001, f1_weighted=True,
                    attention_dim=64, heads=4, attention_layers=1, graph_dim=64,
                    min_support=5, top_k=16)
               for kind in ['attention', 'graph', 'attention_graph']]
    candidates, fusion_search = [], []
    selected = {'model': None, 'advanced_weight': 0.0,
                'val_f1_at_5': float(record_f1(reference_val, val_y).mean())}
    for config in configs:
        x = neural_inputs(config, direct, padded)
        checkpoint = fit_neural(config, x, targets, train_rows, val_rows, sn, hn, args.seed,
                                args.batch_size, args.epochs, args.patience, validation_dir)
        score = model_scores(checkpoint, x, val_rows, sn, hn, args.batch_size)
        val_scores[config['name']] = score
        candidate = {'config': config, 'best_epoch': checkpoint['best_epoch'],
                     'val_f1_at_5': float(record_f1(score, val_y).mean())}
        if 'adjacency' in checkpoint['state_dict']:
            graph = checkpoint['state_dict']['adjacency']
            candidate['graph'] = {'fit_records': len(train_ids),
                                  'directed_edges_without_self': int((graph > 0).sum()) - len(herbs),
                                  'isolated_nodes': int(((graph > 0).sum(dim=1) == 1).sum())}
        candidates.append(candidate)
        for weight in np.linspace(0, 1, 11):
            value = float(record_f1(blend_scores(reference_val, score, float(weight)), val_y).mean())
            entry = {'model': config['name'], 'advanced_weight': float(weight), 'val_f1_at_5': value}
            fusion_search.append(entry)
            if value > selected['val_f1_at_5']:
                selected = entry
    # 冻结所有候选和权重后才计算本轮audit分数，不据此再次选模型。
    audit_control = model_scores(control, direct, audit_rows, sn, hn, args.batch_size)
    audit_stat = stat.predict(features, audit_ids, **stat_params)
    audit_reference = blend_scores(audit_stat, audit_control, control_weight)
    audit_scores = {'reference': audit_reference, 'control_mlp': audit_control, 'statistical': audit_stat}
    for config in configs:
        checkpoint = torch.load(validation_dir / f"{config['name']}.pt", weights_only=True)
        audit_scores[config['name']] = model_scores(checkpoint, neural_inputs(config, direct, padded),
                                                    audit_rows, sn, hn, args.batch_size)
    if selected['model']:
        val_scores['selected'] = blend_scores(reference_val, val_scores[selected['model']], selected['advanced_weight'])
        audit_scores['selected'] = blend_scores(audit_reference, audit_scores[selected['model']], selected['advanced_weight'])
    else:
        val_scores['selected'], audit_scores['selected'] = reference_val, audit_reference
    seen = {tuple(sorted(features[u])) for u in train_ids}
    report = {
        'protocol': 'new random split; all models refit from scratch; graph and priors use training labels only; selection uses validation only',
        'limitation': 'same labeled dataset was used in prior experiments and full refits; this audit is not a new external test set',
        'args': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        'environment': {'torch': str(torch.__version__), 'device': str(device), 'cuda_runtime': torch.version.cuda,
                        'gpu': torch.cuda.get_device_name(device) if device.type == 'cuda' else None},
        'reference_report_sha256': hashlib.sha256((args.reference_dir / 'report.json').read_bytes()).hexdigest(),
        'data_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                        for directory, pattern in [(args.data_dir, '*.csv'), (args.features_dir, '*.npz')]
                        for p in sorted(directory.glob(pattern))},
        'sizes': {'train': len(train_ids), 'validation': len(val_ids), 'audit': len(audit_ids), 'test': len(test)},
        'control': {'config': control_config, 'epochs': control_epochs, 'neural_weight': control_weight,
                    'statistical_params': stat_params, 'statistical_weighted': stat_weighted},
        'candidates': candidates, 'fusion_search': fusion_search, 'selected': selected,
        'audit_paired_comparison': paired_bootstrap_delta(audit_scores['selected'], audit_reference, audit_y),
        'validation': {name: evaluate(score, val_y, val_ids, features, seen) for name, score in val_scores.items()},
        'audit': {name: evaluate(score, audit_y, audit_ids, features, seen) for name, score in audit_scores.items()},
    }
    save_json(args.output_dir / 'report.json', report)
    for filename, users, truth, scores in [('validation_scores.npz', val_ids, val_y, val_scores),
                                          ('audit_scores.npz', audit_ids, audit_y, audit_scores)]:
        np.savez_compressed(args.output_dir / filename, user_ids=users, targets=truth, **scores)
    print(json.dumps({'selected': selected, 'audit': {k: v['overall']['f1_at_5'] for k, v in report['audit'].items()}}), flush=True)

    final_dir = args.output_dir / 'final'
    final_dir.mkdir()
    all_rows = list(range(len(ids)))
    final_stat = StatisticalRecommender().fit(features, labels, ids, len(symptoms), len(herbs), stat_weighted)
    final_stat.save(final_dir / 'statistical.npz')
    fit_neural(control_config, direct, targets, all_rows, None, sn, hn, args.seed, args.batch_size,
               control_epochs, args.patience, final_dir)
    advanced_file = None
    if selected['model']:
        best = next(c for c in candidates if c['config']['name'] == selected['model'])
        fit_neural(best['config'], neural_inputs(best['config'], direct, padded), targets,
                   all_rows, None, sn, hn, args.seed, args.batch_size, best['best_epoch'],
                   args.patience, final_dir)
        advanced_file = f"final/{selected['model']}.pt"
    manifest = {'format_version': 2, 'herbs': herbs, 'symptoms': symptoms,
                'statistical_file': 'final/statistical.npz', 'statistical_params': stat_params,
                'control_file': 'final/control_mlp.pt', 'control_neural_weight': control_weight,
                'advanced_file': advanced_file, 'advanced_weight': selected['advanced_weight'],
                'normalization': 'per_row_sum', 'selection_source': 'validation_only', 'seed': args.seed}
    save_json(args.output_dir / 'ensemble.json', manifest)
    test_ids = sorted(test)
    export(args.output_dir, predict_bundle(args, manifest, args.output_dir, device,
                                          test, test_ids, herbs, symptoms), test_ids)
    report['elapsed_seconds'] = round(time.perf_counter() - started, 2)
    save_json(args.output_dir / 'report.json', report)
    print(f'高级实验完成: {args.output_dir / "report.json"}；提交文件: {args.output_dir / "submission.csv"}', flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--features-dir', type=Path, default=ROOT / 'features')
    parser.add_argument('--reference-dir', type=Path, default=ROOT / 'result_optimized')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'result_advanced')
    parser.add_argument('--predict-from', type=Path)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--seed', type=int, default=20261209)
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--patience', type=int, default=15)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--val-ratio', type=float, default=.1)
    parser.add_argument('--audit-ratio', type=float, default=.1)
    return parser.parse_args()


if __name__ == '__main__':
    run(parse_args())
