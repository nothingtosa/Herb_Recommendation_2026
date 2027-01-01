"""检查重训权重可加载，并验证重新加载后的预测与训练时导出一致。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch

from herbrec.experiments.baseline import recommend, resolve_device
from herbrec.data.loader import load_data, write_submission
from herbrec.experiments.experiment import name_vectors, predict_saved, save_json
from herbrec.experiments.advanced_experiment import predict_bundle, export as export_advanced
from herbrec.models.model import HerbRecommender
from herbrec.models.multilabel import build_model
from herbrec.experiments.oof_experiment import BaseModels, stages, export as export_oof
from herbrec.models.stacking import AdaptiveGate, CandidateRanker
from herbrec.experiments.transfer_submission import read_candidate

from herbrec.paths import ROOT


def run(args):
    device = resolve_device(args.device)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    model_root = args.model_dir.resolve()
    output = args.output_dir.resolve() if args.output_dir else model_root / 'verification'
    if output.exists():
        raise FileExistsError(f'Verification directory already exists: {output}')
    output.mkdir()
    _, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    ids = sorted(test)
    config = SimpleNamespace(features_dir=ROOT / 'features', data_dir=ROOT / 'data', batch_size=256)
    sn, hn = name_vectors(config, herbs, symptoms)
    report = {'device': str(device), 'torch': str(torch.__version__), 'test_records': len(ids), 'checkpoints': [], 'predictions': {}}
    # Exercise strict state loading for every checkpoint, including graph buffers.
    for path in sorted(model_root.rglob('*.pt')):
        checkpoint = torch.load(path, map_location='cpu', weights_only=True)
        if 'config' in checkpoint:
            model = build_model(checkpoint['config'], sn, hn)
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            tensors = checkpoint['state_dict'].values()
        elif 'gate' in checkpoint:
            gate = AdaptiveGate()
            gate.load_state_dict(checkpoint['gate'], strict=True)
            ranker = CandidateRanker(len(herbs))
            ranker.load_state_dict(checkpoint['ranker'], strict=True)
            tensors = [*checkpoint['gate'].values(), *checkpoint['ranker'].values()]
        else:
            model = HerbRecommender(sn, hn, checkpoint['dim'])
            model.load_state_dict(checkpoint['state_dict'], strict=True)
            tensors = checkpoint['state_dict'].values()
        assert all(torch.isfinite(value).all() for value in tensors)
        report['checkpoints'].append({'path': str(path.relative_to(model_root)), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})

    for stage in ['baseline', 'optimized', 'advanced', 'oof']:
        saved = model_root / stage
        stage_out = output / stage
        stage_out.mkdir()
        config.output_dir, config.predict_from = stage_out, saved
        if stage == 'baseline':
            checkpoint = torch.load(saved / 'model.pt', weights_only=True)
            model = HerbRecommender(sn, hn, checkpoint['dim']).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            write_submission(stage_out / 'submission.csv', recommend(model, test, ids, 256, device))
        elif stage == 'optimized':
            predict_saved(config, device)
        elif stage == 'advanced':
            manifest = json.loads((saved / 'ensemble.json').read_text(encoding='utf-8'))
            export_advanced(stage_out, predict_bundle(config, manifest, saved, device, test, ids, herbs, symptoms), ids)
        else:
            manifest = json.loads((saved / 'ensemble.json').read_text(encoding='utf-8'))
            state = torch.load(saved / 'final/meta.pt', weights_only=True)
            gate = AdaptiveGate().to(device)
            gate.load_state_dict(state['gate'])
            ranker = CandidateRanker(len(herbs)).to(device)
            ranker.load_state_dict(state['ranker'])
            base = BaseModels(config, test, labels, herbs, symptoms, sn, hn, device)
            expert, context = base.predict(ids, saved / 'final/base')
            export_oof(stage_out, stages(expert, context, gate, ranker, manifest['selection'], device), ids)
        comparisons = []
        for file in stage_out.glob('*.csv'):
            assert file.read_bytes() == (saved / file.name).read_bytes(), f'Reloaded predictions differ: {stage}/{file.name}'
            assert len(read_candidate(file, ids, len(herbs))) == len(ids)
            comparisons.append(file.name)
        report['predictions'][stage] = {'exact_match': True, 'files': comparisons}
        print(json.dumps({'verified': stage, 'records': len(ids), 'files': comparisons}), flush=True)

    status_path = model_root / 'rebuild_status.json'
    status = json.loads(status_path.read_text(encoding='utf-8-sig'))
    final_sha = hashlib.sha256((ROOT / 'result_chapter/submission.csv').read_bytes()).hexdigest()
    assert final_sha.upper() == status['final_submission_sha256'].upper()
    report['original_final_submission_unchanged'] = True
    report['weights_count'] = len(report['checkpoints'])
    report['historical_configuration_matches'] = {}
    for name, keys in {
        'optimized': ['best_statistical', 'best_neural', 'selected_fusion'],
        'advanced': ['selected'],
        'oof': ['selection', 'base_config', 'base_epochs', 'seed', 'folds'],
    }.items():
        old = json.loads((ROOT / 'experiments/reports' / f'{name}.json').read_text(encoding='utf-8'))
        new = json.loads((model_root / name / 'report.json').read_text(encoding='utf-8'))
        report['historical_configuration_matches'][name] = all(old[key] == new[key] for key in keys)
    report_path = model_root / 'verification.json' if args.output_dir is None else output / 'report.json'
    save_json(report_path, report)
    status['status'] = 'verified'
    save_json(status_path, status)
    print(json.dumps({'weights': report['weights_count'], 'all_reloaded_predictions_match': True}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, default=ROOT / 'result_models')
    parser.add_argument('--output-dir', type=Path, help='另存重载校验结果，避免覆盖已有校验目录')
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='cuda')
    run(parser.parse_args())
