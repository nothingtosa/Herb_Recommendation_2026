"""用连续记录留出检验原提交配方。只读取项目训练标签，固定旧版超参数。"""
from herbrec.paths import ROOT
import argparse
import json
from pathlib import Path

from herbrec.experiments.oof_experiment import BaseModels, static_scores
from herbrec.experiments.experiment import name_vectors, prepare_output, save_json
from herbrec.data.loader import load_data, make_labels
from herbrec.models.stacking import fit_ranker, rank_features, rank_predict
import numpy as np
import torch


def original(base, args, train, query, path):
    # 上次门控权重为零，用折外分数按原配方拟合排序器。
    e, c = base.oof(train, path / 'oof')
    y = make_labels(train, base.labels, len(base.herbs), 'cpu').numpy()
    selection = args.selection
    data = rank_features(e, c, static_scores(e, selection['retrieval_weight']))
    ranker, _, _ = fit_ranker(data, y, None, args.device, args.seed, selection['rank_epochs'])
    torch.save({k: v.cpu() for k, v in ranker.state_dict().items()}, path / 'ranker.pt')
    base.fit(train, path / 'base')
    e, c = base.predict(query, path / 'base')
    mixed = static_scores(e, selection['retrieval_weight'])
    ranked = rank_predict(ranker, rank_features(e, c, mixed), selection['rank_strength'],
                          len(base.herbs), args.device)
    np.savez(path / 'predictions.npz', user_ids=query, prior=e[:, 0], mlp=e[:, 1],
             neighbor=e[:, 2], mixed=mixed, original=ranked)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=(ROOT / 'result_block_control'))
    parser.add_argument('--features-dir', type=Path, default=(ROOT / 'features'))
    parser.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    parser.add_argument('--confirm', action='store_true', help='另留出三个互不相交的连续区段复核')
    args = parser.parse_args()
    prior = json.loads((ROOT / 'result_oof/report.json').read_text(encoding='utf-8'))
    args.seed, args.folds = prior['seed'], prior['folds']
    args.neural_config, args.base_epochs = prior['base_config'], prior['base_epochs']
    args.batch_size, args.selection = 256, prior['selection']
    if args.selection['gate_weight'] != 0:
        raise ValueError('该对照针对已提交的零门控权重模型')
    prepare_output(args.output_dir)
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    features, labels, test, herbs, symptoms = load_data(ROOT / 'data')
    sn, hn = name_vectors(args, herbs, symptoms)
    ids = sorted(labels)
    cut = round(len(ids) * .8)
    train, audit = ids[:cut], ids[cut:]
    if args.confirm:
        audit = ids[1100:2900] + ids[9100:10900] + ids[17100:18900]
        excluded = set(audit)
        train = [u for u in ids if u not in excluded]
    base = BaseModels(args, features, {u: labels[u] for u in train}, herbs, symptoms, sn, hn,
                      torch.device(args.device))
    save_json(args.output_dir / 'split.json', {'train': train, 'audit': audit})
    original(base, args, train, audit, args.output_dir)
    print('Blocked control complete', flush=True)
