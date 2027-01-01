"""在相同处方不跨组的划分上选择融合方案，复核并导出候选表。"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

from herbrec.experiments.cross_domain import ROOT, read, full_scores
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.evaluation.evaluation import predictions, record_f1
from herbrec.experiments.experiment import name_vectors, prepare_output, save_json
from herbrec.models.formula_experts import expert_scores
from herbrec.experiments.transfer_submission import read_candidate


def candidate(bank, reference, recipe):
    score = bank[recipe['model']]
    return (1-recipe['weight'])*reference + recipe['weight']*score


def choose(bank, reference, truth):
    options = []
    for name in bank:
        for weight in (.15, .30, .50, .75, 1.):
            recipe = dict(model=name, weight=weight)
            f1 = record_f1(candidate(bank, reference, recipe), truth)
            options.append(dict(**recipe, f1=float(f1.mean())))
    return max(options, key=lambda row: row['f1']), options


def compare(score, reference, truth, ids, labels):
    """处方为重采样单位，保留同一完整处方的全部行。"""
    old = record_f1(reference, truth)
    new = record_f1(score, truth)
    lookup = {}
    index = [lookup.setdefault(frozenset(labels[u]), len(lookup)) for u in ids]
    count = np.bincount(index)
    diff = np.bincount(index, weights=new-old)
    rng = np.random.default_rng(20261215)
    boot = []
    for _ in range(32):
        ix = rng.integers(len(count), size=(64, len(count)))
        boot.extend(diff[ix].sum(1)/count[ix].sum(1))
    return dict(n=len(ids), groups=len(count), reference=float(old.mean()), candidate=float(new.mean()),
                delta=float((new-old).mean()), formula_ci95=np.quantile(boot, [.025,.975]).tolist())


def run(args):
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    out = args.output_dir
    prepare_output(out)
    f, labels, test, herbs, symptoms = load_data(ROOT/'data')
    device = torch.device(args.device)
    args.batch_size = 256
    sn, hn = name_vectors(args, herbs, symptoms)
    reference_path = ROOT/'result_cross_domain/submission.csv'
    report = {'reference':f'{reference_path.relative_to(ROOT).as_posix()} (guarded)',
              'limitations':'Historical data reused. Blocks are retrospective. Test labels unavailable.'}

    def bank_for(train, query):
        bank, info = expert_scores(f, {u:labels[u] for u in train}, train, query,
                                   len(symptoms), len(herbs), device)
        bank['ensemble'] = .25*bank['expected'] + .25*bank['damped'] + .5*bank['moe']
        return bank, info

    split = read(args.study/'split.json')
    assert sorted(split['train']+split['validation']+split['audit']) == sorted(labels)
    assert sum(len({frozenset(labels[u]) for u in part}) for part in split.values()) == len(
        {frozenset(v) for v in labels.values()})
    with np.load(args.study/'scores.npz') as z:
        assert z['user_ids'].tolist() == split['validation']+split['audit']
        references = np.split(z['guarded'], [len(split['validation'])])
    train, val = split['train'], split['validation']
    truth = make_labels(val, labels, len(herbs), 'cpu').numpy()
    bank, info = bank_for(train, val)
    pick, options = choose(bank, references[0], truth)
    report['selection'] = dict(selected=pick, options=options, validation_reference=float(
        record_f1(references[0], truth).mean()), clusters=info)
    save_json(out/'selection.json', report['selection'])
    print('Validation', report['selection']['validation_reference'], pick, flush=True)

    def review(name, rows, query, ref):
        y = make_labels(query, labels, len(herbs), 'cpu').numpy()
        scores, _ = bank_for(rows, query)
        selected = candidate(scores, ref, pick)
        result = compare(selected, ref, y, query, labels)
        print(name, result, flush=True)
        result['standalone'] = {k: float(record_f1(v, y).mean()) for k,v in scores.items()}
        report[name] = result
        save_json(out/'report.json', report)

    review('audit', train, split['audit'], references[1])
    for folder in ['result_block_control', 'result_block_confirm']:
        block = read(ROOT/folder/'split.json')
        with np.load(ROOT/'result_cross_domain'/folder/'scores.npz') as z:
            assert z['user_ids'].tolist() == block['audit']
            review(folder, block['train'], block['audit'], z['guarded'])

    recipe = read(ROOT/'result_transfer/choice.json')['recipe']
    ids, _, runs = full_scores(args, device, f, labels, test, herbs, symptoms, sn, hn, recipe)
    ref = runs['guarded']
    previous = read_candidate(reference_path, ids, len(herbs))
    assert predictions(ref, ids) == previous
    bank, info = bank_for(sorted(labels), ids)
    values = candidate(bank, ref, pick)
    pred = predictions(values, ids)
    path = out/'submission.csv'
    write_submission(path, pred)
    assert read_candidate(path, ids, len(herbs)) == pred
    delta = [len(set(pred[i])-set(previous[i])) for i in ids]
    report['export'] = dict(rows=len(ids), changed_sets=sum(d>0 for d in delta),
                            replaced_items=sum(delta), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            reference_reproduced=True, clusters=info)
    save_json(out/'report.json', report)
    print(path, 'changed sets', report['export']['changed_sets'], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study', type=Path, default=ROOT/'result_domain_validation')
    p.add_argument('--features-dir', type=Path, default=ROOT/'features')
    p.add_argument('--output-dir', type=Path, default=ROOT/'result_domain_experts')
    p.add_argument('--device', choices=['cuda','cpu'], default='cuda')
    run(p.parse_args())
