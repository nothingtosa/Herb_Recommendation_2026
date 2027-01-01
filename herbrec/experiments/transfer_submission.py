"""仅在低支持度的已见组合上切换预测，用另一组区段复核，并校验最终文件。"""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch

from herbrec.experiments.block_transfer import score_bank, assemble, population
from herbrec.data.loader import load_data, make_labels, write_submission
from herbrec.evaluation.evaluation import predictions, paired_bootstrap_delta, record_f1
from herbrec.experiments.experiment import save_json
from herbrec.evaluation.metrics import f1_at_5

from herbrec.paths import ROOT
OUT = ROOT / 'result_transfer'
CHECK = ROOT / 'result_block_confirm'


def read_candidate(path, ids, item_count):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream, strict=True)
        if reader.fieldnames != ['user_id', 'item_ids']:
            raise ValueError('提交表头不正确')
        result = {}
        for row in reader:
            uid = int(row['user_id'])
            items = json.loads(row['item_ids'])
            if (uid in result or not isinstance(items, list) or len(items) != 5
                    or len(set(items)) != 5
                    or not all(type(i) is int and 0 <= i < item_count for i in items)):
                raise ValueError(f'提交记录非法 {uid}')
            result[uid] = items
    if set(result) != set(ids):
        raise ValueError('测试ID未完整覆盖')
    return result


def switch_mask(features, train, query):
    counts = population(features, train)
    support = np.array([counts[tuple(sorted(features[u]))] for u in query])
    return (support > 0) & (support < 30)


def confirm(features, labels, herbs, symptoms, recipe):
    split = json.loads((CHECK/'split.json').read_text())
    train, audit = split['train'], split['audit']
    assert set(train).isdisjoint(audit) and set(train).union(audit) == set(labels)
    assert len(audit) == 5400 and max(audit) < 21610
    with np.load(CHECK/'predictions.npz', allow_pickle=False) as data:
        assert data['user_ids'].tolist() == audit
        old = data['original']
    held_out = {u: labels[u] for u in train}
    bank = score_bank(features, held_out, train, audit, len(symptoms), len(herbs))
    new = assemble(bank, recipe)
    mask = switch_mask(features, train, audit)
    switched = np.where(mask[:, None], new, old)
    truth = {u: labels[u] for u in audit}
    y = make_labels(audit, truth, len(herbs), 'cpu').numpy()
    result = {'recipe':recipe, 'support_range':[1,29], 'count':len(audit), 'routed':int(mask.sum())}
    for name, score in [('old',old),('switched',switched)]:
        values = record_f1(score, y)
        actual = f1_at_5(predictions(score, audit), truth)
        assert abs(actual - values.mean()) < 1e-6
        result[name] = {'overall':actual, 'routed_only':float(values[mask].mean()),
                        'blocks':[float(v.mean()) for v in np.split(values,3)]}
    result['difference'] = paired_bootstrap_delta(switched, old, y)
    return result


def export(features, labels, test, herbs):
    ids = sorted(test)
    old = read_candidate(ROOT/'result_oof/submission.csv', ids, len(herbs))
    new = read_candidate(OUT/'diversified.csv', ids, len(herbs))
    mask = switch_mask(features, sorted(labels), ids)
    combined = {u: new[u] if route else old[u] for u, route in zip(ids, mask)}
    filename = OUT/'submission.csv'
    if filename.exists():
        raise FileExistsError(filename)
    write_submission(filename, combined)
    assert read_candidate(filename, ids, len(herbs)) == combined
    difference = [len(set(old[u]) - set(combined[u])) for u in ids]
    return dict(rows=len(ids), routed=int(mask.sum()), changed_sets=sum(d>0 for d in difference),
                replaced_items=sum(difference), sha256=hashlib.sha256(filename.read_bytes()).hexdigest())


if __name__ == '__main__':
    torch.set_num_threads(4)
    features, labels, test, herbs, symptoms = load_data(ROOT/'data')
    choice = json.loads((OUT/'choice.json').read_text(encoding='utf-8'))
    report = confirm(features, labels, herbs, symptoms, choice['recipe'])
    report['test'] = export(features, labels, test, herbs)
    report['limitations'] = 'Rule designed on suffix split. Confirmation blocks disjoint from suffix, but part of earlier cross-validation. No platform labels.'
    save_json(OUT/'confirmation.json', report)
    print(json.dumps(report, indent=2))
