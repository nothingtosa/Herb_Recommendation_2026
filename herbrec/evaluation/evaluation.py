"""稳定 Top-5、比赛指标、分组评估，以及可比较的融合分数。"""
import numpy as np


def top5(scores):
    scores = np.asarray(scores)
    if scores.ndim != 2 or scores.shape[1] < 5 or not np.isfinite(scores).all():
        raise ValueError('分数须为至少5列的有限二维矩阵')
    return np.argsort(-scores, axis=1, kind='stable')[:, :5]


def record_f1(scores, targets):
    if scores.shape != targets.shape or len(scores) == 0:
        raise ValueError('预测与真实标签须形状相同且非空')
    hits = np.take_along_axis(targets, top5(scores), axis=1).sum(axis=1)
    return 2.0 * hits / (5.0 + targets.sum(axis=1))


def normalize_scores(scores):
    scores = np.asarray(scores, dtype=np.float32)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('融合前须提供非负有限分数')
    return scores / np.maximum(scores.sum(axis=1, keepdims=True), 1e-12)


def blend_scores(statistical, neural, neural_weight):
    if not 0 <= neural_weight <= 1 or statistical.shape != neural.shape:
        raise ValueError('融合权重须位于[0,1]且分数形状一致')
    return ((1 - neural_weight) * normalize_scores(statistical)
            + neural_weight * normalize_scores(neural))


def evaluate(scores, targets, user_ids, features, seen_sets):
    values = record_f1(scores, targets)
    lengths = np.array([len(features[u]) for u in user_ids])
    seen = np.array([tuple(sorted(features[u])) in seen_sets for u in user_ids])
    masks = {'overall': np.ones(len(user_ids), dtype=bool), 'single_symptom': lengths == 1,
             'multiple_symptoms': lengths > 1, 'seen_combination': seen,
             'unseen_combination': ~seen}
    return {name: {'count': int(mask.sum()),
                   'f1_at_5': float(values[mask].mean()) if mask.any() else None}
            for name, mask in masks.items()}


def predictions(scores, user_ids):
    if len(scores) != len(user_ids) or len(set(user_ids)) != len(user_ids):
        raise ValueError('分数与唯一记录ID必须一一对应')
    return {uid: row.tolist() for uid, row in zip(user_ids, top5(scores))}


def paired_bootstrap_delta(candidate, reference, targets, seed=2026, samples=2000):
    """按记录配对重采样，报告分差的近似区间；不用于选择模型。"""
    if samples < 1:
        raise ValueError('重采样次数须为正')
    delta = record_f1(candidate, targets) - record_f1(reference, targets)
    rng = np.random.default_rng(seed)
    means = []
    for start in range(0, samples, 64):
        rows = rng.integers(len(delta), size=(min(64, samples - start), len(delta)))
        means.extend(delta[rows].mean(axis=1, dtype=np.float64).tolist())
    return {'mean_delta': float(delta.mean(dtype=np.float64)),
            'ci95': np.quantile(means, [.025, .975]).tolist(),
            'samples': samples, 'seed': seed, 'unit': 'prescription_record',
            'selection_uses_this_result': False}
