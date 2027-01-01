"""处方聚类、症状门控及每种药对宏 F1@5 的期望贡献。"""
from collections import Counter

import numpy as np
import torch
from torch.nn import functional as F

from herbrec.data.loader import make_labels
from herbrec.models.statistical import symptom_matrix


def cluster_formulas(y, k, seed):
    """在训练集的药品集合上做球面 K-means，轻度降低常用药的影响。"""
    scale = (1 + torch.log((1+len(y))/(1+y.sum(0)))).sqrt()
    x = F.normalize(y * scale)
    init = np.random.default_rng(seed).choice(len(x), k, replace=False)
    centers = x[init]
    for _ in range(24):
        assignment = (x @ centers.T).argmax(1)
        indicator = F.one_hot(assignment, k).float()
        centers = F.normalize(indicator.T @ x)
    return assignment


def contributions(y):
    # Top5 集合的总分等于五个单药贡献之和，无需假设药品互相独立。
    return 2 * y / (5 + y.sum(dim=1, keepdim=True))


def normalize(a):
    return a / a.sum(1, keepdim=True).clamp_min(1.e-9)


def adapt_gate(gate, prior):
    """在目标批次上估计专家占比，向训练先验收缩以控制小簇的波动。"""
    adjusted = gate
    for _ in range(5):
        frequency = .65*adjusted.mean(0) + .35*prior
        adjusted = normalize(gate*(frequency/prior.clamp_min(1.e-8)).clamp(.5, 2))
    return adjusted


@torch.no_grad()
def expert_scores(features, labels, train, query, ns, nh, device, k=16, seed=317):
    if set(train) & set(query) or set(train) != set(labels):
        raise ValueError('专家只允许访问当前训练标签，训练和预测记录必须分离')
    # 查询按唯一组合压缩。校正专家占比时恢复每条记录的权重。
    keys = [tuple(sorted(features[u])) for u in train+query]
    lookup = {key: i for i, key in enumerate(sorted(set(keys)))}
    group = torch.tensor([lookup[key] for key in keys], device=device)
    inv = group[len(train):]
    q = torch.from_numpy(symptom_matrix(list(lookup), range(len(lookup)), ns)).to(device)
    x = q[group[:len(train)]]
    y = make_labels(train, labels, nh, device)
    value = contributions(y)
    freq = Counter(frozenset(labels[u]) for u in train)
    damp = torch.tensor([freq[frozenset(labels[u])]**(-.5) for u in train], device=device)
    # 只对训练数据求和。稀疏映射避免在 GPU 上非确定性地累加重复索引。
    groups = [[] for _ in lookup]
    for i, key in enumerate(keys[:len(train)]):
        groups[lookup[key]].append(i)

    def exact(values):
        out = torch.zeros((len(groups), values.shape[1]), device=device)
        for j, rows in enumerate(groups):
            if rows:
                out[j] = values[rows].sum(0)
        return out

    counts = torch.tensor([len(rows) for rows in groups], device=device)[:, None]
    lengths = q.sum(1, keepdim=True)
    combined = exact(torch.cat((value, value*damp[:, None], damp[:, None]), 1))
    sums, shrunk, support = combined.split([nh, nh, 1], 1)

    def pooled(v, total, local, n):
        mean = v.sum(0)/total.sum()
        per_symptom = (x.T @ v + 6*mean) / (x.T @ total + 6)
        return (local + 25*(q @ per_symptom)/lengths) / (n + 25)

    global_score = pooled(value, torch.ones_like(damp[:, None]), sums, counts)
    dedup = pooled(value*damp[:, None], damp[:, None], shrunk, support)
    clusters = cluster_formulas(y, k, seed)
    codes = F.one_hot(clusters, k).float()
    prior = codes.mean(0)
    # 门控仅用症状。单症状统计带平滑，多症状组合取温和的似然比乘积。
    posterior = (x.T @ codes + 20*prior) / (x.sum(0)[:, None]+20)
    log_ratio = torch.log((posterior+1.e-8)/(prior+1.e-8))
    gate = ((q @ log_ratio)/lengths.sqrt() + torch.log(prior+1.e-8)).softmax(1)
    gate = (exact(codes) + 30*gate)/(counts+30)
    corrected = adapt_gate(gate[inv], prior)
    mixture = torch.zeros_like(global_score)
    adapted = torch.zeros((len(query), nh), device=device)
    for j in range(k):
        mask = clusters == j
        if not mask.any():
            continue
        xx, vv = x[mask], value[mask]
        table = (xx.T @ vv + 12*vv.mean(0))/(xx.sum(0)[:, None] + 12)
        score = (q @ table)/lengths
        mixture += gate[:, j:j+1]*score
        adapted += corrected[:, j:j+1]*score[inv]
    # 保留有足够支持的完全匹配证据。
    mixture = (sums + 55*mixture)/(counts+55)
    adapted = (sums[inv] + 55*adapted)/(counts[inv]+55)
    outputs = {'expected': global_score[inv], 'damped': dedup[inv],
               'moe': mixture[inv], 'adapted': adapted}
    info = dict(sizes=codes.sum(0).int().tolist(), mean_gate=gate[inv].mean(0).tolist(),
                adapted_gate=corrected.mean(0).tolist())
    return {name: normalize(a).cpu().numpy() for name, a in outputs.items()}, info
