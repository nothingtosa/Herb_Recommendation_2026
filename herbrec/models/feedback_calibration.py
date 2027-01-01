"""用已有候选表的汇总得分差，正则化估计每味药的总体偏差。"""
import numpy as np
from herbrec.evaluation.evaluation import top5


def indicators(scores):
    picks = np.zeros_like(scores, dtype=np.float32)
    np.put_along_axis(picks, top5(scores), 1., axis=1)
    return picks


def calibrate(base, histories, scores, shrink=1.):
    """只拟合两次换药的整体效应。按记录间的波动和药品先验对系数收缩。"""
    if len(histories) != len(scores) or len(scores)<2 or shrink<=0:
        raise ValueError('历史预测、分数与收缩参数不匹配')
    if any(a.shape != base.shape for a in histories) or not np.isfinite(base).all():
        raise ValueError('历史预测与当前预估贡献必须对齐')
    # 设计矩阵按药汇总换药前后的期望 F1 贡献差，公共的药抵消。
    b = base.astype(np.float64)
    prev = indicators(histories[0])
    changes, variances = [], []
    for item in histories[1:]:
        cur = indicators(item)
        change = cur-prev
        changes.append((change*b).mean(0))
        # 单药贡献约 0.18，估计换药损益的抽样噪声。
        variances.append(float((abs(change)*b).sum()*.18/len(b)**2))
        prev = cur
    x = np.array(changes)
    residual = np.diff(scores) - x.sum(1)
    covariance = np.diag(np.array(variances)*shrink/.35**2 + 1.e-10)
    adjustment = x.T @ np.linalg.solve(x@x.T + covariance, residual)
    return np.clip(adjustment, -.35, .35), dict(predicted=x.sum(1).tolist(),
        observed=np.diff(scores).tolist(), residual=residual.tolist())


def simulate(base, histories, y, ids, labels):
    """把相同完整处方整组分到同一侧。每半只用另一半历史表的三个总分。"""
    groups = {}
    index = np.array([groups.setdefault(frozenset(labels[i]), len(groups)) for i in ids])
    side = np.random.default_rng(481).permutation(len(groups))[index] % 2
    if len(np.unique(side))<2:
        raise ValueError('至少需要两种处方')
    contribution = 2*y/(5+y.sum(1, keepdims=True))
    records = np.array([(contribution*indicators(h)).sum(1) for h in histories])
    out = np.empty_like(base)
    for fold in (0,1):
        src = side != fold
        delta, _ = calibrate(base[src], [v[src] for v in histories], records[:,src].mean(1))
        out[~src] = delta
    return out


def enrichment(x, y, test):
    """按症状边际频率变化估计药品倾向，并向零收缩稀有药品。"""
    ratio = (test.sum(0)*(len(x)/len(test))+20)/(x.sum(0)+20)
    r = (x @ np.log(ratio).clip(-1.5,1.5)) / np.sqrt(x.sum(1))
    return ((r-r.mean()) @ y / (y.sum(0)+80)).clip(-.3,.3)
