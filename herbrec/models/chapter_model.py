"""方书区段的整体药品偏移与逐症状偏移。仅使用聚合统计。"""
import numpy as np
from herbrec.evaluation.evaluation import normalize_scores
from herbrec.experiments.shizhen_experiment import population_model, source_weights, contrast


def indexed(rows, values, ns, nh):
    x,y,quality,modern=population_model(rows,ns,nh)
    revised=[dict(row,number=v[0]) for row,v in zip(rows,values,strict=True)]
    certainty=np.asarray([.8 if tag in ('imputed','outlier') else 1. for _,tag in values],np.float32)
    hits=np.asarray([r['hits'] for r in rows],np.float32)
    # 同名异方在语料里通常合并为一条。限制重复倍数，避免单一方名主导。
    freq=np.sqrt(np.clip(hits,1,36))
    return rows,revised,x,y,quality*(~modern),certainty,freq


def log_effect(x,y,weight,prior,q):
    a=weight*np.where(prior>.18,prior,0.)
    b=weight*(prior<.18)
    if a.sum()<30 or b.sum()<30:
        return np.zeros((1,y.shape[1]),np.float32), np.zeros((len(q),y.shape[1]),np.float32)
    # 两区段内平均期望贡献的比值，控制小类波动。
    local=(a @ y)/a.sum()
    other=(b @ y)/b.sum()
    global_shift=np.log((local+.004)/(other+.004)).clip(-.95,.95)[None,:]
    def conditional(w,avg):
        counts=x.T @ w
        profile=((x*w[:,None]).T @ y+14*avg)/(counts[:,None]+14)
        return profile,counts
    left,n=conditional(a,local)
    right,m=conditional(b,other)
    raw=np.log((left+.006)/(right+.006)).clip(-1.15,1.15)
    confidence=(n>=3)*n/(n+20)*m/(m+25)
    adjustment=(q @ (confidence[:,None]*(raw-global_shift)))/q.sum(1,keepdims=True)
    return global_shift,adjustment


def estimates(data,train,query,q,base):
    rows,revised,x,y,quality,certainty,freq=data
    v0=source_weights(rows,train,query)
    v1=source_weights(revised,train,query)
    old=base+.75*contrast(x,y,quality,v0,q,base)
    expanded=base+.75*contrast(x,y,quality*certainty,v1,q,base)
    g,c=log_effect(x,y,quality*certainty,v1,q)
    h,_=log_effect(x,y,quality*certainty*freq,v1,q)
    return old,expanded,g,c,h


def corrected(parts,recipe):
    old,expanded,g,c,h=parts
    start=recipe['index']
    score=old+start*(expanded-old)
    exponent=recipe['global']*g+recipe['residual']*c+recipe['frequency']*(h-g)
    if not np.any(exponent):
        return score
    return normalize_scores(score*np.exp(exponent.clip(-1,1)))


def recipes():
    yield {'index':0.,'global':0.,'residual':0.,'frequency':0.}
    for i in [1.,0.]:
        for strength in [0.,.25,.5,.8]:
            for freq in ([0.,strength] if strength else [0.]):
                for residual in [0.,.3]:
                    if not (i or strength or residual):
                        continue
                    yield {'index':i,'global':strength,'residual':residual,'frequency':freq}
