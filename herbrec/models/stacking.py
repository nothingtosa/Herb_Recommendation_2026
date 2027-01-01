"""只用 OOF 特征训练记录级门控与候选药品重排序。"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from herbrec.evaluation.evaluation import normalize_scores, record_f1


def experts(scores):
    return np.stack([normalize_scores(s) for s in scores], axis=1)


def gate_features(expert, support, lengths, similarity):
    entropy = -(expert * np.log(np.maximum(expert,1e-12))).sum(2)
    sorted_scores = np.sort(expert,axis=2)
    gaps = sorted_scores[:,:,-1] - sorted_scores[:,:,-2]
    return np.concatenate([np.log1p(support)[:,None],np.log1p(lengths)[:,None],
                           similarity[:,None],entropy,gaps],axis=1).astype(np.float32)


class AdaptiveGate(nn.Module):
    def __init__(self, dim=9):
        super().__init__()
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))
        self.net=nn.Sequential(nn.Linear(dim,16),nn.Tanh(),nn.Linear(16,3))

    def forward(self, context, expert):
        weights=self.net((context-self.mean)/self.scale).softmax(1)
        return (weights[:,:,None]*expert).sum(1)


def rank_features(expert, context, base, k=50):
    candidates=np.argsort(-base,axis=1,kind='stable')[:,:min(k,base.shape[1])]
    values=np.take_along_axis(expert,candidates[:,None,:],axis=2).transpose(0,2,1)
    ranks=np.argsort(np.argsort(-expert,axis=2,kind='stable'),axis=2,kind='stable')
    ranked=np.take_along_axis(ranks,candidates[:,None,:],axis=2).transpose(0,2,1)/expert.shape[2]
    base_values=np.take_along_axis(base,candidates,axis=1)
    features=np.concatenate([np.log(np.maximum(values,1e-9)),ranked,
                              np.log(np.maximum(base_values[:,:,None],1e-9)),
                              np.broadcast_to(context[:,None,:3],(*candidates.shape,3))],axis=2)
    return candidates,features.astype(np.float32),np.log(np.maximum(base_values,1e-9))


class CandidateRanker(nn.Module):
    def __init__(self, num_items, dim=10):
        super().__init__()
        self.item=nn.Embedding(num_items,8)
        self.net=nn.Sequential(nn.Linear(dim+8,32),nn.ReLU(),nn.Linear(32,1))
        self.register_buffer('mean',torch.zeros(dim))
        self.register_buffer('scale',torch.ones(dim))

    def forward(self, features, candidates):
        x=(features-self.mean)/self.scale
        return self.net(torch.cat([x,self.item(candidates)],dim=-1)).squeeze(-1)


@torch.inference_mode()
def gate_predict(model, context, expert, device):
    model.eval()
    return np.concatenate([model(torch.from_numpy(context[i:i+256]).to(device),
                                  torch.from_numpy(expert[i:i+256]).to(device)).cpu().numpy()
                           for i in range(0,len(context),256)])


@torch.inference_mode()
def rank_predict(model, data, strength, num_items, device):
    candidates,features,base=data
    model.eval()
    result=np.full((len(features),num_items),-1e9,np.float32)
    for i in range(0,len(features),256):
        ids=torch.from_numpy(candidates[i:i+256]).to(device)
        correction=model(torch.from_numpy(features[i:i+256]).to(device),ids).cpu().numpy()
        np.put_along_axis(result[i:i+len(correction)],candidates[i:i+256],base[i:i+256]+strength*correction,axis=1)
    return result


def fit_gate(context, expert, targets, validation, device, seed, epochs=30):
    torch.manual_seed(seed)
    model=AdaptiveGate(context.shape[1]).to(device)
    x=torch.from_numpy(context).to(device); p=torch.from_numpy(expert).to(device)
    y=torch.from_numpy(targets).to(device)
    model.mean.copy_(x.mean(0)); model.scale.copy_(x.std(0,unbiased=False).clamp_min(.01))
    optimizer=torch.optim.Adam(model.parameters(),lr=.005)
    rng=np.random.default_rng(seed); history=[]; best=-1; state=None; best_epoch=epochs
    for epoch in range(1,epochs+1):
        model.train(); order=rng.permutation(len(x))
        for start in range(0,len(x),256):
            idx=torch.as_tensor(order[start:start+256],device=device)
            score=model(x[idx],p[idx]).clamp_min(1e-9)
            weighted=y[idx]*(2/(5+y[idx].sum(1,keepdim=True)))
            loss=-(weighted*score.log()).sum(1).mean()
            optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        value=float(record_f1(gate_predict(model,validation[0],validation[1],device),validation[2]).mean()) if validation else float(epoch)
        history.append({'epoch':epoch,'validation_f1_at5':value if validation else None})
        if value>best:
            best=value; best_epoch=epoch; state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    model.load_state_dict(state)
    return model,best_epoch,history


def fit_ranker(data, targets, validation, device, seed, epochs=12):
    torch.manual_seed(seed)
    candidates,features,base=data
    model=CandidateRanker(targets.shape[1],features.shape[2]).to(device)
    x=torch.from_numpy(features).to(device); ids=torch.from_numpy(candidates).to(device)
    truth=torch.from_numpy(np.take_along_axis(targets,candidates,axis=1)).to(device)
    weights=torch.from_numpy(2/(5+targets.sum(1))).to(device)
    model.mean.copy_(x.mean((0,1)));model.scale.copy_(x.std((0,1),unbiased=False).clamp_min(.01))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    rng=np.random.default_rng(seed); best=-1; state=None; selected={'epoch':epochs,'strength':1.0};history=[]
    for epoch in range(1,epochs+1):
        model.train();order=rng.permutation(len(x))
        for start in range(0,len(x),128):
            idx=torch.as_tensor(order[start:start+128],device=device)
            score=model(x[idx],ids[idx]); y=truth[idx]
            pair=y[:,:,None]*(1-y[:,None,:])
            pairloss=(F.softplus(-(score[:,:,None]-score[:,None,:]))*pair).sum((1,2))/pair.sum((1,2)).clamp_min(1)
            loss=((pairloss+F.binary_cross_entropy_with_logits(score,y,reduction='none').mean(1))*weights[idx]).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        for strength in ([0.,.25,.5,1.,2.] if validation else [1.]):
            value=float(record_f1(rank_predict(model,validation[0],strength,targets.shape[1],device),validation[1]).mean()) if validation else float(epoch)
            if value>best:
                best=value;selected={'epoch':epoch,'strength':strength};state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
        history.append({'epoch':epoch,'best_validation_f1_at5':best if validation else None})
    model.load_state_dict(state)
    return model,selected,history
