"""无序症状集合注意力，以及仅用训练标签构建的药品共现GCN。"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def cooccurrence_graph(targets, min_support=5, top_k=16):
    """正PMI、支持度收缩、Top-K稀疏化；孤立节点只保留自环。"""
    if min_support < 1 or top_k < 1:
        raise ValueError('图支持度和邻居数须为正')
    y = torch.as_tensor(targets, dtype=torch.float32, device='cpu')
    if y.ndim != 2 or len(y) == 0 or not torch.all((y == 0) | (y == 1)):
        raise ValueError('图构建需要非空二元训练标签矩阵')
    counts = (y.T @ y).numpy()
    freq = np.diag(counts).copy()
    denominator = freq[:, None] * freq[None, :]
    ppmi = np.maximum(np.log(np.maximum(counts * len(y), 1) / np.maximum(denominator, 1)), 0)
    weights = ppmi * counts / (counts + 10)
    weights[counts < min_support] = 0
    np.fill_diagonal(weights, 0)
    indices = np.argsort(-weights, axis=1, kind='stable')[:, :min(top_k, len(freq))]
    sparse = np.zeros_like(weights)
    np.put_along_axis(sparse, indices, np.take_along_axis(weights, indices, axis=1), axis=1)
    sparse = np.maximum(sparse, sparse.T)
    degree = sparse.sum(axis=1, keepdims=True)
    adjacency = 0.5 * sparse / np.maximum(degree, 1e-12)
    adjacency += np.diag(np.where(degree[:, 0] > 0, 0.5, 1.0))
    return torch.from_numpy(adjacency.astype(np.float32))


class SetAttentionBlock(nn.Module):
    def __init__(self, dim=64, heads=4, dropout=0.15):
        super().__init__()
        if dim % heads:
            raise ValueError('注意力维度须能被head数整除')
        self.heads, self.dim = heads, dim
        self.qkv = nn.Linear(dim, dim * 3)
        self.projection = nn.Linear(dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(dim * 2, dim))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask):
        batch, length, _ = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.heads, self.dim // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        attention = (q @ k.transpose(-1, -2)) / math.sqrt(self.dim // self.heads)
        attention = attention.masked_fill(~mask[:, None, None, :], torch.finfo(x.dtype).min)
        values = self.dropout(attention.softmax(dim=-1)) @ v
        values = values.transpose(1, 2).reshape(batch, length, self.dim)
        x = self.norm1(x + self.dropout(self.projection(values)))
        x = self.norm2(x + self.dropout(self.ff(x)))
        return x * mask.unsqueeze(-1)


class SymptomSetEncoder(nn.Module):
    def __init__(self, symptom_names, dim=64, heads=4, layers=1, dropout=0.15):
        super().__init__()
        self.num_symptoms = len(symptom_names)
        self.register_buffer('names', F.pad(symptom_names, (0, 0, 1, 0)))
        self.register_buffer('seen', torch.ones(len(symptom_names) + 1, dtype=torch.bool))
        self.register_buffer('ids', torch.arange(1, len(symptom_names) + 1))
        self.embedding = nn.Embedding(len(symptom_names) + 1, dim, padding_idx=0)
        self.name_projection = nn.Linear(symptom_names.shape[1], dim)
        self.norm = nn.LayerNorm(dim)
        self.blocks = nn.ModuleList([SetAttentionBlock(dim, heads, dropout) for _ in range(layers)])
        self.pool = nn.Linear(dim, 1)

    def initialize_training(self, inputs):
        present = np.unique(inputs.detach().cpu().numpy())
        self.seen.zero_()
        self.seen[torch.as_tensor(present, device=self.seen.device)] = True
        self.seen[0] = False

    def forward(self, symptoms):
        mask = symptoms.ne(0)
        x = (self.embedding(symptoms) * self.seen[symptoms].unsqueeze(-1)
             + self.name_projection(self.names[symptoms]))
        x = self.norm(x) * mask.unsqueeze(-1)
        for block in self.blocks:
            x = block(x, mask)
        logits = self.pool(x).squeeze(-1).masked_fill(~mask, torch.finfo(x.dtype).min)
        weighted = (x * logits.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        count = mask.sum(dim=1, keepdim=True)
        mean = x.sum(dim=1) / count.clamp_min(1)
        pooled = torch.cat([mean, weighted, count.float().log1p()], dim=1)
        presence = (symptoms[:, :, None] == self.ids[None, None, :]).any(dim=1).float()
        direct = torch.cat([presence, count.float().log1p()], dim=1)
        return pooled, direct


class AdvancedRecommender(nn.Module):
    def __init__(self, config, symptom_names, herb_names):
        super().__init__()
        self.config = config
        self.attention = config['kind'] in ('attention', 'attention_graph')
        self.graph_enabled = config['kind'] in ('graph', 'attention_graph')
        dim, hidden, dropout = config.get('attention_dim', 64), config.get('hidden_dim', 256), config.get('dropout', .15)
        if self.attention:
            self.set_encoder = SymptomSetEncoder(symptom_names, dim, config.get('heads', 4),
                                                 config.get('attention_layers', 1), dropout)
            input_dim = dim * 2 + 1
            self.skip = nn.Linear(len(symptom_names) + 1, len(herb_names), bias=False)
        else:
            input_dim = len(symptom_names) + 1
        self.hidden = nn.Sequential(nn.Linear(input_dim, hidden), nn.ReLU(), nn.Dropout(dropout))
        self.output = nn.Linear(hidden, len(herb_names))
        if self.graph_enabled:
            graph_dim = config.get('graph_dim', 64)
            self.register_buffer('adjacency', torch.eye(len(herb_names)))
            self.register_buffer('herb_names', herb_names)
            self.herb_id = nn.Embedding(len(herb_names), graph_dim)
            self.herb_projection = nn.Linear(herb_names.shape[1], graph_dim)
            self.graph_update = nn.Linear(graph_dim, graph_dim)
            self.graph_norm = nn.LayerNorm(graph_dim)
            self.context_projection = nn.Linear(hidden, graph_dim)
            self.graph_scale = nn.Parameter(torch.tensor(.1))

    def initialize_training(self, inputs, targets):
        if self.attention:
            self.set_encoder.initialize_training(inputs)
        if self.graph_enabled:
            adjacency = cooccurrence_graph(targets.detach().cpu(),
                                            self.config.get('min_support', 5),
                                            self.config.get('top_k', 16))
            self.adjacency.copy_(adjacency.to(self.adjacency.device))

    def forward(self, inputs):
        if self.attention:
            pooled, direct = self.set_encoder(inputs)
            context = self.hidden(pooled)
            scores = self.output(context) + self.skip(direct)
        else:
            context = self.hidden(inputs)
            scores = self.output(context)
        if self.graph_enabled:
            h = self.herb_projection(self.herb_names) + self.herb_id.weight
            h = self.graph_norm(h + self.adjacency @ F.gelu(self.graph_update(h)))
            scores = scores + self.graph_scale * (self.context_projection(context) @ h.T) / math.sqrt(h.shape[1])
        return scores
