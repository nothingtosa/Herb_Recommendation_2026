"""multi-hot 症状直接映射到全部药品，不经过双塔低维内积。"""
import numpy as np
import torch
from torch import nn

from herbrec.models.model import HerbRecommender
from herbrec.models.statistical import symptom_matrix


def direct_features(features, user_ids, num_symptoms):
    x = symptom_matrix(features, user_ids, num_symptoms)
    # 保留症状数量；不使用标签或留出集统计拟合特征。
    return np.concatenate([x, np.log1p(x.sum(axis=1, keepdims=True))], axis=1)


class DirectMultilabel(nn.Module):
    def __init__(self, input_dim, num_items, hidden_dim=0, dropout=0.15):
        super().__init__()
        self.hidden = (nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(),
                                     nn.Dropout(dropout)) if hidden_dim else nn.Identity())
        self.output = nn.Linear(hidden_dim or input_dim, num_items)

    def forward(self, x):
        return self.output(self.hidden(x))


def build_model(config, symptom_names, herb_names):
    if config['kind'] in ('attention', 'graph', 'attention_graph'):
        from herbrec.models.advanced_models import AdvancedRecommender
        return AdvancedRecommender(config, symptom_names, herb_names)
    if config['kind'] == 'dual_tower':
        return HerbRecommender(symptom_names, herb_names, config.get('dim', 32))
    if config['kind'] not in ('linear', 'mlp'):
        raise ValueError(f"未知模型类型: {config['kind']}")
    return DirectMultilabel(len(symptom_names) + 1, len(herb_names),
                           config.get('hidden_dim', 0), config.get('dropout', 0.15))


@torch.inference_mode()
def predict_neural(model, inputs, rows, batch_size):
    model.eval()
    values = []
    for start in range(0, len(rows), batch_size):
        idx = torch.as_tensor(rows[start:start + batch_size], device=inputs.device)
        values.append(model(inputs[idx]).sigmoid().cpu().numpy())
    result = np.concatenate(values)
    if not np.isfinite(result).all():
        raise ValueError('预测含 NaN/Inf')
    return result
