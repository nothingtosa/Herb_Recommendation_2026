"""按验证 F1@5 选择最佳轮次；无验证集时按已选轮数全量训练。"""
import json
import random

import numpy as np
import torch
from torch.nn import functional as F

from herbrec.evaluation.evaluation import record_f1
from herbrec.models.multilabel import build_model, predict_neural


def fit_neural(config, inputs, targets, train_rows, val_rows, symptom_names, herb_names,
               seed, batch_size, epochs, patience, output_dir, *, sample_weights=None):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if inputs.is_cuda:
        torch.cuda.manual_seed_all(seed)
    model = build_model(config, symptom_names, herb_names).to(inputs.device)
    train_index = torch.as_tensor(train_rows, device=inputs.device)
    train_y = targets[train_index]
    if hasattr(model, 'initialize_training'):
        model.initialize_training(inputs[train_index], train_y)
    row_weights = (2 / (5 + train_y.sum(dim=1)) if config.get('f1_weighted')
                   else torch.ones(len(train_rows), device=inputs.device))
    if sample_weights is not None:
        # 与 train_rows 的顺序一致，独立于按处方长度计算的 F1 权重。
        extra = torch.as_tensor(sample_weights, dtype=row_weights.dtype, device=inputs.device)
        if extra.shape != row_weights.shape or not torch.isfinite(extra).all() or (extra <= 0).any():
            raise ValueError('样本权重须与训练记录一一对应且为有限正数')
        row_weights = row_weights * extra
    row_weights = row_weights / row_weights.mean()
    if config['kind'] != 'dual_tower':
        prior = ((train_y * row_weights[:, None]).sum(dim=0) / row_weights.sum())
        with torch.no_grad():
            model.output.bias.copy_(torch.logit(prior.clamp(1e-4, 1 - 1e-4)))
    optimizer_type = torch.optim.Adam if config['kind'] == 'dual_tower' else torch.optim.AdamW
    optimizer = optimizer_type(model.parameters(), lr=config['lr'],
                               weight_decay=config.get('weight_decay', 0.0))
    rng = np.random.default_rng(seed)
    val_y = targets[torch.as_tensor(val_rows, device=inputs.device)].cpu().numpy() if val_rows else None
    best_value, best_epoch, best_state = -1.0, 0, None
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(train_rows))
        total = torch.zeros((), device=inputs.device)
        for start in range(0, len(order), batch_size):
            positions = torch.as_tensor(order[start:start + batch_size], device=inputs.device)
            rows = train_index[positions]
            logits = model(inputs[rows])
            loss = (F.binary_cross_entropy_with_logits(logits, train_y[positions],
                                                       reduction='none').mean(dim=1)
                    * row_weights[positions]).mean()
            if not torch.isfinite(loss):
                raise ValueError('训练损失含 NaN/Inf')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total += loss.detach() * len(positions)
        record = {'epoch': epoch, 'loss': total.item() / len(train_rows)}
        if val_rows:
            scores = predict_neural(model, inputs, val_rows, batch_size)
            value = float(record_f1(scores, val_y).mean())
            record['val_f1_at_5'] = value
        else:
            value = float(epoch)  # 全量训练严格使用预先选好的轮数。
        if value > best_value:
            best_value, best_epoch = value, epoch
            best_state = {key: tensor.detach().cpu().clone()
                          for key, tensor in model.state_dict().items()}
        history.append(record)
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(json.dumps({'model': config['name'], **record}), flush=True)
        if val_rows and epoch - best_epoch >= patience:
            break
    checkpoint = {'config': config, 'state_dict': best_state, 'best_epoch': best_epoch,
                  'val_f1_at_5': best_value if val_rows else None,
                  'seed': seed, 'torch_version': str(torch.__version__)}
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, output_dir / f"{config['name']}.pt")
    (output_dir / f"{config['name']}_history.json").write_text(
        json.dumps(history, indent=2), encoding='utf-8')
    print(json.dumps({'finished': config['name'], 'best_epoch': best_epoch,
                      'val_f1_at_5': checkpoint['val_f1_at_5']}), flush=True)
    return checkpoint
