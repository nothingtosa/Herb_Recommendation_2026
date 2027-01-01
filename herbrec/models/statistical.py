"""仅从训练记录学习症状、症状组合的药品统计；支持无 pickle 存取。"""
import json

import numpy as np


def symptom_matrix(features, user_ids, num_symptoms):
    matrix = np.zeros((len(user_ids), num_symptoms), dtype=np.float32)
    for row, uid in enumerate(user_ids):
        matrix[row, features[uid]] = 1
    return matrix


class StatisticalRecommender:
    def fit(self, features, labels, train_ids, num_symptoms, num_items, weighted=True):
        if not train_ids:
            raise ValueError('训练记录不能为空')
        x = symptom_matrix(features, train_ids, num_symptoms)
        y = np.zeros((len(train_ids), num_items), dtype=np.float32)
        for row, uid in enumerate(train_ids):
            weight = 2 / (5 + len(labels[uid])) if weighted else 1.0
            y[row, sorted(labels[uid])] = weight
        self.prior = y.mean(axis=0)
        self.symptom_counts = x.sum(axis=0)
        self.symptom_sums = x.T @ y
        groups = {}
        for row, uid in enumerate(train_ids):
            groups.setdefault(tuple(sorted(features[uid])), []).append(row)
        self.keys = list(groups)
        self.lookup = {key: i for i, key in enumerate(self.keys)}
        self.set_counts = np.array([len(rows) for rows in groups.values()], dtype=np.float32)
        self.set_sums = np.stack([y[rows].sum(axis=0) for rows in groups.values()])
        self.weighted = weighted
        return self

    def predict(self, features, user_ids, symptom_smoothing=1.0, exact_smoothing=5.0,
                use_exact=True):
        if symptom_smoothing <= 0 or exact_smoothing < 0:
            raise ValueError('症状平滑须大于0，组合平滑须非负')
        table = (self.symptom_sums + symptom_smoothing * self.prior) / (
            self.symptom_counts[:, None] + symptom_smoothing)
        x = symptom_matrix(features, user_ids, len(self.symptom_counts))
        scores = x @ table / x.sum(axis=1, keepdims=True)
        if use_exact:
            for row, uid in enumerate(user_ids):
                idx = self.lookup.get(tuple(sorted(features[uid])))
                if idx is not None:
                    scores[row] = (self.set_sums[idx] + exact_smoothing * scores[row]) / (
                        self.set_counts[idx] + exact_smoothing)
        return scores

    def save(self, path):
        np.savez_compressed(
            path, prior=self.prior, symptom_counts=self.symptom_counts,
            symptom_sums=self.symptom_sums, set_counts=self.set_counts,
            set_sums=self.set_sums, keys=np.array([json.dumps(k) for k in self.keys]),
            weighted=np.array(self.weighted),
        )

    @classmethod
    def load(cls, path):
        model = cls()
        with np.load(path, allow_pickle=False) as artifact:
            for name in ['prior', 'symptom_counts', 'symptom_sums', 'set_counts', 'set_sums']:
                setattr(model, name, artifact[name].copy())
            model.keys = [tuple(json.loads(k)) for k in artifact['keys'].tolist()]
            model.weighted = bool(artifact['weighted'].item())
        model.lookup = {key: i for i, key in enumerate(model.keys)}
        return model
