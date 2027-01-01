"""训练症状组合原型上的 IDF Jaccard / BGE 混合检索。"""
import json
import numpy as np
import torch
from herbrec.models.statistical import StatisticalRecommender, symptom_matrix


class PrescriptionRetriever:
    def fit(self, features, labels, ids, symptom_names, num_items):
        self.stat = StatisticalRecommender().fit(features, labels, ids, len(symptom_names), num_items, True)
        self.idf = (np.log((len(ids) + 1) / (self.stat.symptom_counts + 1)) + 1).astype(np.float32)
        self.names = np.asarray(symptom_names, dtype=np.float32)
        self.x = np.zeros((len(self.stat.keys), len(symptom_names)), np.float32)
        for row, key in enumerate(self.stat.keys):
            self.x[row, list(key)] = 1
        self.probabilities = self.stat.set_sums / self.stat.set_counts[:, None]
        return self

    def predict(self, features, ids, device='cpu', k=32, semantic_weight=.15):
        if k < 1 or not 0 <= semantic_weight <= 1:
            raise ValueError('检索参数非法')
        bank = torch.from_numpy(self.x).to(device)
        idf = torch.from_numpy(self.idf).to(device)
        names = torch.from_numpy(self.names).to(device)
        semantic = torch.nn.functional.normalize(bank @ names, dim=1)
        sizes = bank @ idf
        probabilities = torch.from_numpy(self.probabilities).to(device)
        support = torch.from_numpy(self.stat.set_counts).to(device)
        outputs, confidence = [], []
        with torch.inference_mode():
            for start in range(0, len(ids), 256):
                x = torch.from_numpy(symptom_matrix(features, ids[start:start+256], len(self.idf))).to(device)
                intersection = (x * idf) @ bank.T
                jaccard = intersection / (x @ idf[:, None] + sizes[None] - intersection).clamp_min(1e-8)
                cosine = (torch.nn.functional.normalize(x @ names, dim=1) @ semantic.T).clamp_min(0)
                similarity = (1-semantic_weight)*jaccard + semantic_weight*cosine
                # 稳定排序，支持相同症状组合对应的多个训练记录。
                neighbors = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :min(k, len(bank))]
                sim = similarity.gather(1, neighbors)
                weight = sim.pow(3) * support[neighbors].sqrt()
                scores = (probabilities[neighbors]*weight[:,:,None]).sum(1) / weight.sum(1,keepdim=True).clamp_min(1e-8)
                outputs.append(scores.cpu().numpy())
                confidence.append(sim[:,0].cpu().numpy())
        return np.concatenate(outputs), np.concatenate(confidence)

    def save(self, path):
        self.stat.save(path)
        with np.load(path, allow_pickle=False) as archive:
            values = {k: archive[k].copy() for k in archive.files}
        np.savez_compressed(path, **values, idf=self.idf, names=self.names, x=self.x)

    @classmethod
    def load(cls, path):
        result = cls()
        result.stat = StatisticalRecommender.load(path)
        with np.load(path, allow_pickle=False) as archive:
            result.idf, result.names, result.x = [archive[k].copy() for k in ['idf','names','x']]
        result.probabilities = result.stat.set_sums / result.stat.set_counts[:,None]
        return result
