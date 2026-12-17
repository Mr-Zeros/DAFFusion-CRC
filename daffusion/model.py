import torch
from torch import nn

MODALITIES = ("wsi", "ct", "text")


class AttentionPool(nn.Module):
    def __init__(self, in_dim, attention_dim):
        super().__init__()
        self.V = nn.Linear(in_dim, attention_dim, bias=False)
        self.w = nn.Linear(attention_dim, 1, bias=False)

    def forward(self, features, valid):
        if features.ndim != 3 or features.shape[:2] != valid.shape:
            raise ValueError("shape")
        if valid.dtype != torch.bool:
            raise TypeError("mask")
        features = features.masked_fill(~valid.unsqueeze(-1), 0)
        scores = self.w(torch.tanh(self.V(features))).squeeze(-1)
        masked = scores.masked_fill(~valid, -torch.inf)
        masked = masked.masked_fill(~valid.any(dim=1, keepdim=True), 0)
        weights = masked.softmax(dim=1).masked_fill(~valid, 0)
        pooled = torch.bmm(weights.unsqueeze(1), features).squeeze(1)
        return pooled, weights


class DAFFusion(nn.Module):
    def __init__(
        self,
        pathology_dim=512,
        radiology_dim=512,
        report_dim=1024,
        hidden_dim=256,
        n_intervals=4,
        dropout=0.25,
    ):
        super().__init__()
        dims = (pathology_dim, radiology_dim, report_dim)
        self.dims = dict(zip(MODALITIES, dims))
        self.instance_pool = nn.ModuleDict(
            {k: AttentionPool(d, hidden_dim) for k, d in self.dims.items()}
        )
        self.projection = nn.ModuleDict(
            {
                k: nn.Linear(d, hidden_dim, bias=False) if d != hidden_dim else nn.Identity()
                for k, d in self.dims.items()
            }
        )
        self.modality_pool = AttentionPool(hidden_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, n_intervals),
        )

    def forward(self, pathology=None, radiology=None, report=None, masks=None, available=None):
        inputs = dict(zip(MODALITIES, (pathology, radiology, report)))
        first = next((x for x in inputs.values() if x is not None), None)
        if first is None:
            raise ValueError("empty case")
        batch = first.size(0) if first.ndim == 3 else 1
        if available is None:
            available = torch.ones(batch, 3, dtype=torch.bool, device=first.device)
        else:
            available = (
                torch.as_tensor(available, device=first.device, dtype=torch.bool)
                .reshape(-1, 3)
                .expand(batch, 3)
            )
        vectors, present, attentions = [], [], {}
        for index, key in enumerate(MODALITIES):
            x = inputs[key]
            dim = self.dims[key]
            if x is None or (x.shape[-2:] == (1, 1) and dim != 1 and not torch.any(x)):
                x = first.new_zeros((batch, 0, dim))
            elif x.ndim == 2:
                x = x.unsqueeze(0)
            if x.ndim != 3 or x.shape[0] != batch or x.shape[-1] != dim:
                raise ValueError(key)
            if masks is not None and key in masks:
                valid = masks[key].to(device=x.device, dtype=torch.bool).reshape(batch, -1)
            else:
                valid = torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
            valid = valid & available[:, index, None]
            pooled, attentions[key] = self.instance_pool[key](x, valid)
            present.append(valid.any(dim=1))
            vectors.append(self.projection[key](pooled))
        mask = torch.stack(present, dim=1)
        if not mask.any(dim=1).all():
            raise ValueError("empty case")
        fused, weights = self.modality_pool(torch.stack(vectors, dim=1), mask)
        logits = self.head(fused)
        hazards = torch.sigmoid(logits)
        survival = torch.cumprod(1 - hazards, dim=1)
        return {
            "logits": logits,
            "hazards": hazards,
            "survival": survival,
            "risk": -survival.sum(dim=1),
            "fused_features": fused,
            "modality_weights": weights,
            "present": mask,
            "attention_pathology": attentions["wsi"],
            "attention_radiology": attentions["ct"],
            "attention_report": attentions["text"],
        }


DAFFUSION = DAFFusion
