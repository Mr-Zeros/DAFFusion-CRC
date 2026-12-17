import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .model import MODALITIES
from .survival import intervals, outcomes


def identifier(value):
    value = str(value).strip()
    if not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9_.-]*", value):
        raise ValueError("identifier")
    return value


def records(path):
    table = pd.read_csv(path, dtype={"case_id": str, "rad_id": str}, keep_default_na=False)
    if table.empty or "case_id" not in table:
        raise ValueError("case_id")
    table["case_id"] = table["case_id"].map(identifier)
    if "stage" in table:
        values = table.stage.astype(str).str.strip().str.upper().str.removeprefix("STAGE ").str.strip()
        stages = values.replace({"I": "1", "II": "2", "III": "3", "IV": "4"})
        table["stage"] = pd.to_numeric(stages)
    if table.case_id.duplicated().any():
        raise ValueError("duplicate case_id")
    return table


def disjoint(*tables):
    seen = set()
    for t in tables:
        ids = set(t.case_id)
        if seen.intersection(ids) or len(ids) != len(t):
            raise ValueError("overlapping case_id")
        seen.update(ids)


def endpoint_values(table, endpoint):
    name = endpoint.lower()
    cols = {key.lower(): key for key in table.columns}
    for prefix in (name + "_", ""):
        for unit in ("months", "time", "survival_months"):
            k = prefix + unit
            if k not in cols:
                continue
            t = table[cols[k]]
            if prefix + "event" in cols:
                return outcomes(t, table[cols[prefix + "event"]])
            if prefix + "censorship" in cols:
                return outcomes(t, 1 - table[cols[prefix + "censorship"]].to_numpy(dtype=float))
    raise ValueError(name)


def feature_tensor(path, dim):
    path = Path(path)
    if path.suffix == ".npy":
        tensor = torch.from_numpy(np.load(path, allow_pickle=False))
    else:
        tensor = torch.load(path, map_location="cpu", weights_only=True)
    if not torch.is_tensor(tensor) or tensor.ndim == 0 or tensor.shape[-1] != dim:
        raise ValueError("dimension")
    tensor = tensor.reshape(-1, dim).float()
    if not tensor.numel() or not torch.isfinite(tensor).all():
        raise ValueError("feature values")
    return tensor


@dataclass(frozen=True)
class FeatureStore:
    pathology: Path
    radiology: Path
    reports: Path

    @classmethod
    def from_root(cls, root):
        return cls(*(Path(root) / part for part in ("pathology", "radiology", "reports")))

    def paths(self, key, row):
        case = identifier(row["case_id"])
        root = Path(getattr(self, {"wsi": "pathology", "ct": "radiology", "text": "reports"}[key]))
        if key == "ct":
            rad_id = str(row.get("rad_id", case)).strip()
            if not rad_id:
                return []
            case = identifier(rad_id)
        if key == "text":
            files = sorted((root / case).glob("report_*.pt"), key=lambda p: (len(p.stem), p.stem))
            if files:
                return files
        possible = [
            root / case / "features.npy",
            *(root / (case + ext) for ext in (".npy", ".pt", ".pth")),
        ]
        matches = [p for p in possible if p.is_file()]
        if len(matches) > 1:
            raise ValueError("ambiguous features")
        return matches

    def load(self, row, dims, include=MODALITIES):
        bag = {}
        for key, marker in zip(MODALITIES, ("wsi_marker", "rad_marker", "text_marker")):
            value = row.get(marker, "")
            flag = None if value == "" else float(value)
            if flag not in (None, 0, 1):
                raise ValueError(marker)
            paths = self.paths(key, row) if key in include and flag != 0 else []
            if flag == 1 and key in include and not paths:
                raise FileNotFoundError(key)
            bag[key] = (
                torch.cat([feature_tensor(p, dims[key]) for p in paths])
                if paths
                else torch.empty(0, dims[key])
            )
        if not any(x.numel() for x in bag.values()):
            raise ValueError("empty case")
        return bag


class Cases(Dataset):
    def __init__(self, table, store, dims, endpoint=None, cuts=None, include=MODALITIES):
        self.rows = table.to_dict("records")
        self.store, self.dims, self.include = store, dims, include
        self.labels = [None] * len(table)
        if endpoint is not None:
            t, e = endpoint_values(table, endpoint)
            if cuts is None:
                raw = np.asarray(table["disc_label"], dtype=float)
                if not np.isin(raw, np.arange(4)).all():
                    raise ValueError("disc_label")
                bins = raw.astype(int)
                completed = bins
            else:
                bins = intervals(t, cuts)
                completed = np.searchsorted(cuts, t, side="right")
            self.labels = list(zip(t, e, bins, completed))

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        row = self.rows[i]
        return row["case_id"], self.store.load(row, self.dims, self.include), self.labels[i]


def collate(items):
    ids, bags, labels = zip(*items)
    tensors, masks = [], {}
    for key in MODALITIES:
        values = [bag[key] for bag in bags]
        x = pad_sequence(values, batch_first=True)
        tensors.append(x)
        lengths = torch.tensor([v.size(0) for v in values])
        masks[key] = torch.arange(x.size(1))[None] < lengths[:, None]
    target = None
    if labels[0] is not None:
        time, event, bins, completed = zip(*labels)
        target = (
            torch.tensor(time, dtype=torch.float64),
            torch.tensor(np.array(event)),
            torch.tensor(bins),
            torch.tensor(completed),
        )
    return ids, tensors, masks, target
