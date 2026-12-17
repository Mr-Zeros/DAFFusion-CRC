import numpy as np
import torch
from lifelines.utils import concordance_index
from sklearn.metrics import auc, roc_curve
from torch.nn import functional as F


def outcomes(time, event):
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=float)
    if time.ndim != 1 or time.shape != event.shape or not time.size:
        raise ValueError("outcome shape")
    if not np.isfinite(time).all() or (time < 0).any() or not np.isin(event, [0, 1]).all():
        raise ValueError("outcome")
    return time, event.astype(bool)


def fit_cuts(time, event, count=4):
    t, e = outcomes(time, event)
    if count < 2 or not e.any():
        raise ValueError("intervals")
    cuts = np.quantile(t[e], np.arange(1, count) / count)
    if np.any(np.diff(cuts) <= 0):
        raise ValueError("duplicate interval boundaries")
    return cuts


def intervals(time, cuts):
    cuts = np.asarray(cuts, dtype=float)
    if (
        cuts.ndim != 1
        or not cuts.size
        or not np.isfinite(cuts).all()
        or cuts[0] <= 0
        or (np.diff(cuts) <= 0).any()
    ):
        raise ValueError("boundaries")
    return np.searchsorted(cuts, np.asarray(time, dtype=float), side="left")


def discrete_nll(logits, bins, event, beta=0.2, completed=None):
    if not 0 <= beta < 1 or logits.ndim != 2:
        raise ValueError("loss")
    bins = torch.as_tensor(bins, device=logits.device).flatten()
    event = torch.as_tensor(event, device=logits.device).flatten()
    if bins.numel() != logits.size(0) or event.shape != bins.shape:
        raise ValueError("shape")
    if ((bins < 0) | (bins >= logits.size(1)) | (bins != bins.long())).any():
        raise ValueError("bin")
    if ((event != 0) & (event != 1)).any():
        raise ValueError("event")
    event = event.bool()
    bins = bins.long()
    if completed is None:
        completed = bins
    else:
        completed = torch.as_tensor(completed, device=logits.device).flatten()
        if completed.shape != bins.shape or ((completed < 0) | (completed > logits.size(1))).any():
            raise ValueError("completed")
    at_risk = (
        torch.arange(logits.size(1), device=logits.device)[None]
        < torch.where(event, bins, completed)[:, None]
    )
    loss = (F.softplus(logits) * at_risk).sum(1)
    loss = loss + event * F.softplus(-logits.gather(1, bins[:, None]).flatten())
    return (1 - beta) * loss.mean() + beta * (loss * event).mean()


def harrell(time, event, risk):
    t, e = outcomes(time, event)
    risk = np.asarray(risk, dtype=float)
    if risk.shape != t.shape or not np.isfinite(risk).all():
        raise ValueError("risk")
    return float(concordance_index(t, -risk, e))


def bootstrap_cindex(time, event, risk, repeats=500, seed=42):
    t, e = outcomes(time, event)
    r = np.asarray(risk)
    point = harrell(t, e, r)
    rng = np.random.default_rng(seed)
    estimates = []
    for _ in range(repeats):
        ix = rng.integers(0, len(t), size=len(t))
        try:
            estimates.append(harrell(t[ix], e[ix], r[ix]))
        except ZeroDivisionError:
            continue
    lo, hi = np.quantile(estimates, [0.025, 0.975]) if estimates else (np.nan, np.nan)
    return {"c_index": point, "ci_lower": lo, "ci_upper": hi, "n_bootstrap": len(estimates)}


def censoring_left(train_time, train_event, at):
    t, e = outcomes(train_time, train_event)
    times, ix, counts = np.unique(t, return_inverse=True, return_counts=True)
    censored = np.bincount(ix, weights=~e, minlength=len(times))
    remaining = np.cumsum(counts[::-1])[::-1] - (counts - censored)
    prob = np.divide(censored, remaining, out=np.zeros_like(censored), where=remaining > 0)
    g = np.r_[1.0, np.cumprod(1.0 - prob)]
    return g[np.searchsorted(times, at, side="left")]


def dynamic_roc(train_time, train_event, time, event, risk, horizon):
    t, e = outcomes(time, event)
    r = np.asarray(risk, dtype=float)
    if r.shape != t.shape or not np.isfinite(r).all():
        raise ValueError("risk")
    case = (t <= horizon) & e
    control = t > horizon
    if not case.any() or not control.any():
        return np.nan, None
    g = censoring_left(train_time, train_event, t[case])
    if (g <= 0).any() or horizon > np.max(train_time):
        return np.nan, None
    weights = np.ones(t.size)
    weights[case] = 1 / g
    include = case | control
    fpr, tpr, thresholds = roc_curve(case[include], r[include], sample_weight=weights[include])
    return float(auc(fpr, tpr)), (fpr, tpr, thresholds)


def dynamic_auc(train_time, train_event, time, event, risk, horizon):
    return dynamic_roc(train_time, train_event, time, event, risk, horizon)[0]
