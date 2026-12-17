import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from .data import Cases, collate, disjoint, endpoint_values
from .model import MODALITIES, DAFFusion
from .survival import discrete_nll, fit_cuts, harrell


def fix_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_loader(
    table, store, model, endpoint=None, cuts=None, batch_size=1, shuffle=False, include=MODALITIES
):
    dataset = Cases(table, store, model.dims, endpoint, cuts, include)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate)


def forward(model, inputs, masks, device):
    return model(*(x.to(device) for x in inputs), masks={key: m.to(device) for key, m in masks.items()})


def epoch(model, loader, device, beta, optimizer=None, accumulate=1):
    model.train(optimizer is not None)
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    times, events, risks = [], [], []
    total_loss, count = 0.0, 0
    with torch.set_grad_enabled(optimizer is not None):
        for step, (ids, tensors, masks, targets) in enumerate(loader, 1):
            time, event, bins, completed = targets
            result = forward(model, tensors, masks, device)
            loss = discrete_nll(result["logits"], bins, event, beta, completed)
            if not torch.isfinite(loss):
                raise FloatingPointError("loss")
            n = len(ids)
            total_loss += loss.item() * n
            if optimizer:
                (loss * n).backward()
                count += n
                if step % accumulate == 0 or step == len(loader):
                    for p in model.parameters():
                        if p.grad is not None:
                            p.grad.div_(count)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    count = 0
            times.extend(time.tolist())
            events.extend(event.tolist())
            risks.extend(result["risk"].detach().cpu().tolist())
    try:
        ci = harrell(times, events, risks)
    except ZeroDivisionError:
        ci = float("nan")
    return total_loss / len(times), ci


def fit(
    train,
    val,
    store,
    output,
    endpoint,
    device="cpu",
    epochs=50,
    batch_size=1,
    lr=1e-4,
    beta=0.2,
    seed=42,
    accumulate=32,
    patience=10,
    include=MODALITIES,
    cuts=None,
    pre_binned=False,
    val_store=None,
    **architecture,
):
    disjoint(train, val)
    if min(epochs, batch_size, accumulate, patience) < 1 or lr <= 0:
        raise ValueError("training parameters")
    fix_seed(seed)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    model = DAFFusion(**architecture).to(device)
    time, event = endpoint_values(train, endpoint)
    if not event.any():
        raise ValueError("no training events")
    if pre_binned and cuts is not None:
        raise ValueError("intervals")
    if cuts is None and not pre_binned:
        cuts = fit_cuts(time, event)
    if cuts is not None and len(cuts) != 3:
        raise ValueError("intervals")
    loaders = [
        make_loader(train, store, model, endpoint, cuts, batch_size, True, include),
        make_loader(val, val_store or store, model, endpoint, cuts, batch_size, False, include),
    ]
    params = {
        "architecture": architecture,
        "include": list(include),
        "endpoint": endpoint,
        "cuts": list(map(float, cuts)) if cuts is not None else None,
        "seed": seed,
        "beta": beta,
        "batch_size": batch_size,
        "lr": lr,
        "epochs": epochs,
        "accumulate": accumulate,
        "patience": patience,
    }
    (output / "config.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )
    history, best, best_epoch = [], -np.inf, 0
    for step in range(1, epochs + 1):
        train_loss, train_ci = epoch(model, loaders[0], device, beta, optimizer, accumulate)
        val_loss, val_ci = epoch(model, loaders[1], device, beta)
        score = val_ci if np.isfinite(val_ci) else -val_loss
        history.append((step, train_loss, train_ci, val_loss, val_ci, optimizer.param_groups[0]["lr"]))
        scheduler.step(score)
        if score > best:
            best, best_epoch = score, step
            torch.save(
                {"state": model.state_dict(), "params": params, "epoch": step}, output / "best.pt"
            )
        if step - best_epoch >= patience:
            break
    pd.DataFrame(history, columns=["epoch", "loss", "c_index", "val_loss", "val_c_index", "lr"]).to_csv(
        output / "history.csv", index=False
    )
    return output / "best.pt"


def restore(path, device="cpu"):
    state = torch.load(path, map_location=device, weights_only=True)
    config = state["params"]
    model = DAFFusion(**config["architecture"]).to(device)
    model.load_state_dict(state["state"])
    return model.eval(), config


@torch.no_grad()
def infer(model, table, store, include=MODALITIES, batch_size=1, attention_dir=None):
    device = next(model.parameters()).device
    model.eval()
    loader = make_loader(table, store, model, batch_size=batch_size, include=include)
    data = []
    if attention_dir is not None:
        Path(attention_dir).mkdir(parents=True, exist_ok=True)
    keys = ("attention_pathology", "attention_radiology", "attention_report")
    for ids, tensors, masks, _ in loader:
        result = forward(model, tensors, masks, device)
        for i, case in enumerate(ids):
            entry = {"case_id": case, "risk": result["risk"][i].item()}
            for j, name in enumerate(MODALITIES):
                entry["a_" + name] = result["modality_weights"][i, j].item()
                entry["has_" + name] = bool(result["present"][i, j])
            for attr in ("hazards", "survival"):
                for b, value in enumerate(result[attr][i].tolist(), 1):
                    entry[f"{attr}_{b}"] = value
            if attention_dir is not None:
                arrays = {
                    k: result[key][i].cpu()[masks[k][i]].numpy() for k, key in zip(MODALITIES, keys)
                }
                np.savez_compressed(Path(attention_dir) / (case + ".npz"), **arrays)
            data.append(entry)
    return pd.DataFrame(data)


def predict(checkpoint, table, store, output, batch_size=1, device="cpu", omit=(), attention=False):
    model, config = restore(checkpoint, device)
    include = [k for k in config["include"] if k not in omit]
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    pred = infer(
        model,
        table,
        store,
        include,
        batch_size,
        output.parent / (output.stem + "_attention") if attention else None,
    )
    pred.to_csv(output, index=False)
    return pred
