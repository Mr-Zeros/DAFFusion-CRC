from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.exceptions import ConvergenceError
from lifelines.statistics import logrank_test

from .data import disjoint, endpoint_values
from .survival import bootstrap_cindex, dynamic_roc


def link(table, predictions, endpoint):
    if set(table.case_id) != set(predictions.case_id):
        raise ValueError("prediction identifiers")
    time, event = endpoint_values(table, endpoint)
    frame = table.assign(duration=time, event=event.astype(int)).merge(
        predictions, on="case_id", validate="one_to_one", how="left"
    )
    if "cohort" not in frame:
        frame["cohort"] = "all"
    if not np.isfinite(frame.risk).all():
        raise ValueError("risk")
    return frame


def survival_metrics(train, test, column="risk", repeats=500, seed=42):
    curves = []
    try:
        metrics = bootstrap_cindex(test.duration, test.event, test[column], repeats, seed)
    except ZeroDivisionError:
        metrics = {"c_index": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "n_bootstrap": 0}
    metrics.update(n=len(test), events=int(test.event.sum()))
    for year in range(1, 6):
        metrics[f"auc_{year}y"], curve = dynamic_roc(
            train.duration, train.event, test.duration, test.event, test[column], 12 * year
        )
        if curve is not None:
            fpr, tpr, thresholds = curve
            curves.append(pd.DataFrame({"year": year, "fpr": fpr, "tpr": tpr, "threshold": thresholds}))
    return metrics, curves


def km_curves(frame, group="high_risk"):
    rows = []
    groups = [sub for _, sub in frame.groupby(group, sort=True)]
    for subset in groups:
        km = KaplanMeierFitter().fit(subset.duration, subset.event)
        ci = km.confidence_interval_.to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    group: subset[group].iloc[0],
                    "time": km.timeline,
                    "survival": km.survival_function_.iloc[:, 0].to_numpy(),
                    "lower": ci[:, 0],
                    "upper": ci[:, 1],
                    "at_risk": km.event_table.at_risk.to_numpy(),
                    "censored": km.event_table.censored.to_numpy(),
                }
            )
        )
    p = np.nan
    if len(groups) == 2 and frame.event.any():
        a, b = groups
        p = logrank_test(
            a.duration, b.duration, event_observed_A=a.event, event_observed_B=b.event
        ).p_value
    return pd.concat(rows, ignore_index=True), p


def cox_table(frame, columns):
    rows = []
    columns = [k for k in columns if frame[k].nunique() > 1]
    models = [("univariate", [k]) for k in columns]
    if len(columns) > 1:
        models.append(("multivariate", columns))
    for name, keys in models:
        sample = frame[["duration", "event", *keys]].astype(float).dropna()
        if sample.event.sum() <= len(keys):
            continue
        try:
            model = CoxPHFitter().fit(sample, "duration", "event")
        except ConvergenceError:
            continue
        for k, values in model.summary.iterrows():
            rows.append(
                (
                    name,
                    k,
                    len(sample),
                    values["coef"],
                    values["exp(coef)"],
                    values["exp(coef) lower 95%"],
                    values["exp(coef) upper 95%"],
                    values["p"],
                )
            )
    return pd.DataFrame(rows, columns=["model", "variable", "n", "coef", "hr", "lower", "upper", "p"])


def treatment(frame):
    data = frame[frame["stage"] == 3].copy()
    data["chemotherapy"] = pd.to_numeric(data.chemotherapy.replace("", np.nan))
    data = data.dropna(subset=["chemotherapy"])
    if not data.chemotherapy.isin([0, 1]).all():
        raise ValueError("chemotherapy")
    if data.empty:
        return pd.DataFrame(), pd.DataFrame()
    data["interaction"] = data.high_risk * data.chemotherapy
    model = cox_table(data, ["high_risk", "chemotherapy", "interaction"])
    km = []
    for high, sample in data.groupby("high_risk"):
        curves, p = km_curves(sample, "chemotherapy")
        km.append(curves.assign(high_risk=high, logrank_p=p))
    return model, pd.concat(km, ignore_index=True)


def evaluate(train, test, output, covariates=(), repeats=500, seed=42, threshold=None):
    disjoint(train, test)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cutoff = train.risk.median() if threshold is None else float(threshold)
    test = test.assign(high_risk=(test.risk > cutoff).astype(int))
    columns = ["risk", *covariates]
    if covariates:
        predictors = [k for k in covariates if train[k].nunique() > 1]
        if predictors:
            base = CoxPHFitter().fit(
                train[["duration", "event", *predictors]].astype(float), "duration", "event"
            )
            test["cox_risk"] = base.predict_log_partial_hazard(test[predictors].astype(float))
            columns.append("cox_risk")
    rows, km, cox, roc = [], [], [], []
    for cohort, group in test.groupby("cohort", sort=False):
        curves, p = km_curves(group)
        km.append(curves.assign(cohort=cohort, logrank_p=p, threshold=cutoff))
        for k in columns:
            stats, results = survival_metrics(train, group, k, repeats, seed)
            roc.extend(r.assign(cohort=cohort, variable=k) for r in results)
            rows.append(dict(cohort=cohort, variable=k, **stats))
        if group.event.sum() >= 3:
            cox.append(cox_table(group, ["risk", *covariates]).assign(cohort=cohort))
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.concat(km, ignore_index=True).to_csv(output / "km.csv", index=False)
    if roc:
        pd.concat(roc, ignore_index=True).to_csv(output / "roc.csv", index=False)
    if cox:
        pd.concat(cox, ignore_index=True).to_csv(output / "cox.csv", index=False)
    if "stage" in test:
        complete = test[["has_wsi", "has_ct", "has_text"]].all(axis=1)
        for sample, name in ((test, "stage_weights"), (test[complete], "stage_weights_complete")):
            sample.groupby(["cohort", "stage"])[["a_wsi", "a_ct", "a_text"]].agg(
                ["mean", "std", "size"]
            ).to_csv(output / f"{name}.csv")
        test.groupby(["cohort", "stage", "high_risk", "event"]).size().rename("n").to_csv(
            output / "flows.csv"
        )
        if "chemotherapy" in test:
            interaction, curves = treatment(test)
            if not interaction.empty:
                interaction.to_csv(output / "interaction.csv", index=False)
            if not curves.empty:
                curves.to_csv(output / "treatment_km.csv", index=False)
    test.to_csv(output / "predictions.csv", index=False)
    return metrics


def ablations(model, table, store, endpoint, output, batch_size=1, repeats=500, seed=42):
    from .engine import infer
    from .model import MODALITIES

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    baseline = infer(model, table, store, batch_size=batch_size)
    full = link(table, baseline, endpoint)
    complete = full[["has_" + k for k in MODALITIES]].all(axis=1)
    if not complete.any():
        raise ValueError("complete cases")
    source = table.loc[table.case_id.isin(full.loc[complete, "case_id"])].reset_index(drop=True)
    rows, risks = [], []
    for i in range(1, 8):
        keep = tuple(k for j, k in enumerate(MODALITIES) if i & (1 << j))
        pred = infer(model, source, store, include=keep, batch_size=batch_size)
        sample = link(source, pred, endpoint)
        name = "+".join(keep)
        risks.append(pred.assign(modalities=name))
        sets = {"all": sample}
        if "stage" in sample:
            sets["I-II"] = sample[sample.stage.isin([1, 2])]
            sets["III-IV"] = sample[sample.stage.isin([3, 4])]
            for stage, subset in sample.groupby("stage"):
                sets[str(stage)] = subset
        for group, subset in sets.items():
            if not len(subset):
                continue
            try:
                stats = bootstrap_cindex(subset.duration, subset.event, subset.risk, repeats, seed)
            except ZeroDivisionError:
                stats = {"c_index": np.nan, "ci_lower": np.nan, "ci_upper": np.nan, "n_bootstrap": 0}
            rows.append(dict(group=group, modalities=name, n=len(subset), **stats))
    pd.concat(risks, ignore_index=True).to_csv(output / "ablation_predictions.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(output / "ablation.csv", index=False)
    incomplete = result[result.modalities != "+".join(MODALITIES)]
    summary = incomplete.groupby("group").c_index.agg(["count", "mean"])
    summary.to_csv(output / "robustness.csv")
    return result


def compare(table, predictions, endpoint, repeats=500, seed=42):
    rows = []
    for name, pred in predictions.items():
        sample = link(table, pred[["case_id", "risk"]], endpoint)
        for cohort, group in sample.groupby("cohort"):
            stats = bootstrap_cindex(group.duration, group.event, group.risk, repeats, seed)
            rows.append(dict(cohort=cohort, model=name, n=len(group), **stats))
    return pd.DataFrame(rows)
