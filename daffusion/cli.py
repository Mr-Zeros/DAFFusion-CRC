import argparse
from pathlib import Path

import pandas as pd

from .data import FeatureStore, disjoint, records
from .engine import fit, infer, predict, restore
from .evaluation import ablations, compare, evaluate, link
from .model import MODALITIES


def store_options(parser):
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--pathology_dir", type=Path)
    parser.add_argument("--radiology_dir", type=Path)
    parser.add_argument("--report_dir", type=Path)


def compute_options(parser):
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch_size", type=int, default=1)


def ct_options(parser):
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--center", type=float, default=40.0)
    parser.add_argument("--width", type=float, default=400.0)


def parser():
    root = argparse.ArgumentParser(prog="daffusion")
    tasks = root.add_subparsers(dest="task", required=True)
    split = tasks.add_parser("split")
    split.add_argument("--internal", type=Path, required=True)
    split.add_argument("--val_size", type=int, required=True)
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--output", type=Path, required=True)

    train = tasks.add_parser("train")
    store_options(train)
    compute_options(train)
    train.add_argument("--train_csv", required=True, type=Path)
    train.add_argument("--val_csv", required=True, type=Path)
    train.add_argument("--val_root", type=Path)
    train.add_argument("--endpoint", choices=["os", "pfs"], required=True)
    train.add_argument("--output", "--results_dir", type=Path, required=True)
    train.add_argument("--modalities", nargs="+", choices=MODALITIES, default=MODALITIES)
    train.add_argument("--hidden_dim", type=int, default=256)
    train.add_argument("--dropout", type=float, default=0.25)
    train.add_argument("--lr", type=float, default=1e-4)
    train.add_argument("--epochs", type=int, default=50)
    train.add_argument("--grad_accum", type=int, default=32)
    train.add_argument("--patience", type=int, default=10)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--beta", type=float, default=0.2)
    bins = train.add_mutually_exclusive_group()
    bins.add_argument("--cuts", type=float, nargs=3)
    bins.add_argument("--pre_binned", action="store_true")

    for task in ("predict", "evaluate", "ablate", "explain"):
        cmd = tasks.add_parser(task)
        store_options(cmd)
        compute_options(cmd)
        cmd.add_argument("--checkpoint", type=Path, required=True)
        cmd.add_argument("--csv", type=Path, required=True)
        cmd.add_argument("--output", type=Path, required=True)
        if task == "predict":
            cmd.add_argument("--omit", nargs="+", choices=MODALITIES, default=[])
            cmd.add_argument("--attention", action="store_true")
        if task in ("evaluate", "ablate"):
            cmd.add_argument("--bootstrap", type=int, default=500)
            cmd.add_argument("--seed", type=int, default=42)
        if task == "evaluate":
            cmd.add_argument("--train_csv", required=True, type=Path)
            cmd.add_argument("--train_root", type=Path)
            cmd.add_argument("--covariates", nargs="+", default=[])
            cmd.add_argument("--threshold", type=float)
        if task == "explain":
            cmd.add_argument("--case_id", required=True)
            cmd.add_argument("--ct", type=Path)
            cmd.add_argument("--encoder", type=Path)
            cmd.add_argument("--tokens", type=Path)
            cmd.add_argument("--index", type=int)
            ct_options(cmd)

    bench = tasks.add_parser("compare")
    bench.add_argument("--csv", required=True, type=Path)
    bench.add_argument("--endpoint", choices=["os", "pfs"], required=True)
    bench.add_argument("--predictions", type=Path, nargs="+", required=True)
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--bootstrap", type=int, default=500)

    encoder = tasks.add_parser("extract")
    compute_options(encoder)
    ct_options(encoder)
    encoder.add_argument("--modality", choices=MODALITIES, required=True)
    encoder.add_argument("--case_id", required=True)
    encoder.add_argument("--encoder", required=True, type=Path)
    encoder.add_argument("--inputs", required=True, type=Path, nargs="+")
    encoder.add_argument("--root", required=True, type=Path)
    encoder.add_argument("--masks", nargs="+", type=Path)
    encoder.add_argument("--rad_id")
    encoder.add_argument("--tokens", action="store_true")

    plots = tasks.add_parser("plot")
    plots.add_argument("--predictions", type=Path, required=True)
    plots.add_argument("--km", type=Path)
    plots.add_argument("--output", type=Path, required=True)
    plots.add_argument("--complete", action="store_true")
    patches = tasks.add_parser("cluster")
    store_options(patches)
    patches.add_argument("--csv", type=Path, required=True)
    patches.add_argument("--output", type=Path, required=True)
    patches.add_argument("--per_case", type=int, default=200)
    patches.add_argument("--seed", type=int, default=42)
    report = tasks.add_parser("report")
    report.add_argument("--csv", type=Path, required=True)
    report.add_argument("--port", type=int, default=8000)
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    if args.task == "split":
        from sklearn.model_selection import train_test_split

        train, val = train_test_split(
            records(args.internal), test_size=args.val_size, random_state=args.seed
        )
        disjoint(train, val)
        args.output.mkdir(parents=True, exist_ok=True)
        train.to_csv(args.output / "train.csv", index=False)
        val.to_csv(args.output / "val.csv", index=False)
        return
    if args.task == "extract":
        from .features import extract

        if args.modality == "ct" and len(args.inputs) != 1:
            raise ValueError("CT series")
        if args.masks and len(args.inputs) != len(args.masks):
            raise ValueError("masks")
        extract(args)
        return
    if args.task == "compare":
        inputs = {p.stem: records(p) for p in args.predictions}
        if len(inputs) != len(args.predictions):
            raise ValueError("prediction names")
        scores = compare(records(args.csv), inputs, args.endpoint, args.bootstrap)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        scores.to_csv(args.output, index=False)
        return
    if args.task == "plot":
        from .plots import km_plot, modality_plots

        data = records(args.predictions)
        if args.complete:
            data = data[data[["has_wsi", "has_ct", "has_text"]].all(axis=1)]
        modality_plots(data, args.output)
        if args.km:
            km_plot(pd.read_csv(args.km), args.output)
        return
    if args.task == "report":
        from .report_view import serve

        serve(args.csv, args.port)
        return
    store = FeatureStore(
        args.pathology_dir or args.root / "pathology",
        args.radiology_dir or args.root / "radiology",
        args.report_dir or args.root / "reports",
    )
    if args.task == "train":
        fit(
            records(args.train_csv),
            records(args.val_csv),
            store,
            args.output,
            args.endpoint,
            device=args.device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            beta=args.beta,
            seed=args.seed,
            accumulate=args.grad_accum,
            patience=args.patience,
            include=args.modalities,
            cuts=args.cuts,
            pre_binned=args.pre_binned,
            hidden_dim=args.hidden_dim,
            dropout=args.dropout,
            val_store=FeatureStore.from_root(args.val_root) if args.val_root else store,
        )
        return
    table = records(args.csv)
    if args.task == "cluster":
        from .plots import plot_pathology

        plot_pathology(table, store, args.output, args.per_case, args.seed)
    elif args.task == "predict":
        predict(
            args.checkpoint,
            table,
            store,
            args.output,
            args.batch_size,
            args.device,
            args.omit,
            args.attention,
        )
    elif args.task == "explain":
        from .interpret import explain

        if args.ct and not args.encoder:
            raise ValueError("encoder")
        explain(args, table, store)
    else:
        model, config = restore(args.checkpoint, args.device)
        if args.task == "ablate":
            if set(config["include"]) != set(MODALITIES):
                raise ValueError("ablation modalities")
            ablations(
                model,
                table,
                store,
                config["endpoint"],
                args.output,
                args.batch_size,
                args.bootstrap,
                args.seed,
            )
        elif args.task == "evaluate":
            train = records(args.train_csv)
            disjoint(train, table)
            train_store = FeatureStore.from_root(args.train_root) if args.train_root else store
            inputs = []
            for frame, source in ((train, train_store), (table, store)):
                predictions = infer(model, frame, source, config["include"], args.batch_size)
                inputs.append(link(frame, predictions, config["endpoint"]))
            evaluate(*inputs, args.output, args.covariates, args.bootstrap, args.seed, args.threshold)
