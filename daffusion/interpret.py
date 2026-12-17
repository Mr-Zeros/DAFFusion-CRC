import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .data import identifier
from .engine import restore
from .features import ct_gradcam, ct_volume, load_medsam
from .plots import ct_plot, report_png, token_scores


def explain(args, table, store):
    model, config = restore(args.checkpoint, args.device)
    case = identifier(args.case_id)
    row = table.set_index("case_id", drop=False).loc[case].to_dict()
    bag = store.load(row, model.dims, config["include"])
    with torch.no_grad():
        result = model(*(bag[k].to(args.device) for k in ("wsi", "ct", "text")))
    output = Path(args.output) / case
    output.mkdir(parents=True, exist_ok=True)
    weights = result["modality_weights"][0].cpu().numpy()
    pd.DataFrame([weights], columns=["a_wsi", "a_ct", "a_text"]).to_csv(
        output / "weights.csv", index=False
    )
    for j, (k, key) in enumerate(
        zip(("wsi", "ct", "text"), ("attention_pathology", "attention_radiology", "attention_report"))
    ):
        attention = result[key][0].cpu().numpy()
        frame = pd.DataFrame(
            {
                "index": np.arange(len(attention)),
                "attention": attention,
                "joint_attention": attention * weights[j],
            }
        )
        if k == "wsi" and len(attention):
            coords = Path(store.pathology) / case / "coordinates.npy"
            if coords.is_file():
                frame[["slide", "x", "y", "size"]] = np.load(coords, allow_pickle=False)
        frame.to_csv(output / f"{k}.csv", index=False)
    if args.tokens:
        tokens = json.loads(Path(args.tokens).read_text(encoding="utf-8"))
        scores = token_scores(tokens, result["attention_report"][0].cpu())
        scores.to_csv(output / "tokens.csv", index=False)
        (output / "tokens.png").write_bytes(report_png(scores))
    if args.ct:
        slices = ct_volume(args.ct)
        encoder = load_medsam(args.encoder, args.device)
        index, cam = ct_gradcam(
            model,
            encoder,
            bag,
            slices,
            args.device,
            args.index,
            size=args.size,
            center=args.center,
            width=args.width,
        )
        ct_plot(slices[index], cam, output / f"gradcam_{index}.png")
