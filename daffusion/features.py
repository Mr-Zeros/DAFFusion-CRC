import re
import unicodedata
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def batches(samples, size):
    if size < 1:
        raise ValueError("batch_size")
    itr = iter(samples)
    while True:
        batch = list(islice(itr, size))
        if not batch:
            break
        yield batch


def tiles(path, mask=None, patch_size=224, magnification=40, minimum=0.25):
    path = Path(path)
    roi = None
    if mask:
        with Image.open(mask) as im:
            roi = np.asarray(im.convert("L")) > 0
    if path.suffix.lower() in {".svs", ".ndpi", ".mrxs", ".scn", ".tif", ".tiff", ".bif"}:
        import openslide

        slide = openslide.OpenSlide(str(path))
        width, height = slide.dimensions
        objective = float(slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER, magnification))

        def read(x, y, size):
            return slide.read_region((x, y), 0, (size, size)).convert("RGB")
    else:
        slide = Image.open(path)
        width, height = slide.size
        objective = magnification

        def read(x, y, size):
            return slide.crop((x, y, x + size, y + size)).convert("RGB")

    try:
        size = round(patch_size * objective / magnification)
        if size < 1:
            raise ValueError("patch size")
        for y in range(0, height - size + 1, size):
            for x in range(0, width - size + 1, size):
                if roi is not None:
                    sy, sx = roi.shape[0] / height, roi.shape[1] / width
                    crop = roi[
                        int(y * sy) : int(np.ceil((y + size) * sy)),
                        int(x * sx) : int(np.ceil((x + size) * sx)),
                    ]
                    if crop.mean() < minimum:
                        continue
                image = read(x, y, size).resize((patch_size, patch_size), Image.Resampling.BILINEAR)
                hsv = np.asarray(image.convert("HSV"))
                tissue = (hsv[:, :, 1] > 16) & (hsv[:, :, 2] > 25)
                if tissue.mean() >= minimum:
                    yield (x, y, size), image
    finally:
        slide.close()


@torch.inference_mode()
def plip_features(slides, encoder, processor, device="cpu", masks=None, batch_size=32):
    encoder.eval().to(device)
    result, coords = [], []
    for j, path in enumerate(slides):
        patches = tiles(path, None if masks is None else masks[j])
        for batch in batches(patches, batch_size):
            locations, images = zip(*batch)
            pixels = processor(images=list(images), return_tensors="pt")["pixel_values"].to(device)
            vectors = encoder.get_image_features(pixel_values=pixels)
            if not torch.is_tensor(vectors):
                vectors = vectors.pooler_output
            if vectors.shape != (len(batch), 512):
                raise ValueError("PLIP")
            result.append(vectors.cpu())
            coords.extend((j, *p) for p in locations)
    if not result:
        raise ValueError("no tissue")
    return torch.cat(result), np.asarray(coords)


def ct_volume(path):
    path = Path(path)
    if path.suffix == ".npy":
        volume = np.load(path, allow_pickle=False)
    else:
        from pydicom import dcmread

        images = [
            dcmread(p)
            for p in path.iterdir()
            if p.is_file() and p.suffix.lower() in ("", ".dcm", ".dicom")
        ]
        if not images or len({str(x.SeriesInstanceUID) for x in images}) != 1:
            raise ValueError("CT series")
        if all(
            hasattr(x, "ImagePositionPatient") and hasattr(x, "ImageOrientationPatient") for x in images
        ):
            axis = np.asarray(images[0].ImageOrientationPatient, dtype=float).reshape(2, 3)
            normal = np.cross(*axis)
            images.sort(key=lambda x: float(np.dot(x.ImagePositionPatient, normal)))
        else:
            images.sort(key=lambda x: int(x.InstanceNumber))
        volume = np.stack(
            [
                x.pixel_array.astype("float32") * float(getattr(x, "RescaleSlope", 1))
                + float(getattr(x, "RescaleIntercept", 0))
                for x in images
            ]
        )
    if volume.ndim != 3 or not volume.size or not np.isfinite(volume).all():
        raise ValueError("CT volume")
    return torch.as_tensor(volume, dtype=torch.float32)


def ct_pixels(slices, size=1024, center=40.0, width=400.0):
    x = ((slices[:, None] - center) / width + 0.5).clamp(0, 1)
    x = F.interpolate(x, size=(size, size), mode="bilinear", align_corners=False)
    return x.repeat(1, 3, 1, 1)


def medsam_maps(encoder, pixels):
    output = encoder(pixels)
    return output.last_hidden_state if hasattr(output, "last_hidden_state") else output


def medsam_pool(maps):
    if maps.ndim == 2 and maps.size(1) == 512:
        return maps
    if maps.ndim != 4:
        raise ValueError("MedSAM dimensions")
    means = maps.mean(dim=(-1, -2))
    if means.size(1) == 512:
        return means
    if means.size(1) == 256:
        return torch.cat([means, maps.amax(dim=(-1, -2))], dim=1)
    raise ValueError("MedSAM channels")


@torch.inference_mode()
def ct_features(slices, encoder, device="cpu", batch_size=4, **window):
    encoder.eval().to(device)
    vectors = []
    for batch in slices.split(batch_size):
        pixels = ct_pixels(batch.to(device), **window)
        vectors.append(medsam_pool(medsam_maps(encoder, pixels)).cpu())
    return torch.cat(vectors)


def ct_gradcam(model, encoder, bag, slices, device="cpu", index=None, **window):
    model.eval().to(device)
    encoder.eval().to(device)
    features = {k: v.to(device) for k, v in bag.items()}
    if not len(slices) or len(features["ct"]) != len(slices):
        raise ValueError("slice count")
    with torch.no_grad():
        original = model(features["wsi"], features["ct"], features["text"])
        if index is None:
            index = int(original["attention_radiology"][0].argmax())
    pixels = ct_pixels(slices[index : index + 1].to(device), **window).requires_grad_(True)
    maps = medsam_maps(encoder, pixels)
    if maps.ndim != 4:
        raise ValueError("spatial activations")
    ct = features["ct"]
    embedding = medsam_pool(maps)
    if not torch.allclose(embedding, ct[index : index + 1], atol=1e-4, rtol=1e-3):
        raise ValueError("CT embedding mismatch")
    mixed = torch.cat((ct[:index], embedding, ct[index + 1 :]))
    score = model(features["wsi"], mixed, features["text"])["risk"].sum()
    gradient = torch.autograd.grad(score, maps)[0]
    cam = torch.relu((maps * gradient.mean(dim=(-1, -2), keepdim=True)).sum(dim=1, keepdim=True))
    cam = F.interpolate(cam, size=slices.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return index, (cam / cam.max().clamp_min(1e-12)).detach().cpu()


def paragraphs(text):
    text = unicodedata.normalize("NFKC", text)
    return [re.sub(r"\s+", " ", s.strip()) for s in text.splitlines() if s.strip()]


@torch.inference_mode()
def bert_features(text, encoder, tokenizer, device="cpu", batch_size=4, max_length=512):
    chunks = paragraphs(text)
    if not chunks:
        raise ValueError("empty report")
    encoder.eval().to(device)
    result, tokens = [], []
    for group in batches(chunks, batch_size):
        batch = tokenizer(
            group,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
            return_special_tokens_mask=True,
        )
        special = batch.pop("special_tokens_mask").bool()
        valid = batch.attention_mask.bool() & ~special
        output = encoder(**batch.to(device), output_attentions=True)
        vectors = output.last_hidden_state[:, 0, :]
        if vectors.size(1) != 1024:
            raise ValueError("medical BERT width")
        result.append(vectors.cpu())
        weights = output.attentions[-1].mean(dim=1)[:, 0].cpu()
        for i in range(len(group)):
            ix = valid[i]
            values = weights[i, ix]
            values = values / values.sum().clamp_min(1e-12)
            words = tokenizer.convert_ids_to_tokens(batch.input_ids[i].cpu()[ix].tolist())
            tokens.append(list(zip(words, values.tolist())))
    return torch.cat(result), tokens


def medsam_state(state):
    keys = {
        "patch_embed.proj.": "patch_embed.projection.",
        "blocks.": "layers.",
        ".norm1.": ".layer_norm1.",
        ".norm2.": ".layer_norm2.",
        "neck.0.": "neck.conv1.",
        "neck.1.": "neck.layer_norm1.",
        "neck.2.": "neck.conv2.",
        "neck.3.": "neck.layer_norm2.",
    }
    result = {}
    state = state.get("state_dict", state.get("model", state))
    for name, value in state.items():
        name = name.removeprefix("module.").removeprefix("image_encoder.")
        if not name.startswith(("pos_embed", "patch_embed.", "blocks.", "neck.")):
            continue
        for source, target in keys.items():
            name = name.replace(source, target)
        result["vision_encoder." + name] = value
    return result


def load_medsam(path, device="cpu"):
    path = Path(path)
    if path.suffix in {".jit", ".ts", ".torchscript"}:
        return torch.jit.load(str(path), map_location=device).eval()
    from transformers import SamVisionConfig, SamVisionModel

    if path.is_dir():
        encoder = SamVisionModel.from_pretrained(path, local_files_only=True, weights_only=True)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        with torch.device("meta"):
            encoder = SamVisionModel(SamVisionConfig())
        encoder.load_state_dict(medsam_state(state), strict=True, assign=True)
    return encoder.to(device).eval()


def extract(args):
    from .data import identifier

    case = identifier(args.case_id)
    root = Path(args.root)
    if args.modality == "wsi":
        from transformers import CLIPImageProcessor, CLIPModel

        model = CLIPModel.from_pretrained(args.encoder, local_files_only=True, weights_only=True)
        processor = CLIPImageProcessor.from_pretrained(args.encoder, local_files_only=True)
        result, positions = plip_features(
            args.inputs, model, processor, args.device, args.masks, args.batch_size
        )
        folder = root / "pathology" / case
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "features.npy", result.numpy())
        np.save(folder / "coordinates.npy", positions)
    elif args.modality == "ct":
        encoder = load_medsam(args.encoder, args.device)
        result = ct_features(
            ct_volume(args.inputs[0]),
            encoder,
            args.device,
            args.batch_size,
            center=args.center,
            width=args.width,
            size=args.size,
        )
        folder = root / "radiology"
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(result, folder / (identifier(args.rad_id or case) + ".pth"))
    else:
        import json

        from transformers import AutoModel, AutoTokenizer

        encoder = AutoModel.from_pretrained(
            args.encoder, attn_implementation="eager", local_files_only=True, weights_only=True
        )
        tokenizer = AutoTokenizer.from_pretrained(args.encoder, local_files_only=True)
        text = "\n".join(Path(p).read_text(encoding="utf-8") for p in args.inputs)
        result, tokens = bert_features(text, encoder, tokenizer, args.device, args.batch_size)
        folder = root / "reports"
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / (case + ".npy"), result.numpy())
        if args.tokens:
            (folder / (case + ".json")).write_text(json.dumps(tokens), encoding="utf-8")
