from collections import Counter
from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def panels(size, n=1):
    fig = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(1, n)


def save(fig, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=180, bbox_inches="tight")
    fig.clear()


def modality_plots(data, output):
    output = Path(output)
    cols = ["a_wsi", "a_ct", "a_text"]
    names = ["Histology", "CT", "Text"]
    colors = ["steelblue", "lightcoral", "seagreen"]
    if "stage" in data:
        data = data.sort_values(["stage", "case_id"])
    x = data[cols].to_numpy(dtype=float)
    if (x < 0).any() or not np.allclose(x.sum(1), 1, atol=1e-5):
        raise ValueError("weights")
    fig, ax = panels((10, 3.2))
    positions = np.arange(len(x))
    for j in range(3):
        ax.bar(positions, x[:, j], bottom=x[:, :j].sum(1), width=1, label=names[j], color=colors[j])
    if "stage" in data:
        counts = data.stage.value_counts(sort=False)
        for end in counts.cumsum().iloc[:-1]:
            ax.axvline(end - 0.5, color="white", lw=1.5)
        ax.set_xticks(counts.cumsum() - (counts + 1) / 2, [f"Stage {s}" for s in counts.index])
    ax.set(ylim=(0, 1), xlim=(-0.5, len(x) - 0.5), ylabel="Attention")
    ax.legend(ncol=3, loc="lower right", bbox_to_anchor=(1, 1), frameon=False)
    save(fig, output / "modality_weights.png")
    fig, ax = panels((6, 5))
    vertices = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    for j in range(3):
        for f in np.linspace(0, 1, 6):
            v = vertices[j] * f + np.delete(vertices, j, axis=0) * (1 - f)
            ax.plot(*v.T, lw=0.7, color="gainsboro")
        ax.text(*(vertices[j] + [0, 0.035 if j == 2 else -0.04]), names[j], ha="center", va="center")
    coordinates = x @ vertices
    stages = data.stage.to_numpy() if "stage" in data else np.ones(len(data))
    for s in np.unique(stages):
        pts = coordinates[stages == s]
        ax.scatter(*pts.T, s=12, alpha=0.65, label=f"Stage {s}")
    if "stage" in data:
        ax.legend(frameon=False, loc="upper right")
    ax.set_aspect("equal")
    ax.set_axis_off()
    save(fig, output / "ternary.png")


def km_plot(km, output):
    for i, (cohort, group) in enumerate(km.groupby("cohort"), 1):
        fig, ax = panels((5.5, 4.1))
        for high, curve in group.groupby("high_risk"):
            color = "firebrick" if high else "steelblue"
            ax.step(
                curve.time, curve.survival, where="post", color=color, label="High" if high else "Low"
            )
            ax.fill_between(curve.time, curve.lower, curve.upper, step="post", alpha=0.15, color=color)
        ax.set(xlabel="Months", ylabel="Survival", ylim=(0, 1.02), title=str(cohort))
        ax.legend(frameon=False)
        save(fig, Path(output) / f"km_{i}.png")


def pathology_embedding(patches, seed=42):
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA
    from umap import UMAP

    if len(patches) < 32:
        raise ValueError("PCA sample size")
    pca = PCA(n_components=32, random_state=seed).fit_transform(patches)
    projection = UMAP(n_components=2, random_state=seed, n_jobs=1).fit_transform(pca)
    clusters = KMeans(n_clusters=3, n_init=20, random_state=seed).fit_predict(pca)
    return pd.DataFrame({"umap_1": projection[:, 0], "umap_2": projection[:, 1], "cluster": clusters})


def plot_pathology(records, store, output, per_case=200, seed=42):
    from .data import feature_tensor

    rng = np.random.default_rng(seed)
    rows, patches = [], []
    for row in records.to_dict("records"):
        if str(row.get("wsi_marker", "")) in {"0", "0.0"}:
            continue
        for path in store.paths("wsi", row):
            x = feature_tensor(path, 512).numpy()
            ix = rng.choice(len(x), size=min(len(x), per_case), replace=False)
            patches.append(x[ix])
            rows.extend((row["case_id"], int(i)) for i in ix)
    if not patches:
        raise ValueError("patches")
    embedding = pathology_embedding(np.concatenate(patches), seed)
    embedding[["case_id", "patch"]] = pd.DataFrame(rows)
    fig, ax = panels((6, 5))
    for cluster, group in embedding.groupby("cluster"):
        ax.scatter(group.umap_1, group.umap_2, s=5, alpha=0.7, label=str(cluster))
    ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
    ax.legend(frameon=False)
    save(fig, Path(output) / "patches.png")
    embedding.to_csv(Path(output) / "patches.csv", index=False)


def ct_plot(slice_image, cam, output):
    slice_image, cam = np.asarray(slice_image), np.asarray(cam)
    fig, axes = panels((9, 3), 3)
    for ax in axes:
        ax.set_axis_off()
    axes[0].imshow(slice_image, cmap="gray")
    axes[1].imshow(cam, cmap="inferno", vmin=0, vmax=1)
    axes[2].imshow(slice_image, cmap="gray")
    axes[2].imshow(cam, cmap="inferno", vmin=0, vmax=1, alpha=np.clip(cam, 0, 0.8))
    save(fig, output)


def token_scores(tokens, weights):
    if len(tokens) != len(weights):
        raise ValueError("paragraph count")
    rows = [
        (i, token, value * float(weights[i]))
        for i, block in enumerate(tokens)
        for token, value in block
    ]
    return pd.DataFrame(rows, columns=["paragraph", "token", "weight"])


def report_png(scores):
    from wordcloud import WordCloud

    frequencies = Counter()
    for token, weight in zip(scores.token, scores.weight):
        if weight > 0:
            frequencies[str(token)] += weight
    if not frequencies:
        raise ValueError("token weights")
    cloud = WordCloud(width=800, height=430, background_color="white", random_state=42)
    cloud.generate_from_frequencies(frequencies)
    fig, axes = panels((11, 3.4), 2)
    axes[0].imshow(cloud.to_array())
    axes[0].set_axis_off()
    axes[1].hist(scores.weight, bins="auto", log=True, color="steelblue")
    axes[1].set(xlabel="Token attention", ylabel="Count")
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=130)
    fig.clear()
    return buf.getvalue()
