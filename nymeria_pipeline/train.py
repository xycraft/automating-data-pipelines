from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd
import numpy as np

import spacy
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.cluster import AgglomerativeClustering

import umap
import matplotlib.pyplot as plt


def extract_verbs(nlp, text: str) -> list[str]:
    """Return verb lemmas from text (deduped but order-preserving)."""
    if not isinstance(text, str) or not text.strip():
        return []
    doc = nlp(text)
    verbs, seen = [], set()
    for tok in doc:
        if tok.pos_ == "VERB":
            v = tok.lemma_.lower()
            if v not in seen:
                seen.add(v)
                verbs.append(v)
    return verbs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/nymeria_narration_activity.parquet")
    ap.add_argument("--out", default="models")
    ap.add_argument("--n-clusters", type=int, default=8, help="Number of clusters for verb patterns")
    ap.add_argument("--topk-label", type=int, default=3, help="How many top verbs to use for cluster label")
    ap.add_argument("--umap-n-neighbors", type=int, default=15)
    ap.add_argument("--umap-min-dist", type=float, default=0.1)
    ap.add_argument("--umap-random-state", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.data)
    df = df[df["narration_text"].astype(str).str.len() > 0].copy()

    # Load spaCy model
    nlp = spacy.load("en_core_web_sm", disable=["ner"])

    # 1) Extract verb tokens
    df["verb_tokens"] = df["narration_text"].astype(str).apply(lambda t: extract_verbs(nlp, t))
    df["verb_str"] = df["verb_tokens"].apply(lambda vs: " ".join(vs))

    # Keep rows that have at least 1 verb
    df = df[df["verb_tokens"].apply(len) > 0].copy()
    if len(df) < 20:
        raise RuntimeError("Too few rows with verbs to cluster.")

    # 2) Vectorize verb signatures
    vec = CountVectorizer(token_pattern=r"(?u)\b\w+\b")
    X = vec.fit_transform(df["verb_str"])          # sparse
    X_dense = X.toarray().astype(np.float32)       # for clustering & umap (ok for small/medium)

    # 3) Cluster
    clusterer = AgglomerativeClustering(
        n_clusters=args.n_clusters,
        metric="cosine",
        linkage="average",
    )
    labels = clusterer.fit_predict(X_dense)
    df["cluster_id"] = labels

    # 4) Compute cluster labels (top verbs per cluster)
    inv_vocab = np.array(vec.get_feature_names_out())
    cluster_label_map: dict[int, str] = {}

    summaries = []
    for cid in sorted(df["cluster_id"].unique()):
        sub = df[df["cluster_id"] == cid]

        Xsub = vec.transform(sub["verb_str"])
        mean_counts = np.asarray(Xsub.mean(axis=0)).ravel()
        top_idx = mean_counts.argsort()[::-1]
        top_verbs = [inv_vocab[i] for i in top_idx if mean_counts[i] > 0][: args.topk_label]

        pretty = "+".join(top_verbs) if top_verbs else "misc"
        clabel = f"CID {int(cid)}: {pretty}"
        cluster_label_map[int(cid)] = clabel

        examples = sub["narration_text"].head(6).tolist()
        summaries.append({
            "cluster_id": int(cid),
            "cluster_label": clabel,
            "num_samples": int(len(sub)),
            "top_verbs": ",".join(top_verbs),
            "examples": " | ".join(examples),
        })

    df["cluster_label"] = df["cluster_id"].map(cluster_label_map)

    # 5) Save clustered results + summary
    df[[
        "sequence_id", "gaia_id", "start_time_sec", "end_time_sec",
        "narration_text", "verb_tokens", "verb_str", "cluster_id", "cluster_label"
    ]].to_parquet(out_dir / "clustered_by_verbs.parquet", index=False)

    summary_df = pd.DataFrame(summaries).sort_values("num_samples", ascending=False)
    summary_df.to_csv(out_dir / "verb_cluster_summary.csv", index=False)

    # 6) UMAP visualization on verb vectors
    reducer = umap.UMAP(
        n_neighbors=args.umap_n_neighbors,
        min_dist=args.umap_min_dist,
        n_components=2,
        metric="cosine",
        random_state=args.umap_random_state,
    )
    XY = reducer.fit_transform(X_dense)
    df["umap_x"] = XY[:, 0]
    df["umap_y"] = XY[:, 1]

    df[[
        "umap_x", "umap_y", "cluster_id", "cluster_label",
        "sequence_id", "gaia_id", "narration_text", "verb_str"
    ]].to_csv(out_dir / "verb_umap_points.csv", index=False)

    # 7) Plot + label clusters at centroids
    fig = plt.figure()
    ax = plt.gca()

    ax.scatter(df["umap_x"].values, df["umap_y"].values, s=6, alpha=0.6)

    # label clusters at centroid
    for cid, sub in df.groupby("cluster_id"):
        cx = sub["umap_x"].mean()
        cy = sub["umap_y"].mean()
        ax.text(cx, cy, cluster_label_map[int(cid)], fontsize=8)

    ax.set_title("Verb-based Activity Clusters (UMAP)")
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    fig.tight_layout()
    fig.savefig(out_dir / "verb_umap_clusters.png", dpi=200)

    print("Done.")
    print(df["cluster_id"].value_counts().sort_index())
    print("Wrote:", out_dir / "verb_umap_clusters.png")


if __name__ == "__main__":
    main()
