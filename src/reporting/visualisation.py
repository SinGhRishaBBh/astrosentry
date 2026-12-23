"""Light-curve sanity-check plotting with inverted magnitude y-axis."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import load_yaml, resolve_path


BAND_STYLES = {
    "g": {"color": "#2ca02c", "marker": "o", "label": "ZTF-g"},
    "r": {"color": "#d62728", "marker": "s", "label": "ZTF-r"},
}


def plot_lightcurve(
    obj_df: pd.DataFrame,
    object_id: str,
    out_path: Path,
    obj_class: str | None = None,
    quality_tier: str | None = None,
) -> Path:
    """Plot a single object's g and r light curve with error bars and inverted magnitude axis."""
    fig, ax = plt.subplots(figsize=(8, 4.5))

    valid = obj_df.dropna(subset=["mjd", "mag"]).copy()
    for band_name, style in BAND_STYLES.items():
        bdf = valid[valid["band"] == band_name].sort_values("mjd")
        if bdf.empty:
            continue
        yerr = bdf["magerr"] if "magerr" in bdf.columns else None
        ax.errorbar(
            bdf["mjd"],
            bdf["mag"],
            yerr=yerr,
            fmt=style["marker"],
            color=style["color"],
            ecolor=style["color"],
            elinewidth=1.0,
            capsize=2.5,
            markersize=5,
            alpha=0.85,
            label=f"{style['label']} (n={len(bdf)})",
        )

    # Astronomer convention: lower magnitude = brighter -> invert y-axis
    ax.invert_yaxis()
    ax.set_xlabel("MJD (days)")
    ax.set_ylabel("Magnitude (mag)")
    title_parts = [f"{object_id}"]
    if obj_class:
        title_parts.append(f"Class: {obj_class}")
    if quality_tier:
        title_parts.append(f"QC: {quality_tier}")
    ax.set_title(" | ".join(title_parts))
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def generate_sample_lightcurve_plots(
    cleaned_df: pd.DataFrame,
    quality_df: pd.DataFrame,
    n_samples: int = 12,
    config_path: str | Path = "configs/data.yaml",
) -> list[Path]:
    """Generate sanity-check light-curve plots for 10-15 diverse sample objects."""
    cfg = load_yaml(config_path)
    plots_dir = resolve_path(cfg.get("paths", {}).get("plots_dir", "reports/plots"))
    plots_dir.mkdir(parents=True, exist_ok=True)

    if cleaned_df.empty or quality_df.empty:
        return []

    # Sample across classes and quality tiers (preferring Suitable/Limited first)
    eligible = quality_df[quality_df["quality_tier"].isin(["Suitable", "Limited"])].copy()
    if len(eligible) < n_samples:
        eligible = quality_df.copy()

    selected_rows = []
    for _, grp in eligible.groupby("class", sort=True):
        selected_rows.append(grp.head(max(1, n_samples // max(1, eligible["class"].nunique()))))
    sampled = pd.concat(selected_rows, ignore_index=True).drop_duplicates(subset=["objectId"]).head(n_samples)

    saved_paths: list[Path] = []
    for _, row in sampled.iterrows():
        oid = str(row["objectId"])
        obj_df = cleaned_df[cleaned_df["objectId"].astype(str) == oid]
        if obj_df.empty:
            continue
        out_file = plots_dir / f"lc_{oid}.png"
        plot_lightcurve(
            obj_df=obj_df,
            object_id=oid,
            out_path=out_file,
            obj_class=row.get("class"),
            quality_tier=row.get("quality_tier"),
        )
        saved_paths.append(out_file)

    return saved_paths
