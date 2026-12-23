"""Candidate ranking summary report generator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import load_yaml, resolve_path


def write_candidate_report(
    ranked_df: pd.DataFrame,
    comparison_stats: dict[str, Any],
    data_config_path: str | Path = "configs/data.yaml",
    exp_config_path: str | Path = "configs/experiment.yaml",
) -> Path:
    """Write a markdown summary of top ranked candidates and ranking comparison."""
    data_cfg = load_yaml(data_config_path)
    exp_cfg = load_yaml(exp_config_path)
    reports_dir = resolve_path(data_cfg.get("paths", {}).get("reports_dir", "reports"))
    reports_dir.mkdir(parents=True, exist_ok=True)
    top_n = int(exp_cfg.get("ranking", {}).get("top_candidates_report", 25))

    lines = [
        "# AstroSentry Candidate Prioritisation Report",
        "",
        "## Ranking Comparison: Composite vs Anomaly-Only",
        f"- **Candidates after Quality Gate**: {comparison_stats.get('n_candidates_after_gate', 0)}",
        f"- **Composite Weights**: `{json.dumps(comparison_stats.get('weights', {}))}`",
        f"- **Spearman Rank Correlation vs Anomaly-Only**: {comparison_stats.get('spearman_corr_vs_anomaly_only', 0.0):.4f}",
        f"- **Top-25 Overlap**: {comparison_stats.get('top_25_overlap_count', 0)} / 25",
        f"- **Top-25 Mean Quality (Composite)**: {comparison_stats.get('top_25_mean_quality_composite', 0.0):.4f}",
        f"- **Top-25 Mean Quality (Anomaly-Only)**: {comparison_stats.get('top_25_mean_quality_anomaly_only', 0.0):.4f}",
        "",
        f"## Top {min(top_n, len(ranked_df))} Prioritised Candidates",
        "| Rank | Object ID | True Class | Pred Class | QC Tier | Composite S | Anomaly A | Uncertainty U | Novelty N | Quality Q | Anomaly-Only Rank |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for _, row in ranked_df.head(top_n).iterrows():
        lines.append(
            f"| {int(row['rank_composite'])} | `{row['objectId']}` | {row.get('class', 'N/A')} | "
            f"{row.get('predicted_class', 'N/A')} | {row.get('quality_tier', 'N/A')} | "
            f"{row['composite_score']:.4f} | {row['anomaly_score']:.4f} | "
            f"{row['uncertainty_score']:.4f} | {row['novelty_score']:.4f} | "
            f"{row['quality_signal']:.4f} | {int(row['rank_anomaly_only'])} |"
        )

    out_path = reports_dir / "candidate_summary.md"
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
