"""Main CLI entrypoint to run the AstroSentry Part 1 pipeline."""

from __future__ import annotations

import argparse
import json

import pandas as pd

from src.config import load_yaml, resolve_path
from src.data.audit_fink import run_live_audit
from src.data.pilot_fetch import fetch_and_prepare_pilot
from src.evaluation.experiments import run_loco_experiments
from src.features.feature_pipeline import extract_features_table
from src.ranking.candidate_ranker import rank_candidates
from src.reporting.candidate_report import write_candidate_report
from src.reporting.visualisation import generate_sample_lightcurve_plots


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AstroSentry Part 1 Pipeline")
    parser.add_argument("--skip-audit", action="store_true", help="Skip live Fink API audit step")
    parser.add_argument("--skip-fetch", action="store_true", help="Reuse existing interim Parquet files")
    args = parser.parse_args()

    data_cfg = load_yaml("configs/data.yaml")
    interim_dir = resolve_path(data_cfg["paths"]["interim_dir"])
    obs_path = interim_dir / "observations.parquet"
    qc_path = interim_dir / "quality_summary.parquet"

    if not args.skip_audit:
        print("[1/5] Running live Fink API audit...")
        run_live_audit()

    if not args.skip_fetch or not obs_path.exists() or not qc_path.exists():
        print("[2/5] Fetching pilot dataset & running preprocessing/QC...")
        cleaned_df, quality_df = fetch_and_prepare_pilot()
    else:
        print("[2/5] Loading existing interim Parquet tables...")
        cleaned_df = pd.read_parquet(obs_path)
        quality_df = pd.read_parquet(qc_path)

    print("[3/5] Generating sanity-check light-curve plots & extracting features...")
    plots = generate_sample_lightcurve_plots(cleaned_df, quality_df, n_samples=12)
    print(f"      Saved {len(plots)} light-curve plots to reports/plots/")
    features_df = extract_features_table(cleaned_df, quality_df, save_output=True)
    print(f"      Extracted {features_df.shape[1]} columns for {len(features_df)} eligible objects.")

    print("[4/5] Running 4-fold LOCO & supervised baseline experiments...")
    baseline_results = run_loco_experiments(features_df, save_results=True)
    print("      Saved reports/baseline_results.json")

    print("[5/5] Running quality gate & composite candidate ranking...")
    ranked_df, comparison = rank_candidates(features_df, save_output=True)
    report_path = write_candidate_report(ranked_df, comparison)
    print(f"      Ranked {len(ranked_df)} candidates. Report: {report_path}")
    print(json.dumps(comparison, indent=2))
    print(json.dumps(baseline_results.get("supervised_separability", {}), indent=2))


if __name__ == "__main__":
    main()
