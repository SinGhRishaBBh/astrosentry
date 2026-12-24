"""AstroSentry Streamlit Dashboard (Part 1 Local Pilot)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# Ensure project root is importable when launched via `streamlit run src/dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import load_yaml, resolve_path


st.set_page_config(page_title="AstroSentry | ZTF Anomaly Prioritisation", layout="wide")


@st.cache_data
def load_dashboard_data() -> dict:
    data_cfg = load_yaml("configs/data.yaml")
    interim_dir = resolve_path(data_cfg["paths"]["interim_dir"])
    processed_dir = resolve_path(data_cfg["paths"]["processed_dir"])
    reports_dir = resolve_path(data_cfg["paths"]["reports_dir"])

    obs_path = interim_dir / "observations.parquet"
    qc_path = interim_dir / "quality_summary.parquet"
    feat_path = processed_dir / "features.parquet"
    ranked_path = processed_dir / "ranked_candidates.parquet"
    seq_scores_path = processed_dir / "sequence_scores.parquet"
    baseline_path = reports_dir / "baseline_results.json"
    seq_loco_path = reports_dir / "sequence_loco_results.json"
    robustness_path = reports_dir / "robustness_results.json"

    return {
        "observations": pd.read_parquet(obs_path) if obs_path.exists() else pd.DataFrame(),
        "quality": pd.read_parquet(qc_path) if qc_path.exists() else pd.DataFrame(),
        "features": pd.read_parquet(feat_path) if feat_path.exists() else pd.DataFrame(),
        "ranked": pd.read_parquet(ranked_path) if ranked_path.exists() else pd.DataFrame(),
        "sequence_scores": pd.read_parquet(seq_scores_path) if seq_scores_path.exists() else pd.DataFrame(),
        "baseline": json.loads(baseline_path.read_text(encoding="utf-8")) if baseline_path.exists() else {},
        "sequence_loco": json.loads(seq_loco_path.read_text(encoding="utf-8")) if seq_loco_path.exists() else {},
        "robustness": json.loads(robustness_path.read_text(encoding="utf-8")) if robustness_path.exists() else {},
        "plots_dir": resolve_path(data_cfg["paths"]["plots_dir"]),
    }


def plot_interactive_lightcurve(obj_df: pd.DataFrame, object_id: str) -> go.Figure:
    """Create an interactive Plotly light curve with inverted magnitude y-axis."""
    fig = go.Figure()
    band_colors = {"g": "#2ca02c", "r": "#d62728"}
    valid = obj_df.dropna(subset=["mjd", "mag"]).sort_values("mjd")

    for band, color in band_colors.items():
        bdf = valid[valid["band"] == band]
        if bdf.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=bdf["mjd"],
                y=bdf["mag"],
                error_y=dict(type="data", array=bdf["magerr"], visible=True),
                mode="markers",
                name=f"ZTF-{band} (n={len(bdf)})",
                marker=dict(color=color, size=8),
            )
        )

    fig.update_yaxes(autorange="reversed", title="Magnitude (mag)")
    fig.update_xaxes(title="MJD (days)")
    fig.update_layout(
        title=f"Light Curve: {object_id}",
        height=430,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def main() -> None:
    st.title("AstroSentry — ZTF Uncertainty-Aware Anomaly Prioritisation")
    data = load_dashboard_data()
    obs_df = data["observations"]
    qc_df = data["quality"]
    ranked_df = data["ranked"]
    seq_scores_df = data["sequence_scores"]
    baseline = data["baseline"]
    seq_loco = data["sequence_loco"]
    robustness = data["robustness"]
    plots_dir: Path = data["plots_dir"]

    if not ranked_df.empty and not seq_scores_df.empty:
        seq_agg = (
            seq_scores_df.groupby("objectId", as_index=False)[["ae_recon_error", "ae_emb_distance"]]
            .mean()
        )
        ranked_df = ranked_df.merge(seq_agg, on="objectId", how="left")

    if obs_df.empty or qc_df.empty:
        st.warning("Pilot data not found. Run the data acquisition and preprocessing pipeline first.")
        return

    view = st.sidebar.radio(
        "Navigation",
        [
            "Survey Overview",
            "Light-Curve Explorer",
            "Ranked Anomaly Table",
            "Candidate Detail",
            "Part 2: Sequence Model & Robustness",
        ],
    )

    if view == "Survey Overview":
        st.header("Survey Overview")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Objects", len(qc_df))
        c2.metric("Total Observations", len(obs_df))
        c3.metric("Eligible (Suitable/Limited)", int(qc_df["quality_tier"].isin(["Suitable", "Limited"]).sum()))
        c4.metric("Ranked Candidates", len(ranked_df))

        col_a, col_b = st.columns(2)
        with col_a:
            st.subheader("Class Distribution")
            st.bar_chart(qc_df["class"].value_counts())
        with col_b:
            st.subheader("Quality Tier Distribution")
            st.bar_chart(qc_df["quality_tier"].value_counts())

        if baseline:
            st.subheader("4-Fold Leave-One-Class-Out (LOCO) Baseline Results")
            folds = baseline.get("loco_folds", [])
            if folds:
                rows = []
                for f in folds:
                    rows.append({
                        "Held-Out Class": f["held_out_class"],
                        "Test Anomalies": f["n_test_anomalies"],
                        "IF AUROC": round(f["isolation_forest"]["auroc"], 4),
                        "IF AUPRC": round(f["isolation_forest"]["auprc"], 4),
                        "OCSVM AUROC": round(f["one_class_svm"]["auroc"], 4),
                        "OCSVM AUPRC": round(f["one_class_svm"]["auprc"], 4),
                        "RF Entropy AUROC": round(f["rf_entropy_ood"]["auroc"], 4),
                    })
                st.dataframe(pd.DataFrame(rows), use_container_width=True)

            sup = baseline.get("supervised_separability", {}).get("models", {})
            if sup:
                st.subheader("Supervised Feature Separability (Object-Split)")
                st.json(sup)

    elif view == "Light-Curve Explorer":
        st.header("Light-Curve Explorer")
        classes = ["All"] + sorted(qc_df["class"].dropna().unique().tolist())
        sel_cls = st.sidebar.selectbox("Filter by Class", classes)
        tiers = ["All", "Suitable", "Limited", "Insufficient", "Invalid"]
        sel_tier = st.sidebar.selectbox("Filter by Quality Tier", tiers)

        filt = qc_df.copy()
        if sel_cls != "All":
            filt = filt[filt["class"] == sel_cls]
        if sel_tier != "All":
            filt = filt[filt["quality_tier"] == sel_tier]

        if filt.empty:
            st.info("No objects match the selected filters.")
            return

        selected_id = st.selectbox("Select ZTF objectId", filt["objectId"].tolist())
        obj_qc = filt[filt["objectId"] == selected_id].iloc[0]
        st.write(
            f"**Class:** {obj_qc['class']} | **Fink Class:** {obj_qc.get('fink_class')} | "
            f"**Quality Tier:** {obj_qc['quality_tier']} (Score: {obj_qc['quality_score']:.3f}) | "
            f"**Baseline:** {obj_qc['baseline_days']:.1f} d"
        )
        obj_obs = obs_df[obs_df["objectId"] == selected_id]
        st.plotly_chart(plot_interactive_lightcurve(obj_obs, selected_id), use_container_width=True)

    elif view == "Ranked Anomaly Table":
        st.header("Ranked Anomaly Table")
        if ranked_df.empty:
            st.warning("Ranked candidates not generated yet.")
            return

        top_k = st.sidebar.slider("Show Top K Candidates", 10, min(200, len(ranked_df)), min(50, len(ranked_df)))
        display_cols = [
            "rank_composite",
            "rank_anomaly_only",
            "objectId",
            "class",
            "predicted_class",
            "quality_tier",
            "composite_score",
            "anomaly_score",
            "uncertainty_score",
            "novelty_score",
            "quality_signal",
            "ae_recon_error",
            "ae_emb_distance",
        ]
        avail_cols = [c for c in display_cols if c in ranked_df.columns]
        st.dataframe(ranked_df[avail_cols].head(top_k), use_container_width=True)

    elif view == "Candidate Detail":
        st.header("Candidate Detail")
        if ranked_df.empty:
            st.warning("Ranked candidates not generated yet.")
            return

        top_ids = ranked_df["objectId"].head(100).tolist()
        sel_id = st.selectbox("Select Ranked Candidate", top_ids)
        cand = ranked_df[ranked_df["objectId"] == sel_id].iloc[0]

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Composite Rank", int(cand["rank_composite"]))
        c2.metric("Composite Score S", f"{cand['composite_score']:.3f}")
        c3.metric("Anomaly A", f"{cand['anomaly_score']:.3f}")
        c4.metric("Uncertainty U", f"{cand['uncertainty_score']:.3f}")
        c5.metric("Novelty N", f"{cand['novelty_score']:.3f}")

        st.write(
            f"**True Class:** {cand.get('class')} | **Predicted Class:** {cand.get('predicted_class')} | "
            f"**Quality Tier:** {cand.get('quality_tier')} (Q={cand.get('quality_signal', 0):.3f}) | "
            f"**Anomaly-Only Rank:** #{int(cand['rank_anomaly_only'])}"
        )

        obj_obs = obs_df[obs_df["objectId"] == sel_id]
        st.plotly_chart(plot_interactive_lightcurve(obj_obs, sel_id), use_container_width=True)

        if pd.notna(cand.get("ae_recon_error")) or pd.notna(cand.get("ae_emb_distance")):
            s1, s2 = st.columns(2)
            s1.metric("GRU AE Recon Error (mean)", f"{cand.get('ae_recon_error', float('nan')):.4f}")
            s2.metric("GRU AE Emb Distance (mean)", f"{cand.get('ae_emb_distance', float('nan')):.4f}")

    elif view == "Part 2: Sequence Model & Robustness":
        st.header("Part 2: Sequence Model & Robustness")

        if not seq_loco and not robustness:
            st.info(
                "Part 2 Kaggle GPU results (`reports/sequence_loco_results.json` and "
                "`reports/robustness_results.json`) were not found."
            )
            return

        # Summary metric cards
        if robustness:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("IF Clean Mean AUROC", f"{robustness.get('clean', {}).get('mean_auroc', 0.0):.4f}")
            c2.metric("Drop r-band AUROC", f"{robustness.get('drop_r_band_features', {}).get('mean_auroc', 0.0):.4f}")
            c3.metric("20% Missing AUROC", f"{robustness.get('random_missing_20pct', {}).get('mean_auroc', 0.0):.4f}")
            c4.metric("0.2 SD Noise AUROC", f"{robustness.get('gaussian_noise_0.2sd', {}).get('mean_auroc', 0.0):.4f}")

        if seq_loco:
            st.subheader("4-Fold LOCO Comparison: Isolation Forest vs GRU Autoencoder")
            loco_rows = []
            clean_per_class = robustness.get("clean", {}).get("per_class", {}) if robustness else {}
            for cls_name, metrics in seq_loco.items():
                loco_rows.append({
                    "Held-Out Class": cls_name,
                    "Held-Out N": metrics.get("n_held_out"),
                    "IF Clean AUROC": round(clean_per_class[cls_name], 4) if cls_name in clean_per_class else None,
                    "GRU Recon AUROC": round(metrics.get("ae_recon_auroc", 0.0), 4),
                    "GRU EmbDist AUROC": round(metrics.get("ae_emb_dist_auroc", 0.0), 4),
                    "GRU Recon P@25": round(metrics.get("ae_recon_p25", 0.0), 4),
                    "GRU EmbDist P@25": round(metrics.get("ae_emb_dist_p25", 0.0), 4),
                })
            st.dataframe(pd.DataFrame(loco_rows), use_container_width=True)
        else:
            st.warning("`reports/sequence_loco_results.json` not found.")

        if robustness:
            st.subheader("Isolation Forest Robustness Under Synthetic Degradation")
            rob_rows = []
            for scenario, vals in robustness.items():
                per_cls = vals.get("per_class", {})
                rob_rows.append({
                    "Scenario": scenario,
                    "Mean AUROC": round(vals.get("mean_auroc", 0.0), 4),
                    **{k: round(v, 4) for k, v in per_cls.items()},
                })
            st.dataframe(pd.DataFrame(rob_rows), use_container_width=True)
        else:
            st.warning("`reports/robustness_results.json` not found.")

        st.subheader("Part 2 Diagnostic Plots")
        plot_files = [
            ("LOCO Model Comparison", plots_dir / "loco_model_comparison.png"),
            ("Robustness Degradation", plots_dir / "robustness_degradation.png"),
            ("GRU Autoencoder Score Distributions", plots_dir / "gru_ae_score_distributions.png"),
        ]
        for title, ppath in plot_files:
            if ppath.exists():
                st.markdown(f"**{title}**")
                st.image(str(ppath), use_container_width=True)
            else:
                st.info(f"Plot not found: `{ppath.name}`")

        if not seq_scores_df.empty:
            st.subheader("Sequence Scores Explorer (`sequence_scores.parquet`)")
            fold_opts = ["All"] + sorted(seq_scores_df["held_out_fold"].dropna().unique().tolist())
            sel_fold = st.selectbox("Filter by Held-Out Fold", fold_opts)
            view_df = seq_scores_df if sel_fold == "All" else seq_scores_df[seq_scores_df["held_out_fold"] == sel_fold]
            st.dataframe(view_df.head(100), use_container_width=True)


if __name__ == "__main__":
    main()
