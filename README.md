# AstroSentry

Uncertainty-aware anomaly detection and candidate prioritisation for **Zwicky Transient Facility (ZTF)** time-domain light curves.

## Part 1 Summary (Local Pilot & Classical Baselines)

- **Live Fink REST API Audit & Pilot Dataset**:
  - Audited `/api/v1/schema`, `/api/v1/latests`, and `/api/v1/objects` (`https://api.ztf.fink-portal.org`) across 8 sample objects (5,448 observations, 172 fields) in [`reports/fink_audit.md`](reports/fink_audit.md).
  - Fetched a balanced pilot dataset of **527 objects** (**134,828 observations**) across **Supernovae**, **Variable Stars**, **AGN**, and **Cataclysmic Variables (CVs)**.
  - 4-tier quality control (`Suitable`: **145**, `Limited`: **182**, `Insufficient`: **186**, `Invalid`: **14**).
- **Feature Engineering**:
  - Extracted **40 numeric per-band (`g`, `r`) and cross-band features** (brightness/distribution, variability, Stetson indices, cadence/coverage, and quality score) across **327 eligible objects** (`Suitable` + `Limited`).
- **Supervised Separability** (strict `objectId`-stratified split: 261 train / 66 test):
  - **Random Forest**: Accuracy **0.8636**, Macro-F1 **0.8131**, Brier score **0.1828**
  - **XGBoost**: Accuracy **0.8939**, Macro-F1 **0.8451**, Brier score **0.1596**
- **4-Fold Leave-One-Class-Out (LOCO) Anomaly Detection AUROC** ([`reports/baseline_results.json`](reports/baseline_results.json)):
  - Held-out **Supernovae**: Isolation Forest **0.9718**, One-Class SVM **0.9497**, RF Entropy **0.8151**
  - Held-out **Variable Stars**: Isolation Forest **0.8241**, One-Class SVM **0.7277**, RF Entropy **0.7047**
  - Held-out **AGN**: Isolation Forest **0.7403**, One-Class SVM **0.7373**, RF Entropy **0.9079**
  - Held-out **CVs**: Isolation Forest **0.7363**, One-Class SVM **0.6760**, RF Entropy **0.9252**
- **Quality-Gated Composite Ranking** ([`reports/candidate_summary.md`](reports/candidate_summary.md)):
  - Composite score $S = 0.40A + 0.25U + 0.20N + 0.15Q$ (Anomaly, Uncertainty, Novelty, Quality) across 327 gated candidates.
  - Spearman rank correlation vs anomaly-only: **0.7964** (top-25 overlap: **14 / 25**; top-25 mean quality **0.9311** vs **0.9222** anomaly-only).
- **Tests**: `pytest -v` passes **5 / 5** unit tests covering schema mapping, no zero-imputation, `(objectId, mjd, fid)` deduplication, 4-tier quality control, zero `objectId` leakage across splits, and normalized entropy.

## Part 2 Results Summary (Kaggle GPU)

- **Dataset Scale-Up**:
  - Fetched **1,839 objects** (**385,773 observations**) → **1,069 eligible** objects after quality gating (`Variable Stars`: **534**, `AGN`: **272**, `Supernovae`: **221**, `CVs`: **42**).
- **4-Fold Leave-One-Class-Out (LOCO) AUROC Comparison** ([`reports/sequence_loco_results.json`](reports/sequence_loco_results.json)):
  - **AGN**: Isolation Forest **0.746** | GRU Recon **0.3582** | GRU EmbDist **0.5834** | P@25 (recon) **0.04**
  - **CVs**: Isolation Forest **0.702** | GRU Recon **0.8053** | GRU EmbDist **0.5982** | P@25 (recon) **0.52**
  - **Supernovae**: Isolation Forest **0.963** | GRU Recon **0.4399** | GRU EmbDist **0.1688** | P@25 (recon) **0.32**
  - **Variable Stars**: Isolation Forest **0.898** | GRU Recon **0.8218** | GRU EmbDist **0.7326** | P@25 (recon) **0.52**
- **Isolation Forest Robustness Under Synthetic Degradation** (Mean LOCO AUROC, [`reports/robustness_results.json`](reports/robustness_results.json)):
  - `clean`: **0.8272**
  - `drop_r_band_features`: **0.8264**
  - `random_missing_20pct`: **0.8060**
  - `gaussian_noise_0.2sd`: **0.8024**
- **Key Takeaway**: Sequence modeling and tabular features are genuinely complementary — the GRU autoencoder outperforms Isolation Forest on **CVs** by **+0.103 AUROC** (0.8053 vs. 0.702), while tabular Isolation Forest dominates **Supernovae** (0.963) and **AGN** (0.746).
- **Known Limitation & Next Improvement**: One-sided autoencoder reconstruction error exhibits score inversion on smoother or shorter-baseline classes (AGN, Supernovae); future work should evaluate two-sided deviation scoring or latent Mahalanobis distance.

## Project Structure

```text
configs/            # data.yaml, model.yaml, experiment.yaml
data/
  raw/              # (gitignored) raw Fink API JSON responses
  interim/          # (gitignored) cleaned Parquet & quality tables
  processed/        # (gitignored) features & ranked candidates Parquet
  metadata/         # provenance logs & dataset audit JSON
notebooks/          # exploration placeholders
reports/            # fink_audit.md, baseline_results.json, candidate_summary.md, plots/
src/
  config.py         # portable YAML & relative-path loader
  run_pipeline.py   # end-to-end CLI entrypoint
  data/             # fink_client.py, provenance.py, audit_fink.py, pilot_fetch.py
  preprocessing/    # validation.py, cleaning.py, quality_control.py, lightcurve_builder.py
  features/         # statistical_features.py, temporal_features.py, feature_pipeline.py
  models/           # classifier.py, isolation_forest.py, one_class_svm.py
  evaluation/       # data_splits.py, metrics.py, experiments.py
  ranking/          # uncertainty.py, quality_gate.py, candidate_ranker.py
  reporting/        # candidate_report.py, visualisation.py
  dashboard/        # app.py (Streamlit)
tests/              # test_pipeline.py (pytest)
```

## Quickstart (Windows / PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# 2. Run unit tests
.\.venv\Scripts\python.exe -m pytest -v

# 3. Run pipeline (using cached interim data, or omit flags to fetch live from Fink)
.\.venv\Scripts\python.exe -m src.run_pipeline --skip-audit --skip-fetch

# 4. Launch Streamlit dashboard
.\.venv\Scripts\streamlit.exe run src/dashboard/app.py
```

## Roadmap

- **Part 2 (Kaggle Scale-Up & Deep Sequence Models)**:
  - Scale dataset acquisition to full multi-thousand-object ZTF cohorts on Kaggle CPU.
  - Train GPU PyTorch sequence encoders / temporal autoencoders for learned light-curve representations and out-of-distribution scoring, benchmarked against Part 1 classical baselines under the same 4-fold LOCO protocol.
