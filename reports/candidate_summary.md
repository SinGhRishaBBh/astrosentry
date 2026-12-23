# AstroSentry Candidate Prioritisation Report

## Ranking Comparison: Composite vs Anomaly-Only
- **Candidates after Quality Gate**: 327
- **Composite Weights**: `{"w_a": 0.4, "w_u": 0.25, "w_n": 0.2, "w_q": 0.15}`
- **Spearman Rank Correlation vs Anomaly-Only**: 0.7964
- **Top-25 Overlap**: 14 / 25
- **Top-25 Mean Quality (Composite)**: 0.9311
- **Top-25 Mean Quality (Anomaly-Only)**: 0.9222

## Top 25 Prioritised Candidates
| Rank | Object ID | True Class | Pred Class | QC Tier | Composite S | Anomaly A | Uncertainty U | Novelty N | Quality Q | Anomaly-Only Rank |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | `ZTF21abmbzax` | CVs | CVs | Suitable | 0.8309 | 1.0000 | 0.3914 | 0.9157 | 0.9993 | 1 |
| 2 | `ZTF19acrlvma` | CVs | CVs | Suitable | 0.7763 | 0.9483 | 0.2619 | 0.9124 | 0.9936 | 2 |
| 3 | `ZTF18aabisry` | Variable Stars | Variable Stars | Limited | 0.7631 | 0.6730 | 0.6544 | 1.0000 | 0.8686 | 3 |
| 4 | `ZTF19aabjxpe` | CVs | CVs | Limited | 0.7027 | 0.5651 | 0.6026 | 0.9911 | 0.8519 | 5 |
| 5 | `ZTF19aaeozff` | CVs | CVs | Limited | 0.6855 | 0.5548 | 0.5674 | 0.9636 | 0.8600 | 6 |
| 6 | `ZTF18aaadlwz` | Variable Stars | Variable Stars | Suitable | 0.6401 | 0.4019 | 0.8350 | 0.6437 | 0.9456 | 16 |
| 7 | `ZTF26achjpbg` | Supernovae | Supernovae | Suitable | 0.5812 | 0.5731 | 0.2224 | 0.7315 | 1.0000 | 4 |
| 8 | `ZTF17aacvxlg` | Variable Stars | Variable Stars | Limited | 0.5758 | 0.3987 | 0.6455 | 0.6262 | 0.8645 | 17 |
| 9 | `ZTF18abtxsxz` | AGN | AGN | Suitable | 0.5755 | 0.2722 | 0.6173 | 0.8840 | 0.9034 | 49 |
| 10 | `ZTF17aacpkzy` | Variable Stars | Variable Stars | Suitable | 0.5626 | 0.2360 | 0.8075 | 0.5815 | 1.0000 | 77 |
| 11 | `ZTF17aacpkyo` | Variable Stars | Variable Stars | Suitable | 0.5610 | 0.3024 | 0.7316 | 0.5814 | 0.9391 | 41 |
| 12 | `ZTF19aawtgfv` | AGN | AGN | Suitable | 0.5432 | 0.4547 | 0.3803 | 0.5814 | 1.0000 | 8 |
| 13 | `ZTF18abtjgtu` | CVs | CVs | Suitable | 0.5365 | 0.4024 | 0.4750 | 0.5815 | 0.9366 | 15 |
| 14 | `ZTF18adbafew` | CVs | CVs | Limited | 0.5358 | 0.5226 | 0.2537 | 0.6823 | 0.8460 | 7 |
| 15 | `ZTF18abetjry` | CVs | CVs | Limited | 0.5352 | 0.4532 | 0.3421 | 0.6127 | 0.9724 | 9 |
| 16 | `ZTF26abyoulj` | Supernovae | Supernovae | Suitable | 0.5339 | 0.4118 | 0.4115 | 0.5815 | 1.0000 | 14 |
| 17 | `ZTF17aacpeac` | Variable Stars | Variable Stars | Limited | 0.5259 | 0.2973 | 0.7267 | 0.4863 | 0.8541 | 42 |
| 18 | `ZTF19abfpsuh` | AGN | AGN | Suitable | 0.5211 | 0.2351 | 0.7275 | 0.4760 | 1.0000 | 78 |
| 19 | `ZTF18adiuaxk` | Variable Stars | Variable Stars | Limited | 0.5176 | 0.3065 | 0.5958 | 0.5696 | 0.8805 | 39 |
| 20 | `ZTF20abmaoyx` | AGN | AGN | Suitable | 0.5166 | 0.2515 | 0.6166 | 0.5816 | 0.9704 | 60 |
| 21 | `ZTF17aaagwxo` | Variable Stars | Variable Stars | Suitable | 0.5155 | 0.4451 | 0.3300 | 0.5815 | 0.9247 | 11 |
| 22 | `ZTF17aaaitqr` | Variable Stars | Variable Stars | Limited | 0.5131 | 0.3123 | 0.5635 | 0.5815 | 0.8731 | 37 |
| 23 | `ZTF18adiquwb` | Variable Stars | Variable Stars | Limited | 0.5090 | 0.2067 | 0.8613 | 0.4071 | 0.8636 | 95 |
| 24 | `ZTF20abxptrp` | AGN | AGN | Suitable | 0.5030 | 0.3434 | 0.1275 | 0.9188 | 1.0000 | 30 |
| 25 | `ZTF22abaeves` | CVs | CVs | Limited | 0.5029 | 0.3054 | 0.5229 | 0.5525 | 0.9300 | 40 |
