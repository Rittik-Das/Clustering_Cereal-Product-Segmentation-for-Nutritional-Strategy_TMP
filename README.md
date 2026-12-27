# Cereal Product Segmentation for Nutritional Strategy

An end-to-end unsupervised machine learning project that segments **74 commercial breakfast cereals** across five nutritional attributes (`Calories`, `Protein (g)`, `Fat`, `Sugars`, and `Vitamins and Minerals`) using three complementary clustering paradigms: **K-Means (Partitional)**, **Hierarchical Agglomerative (Ward's linkage)**, and **DBSCAN (Density-Based)**.

---

## Project Overview

Food manufacturers and retailers increasingly compete on nutritional positioning rather than brand name alone. Because the raw dataset contains no pre-defined segment labels, this project establishes a reproducible, leakage-free workflow to:

- Audit data quality, anomalies, scale disparities, and multivariate nutritional geometry.
- Compare three clustering algorithms on the same standardized 5-dimensional nutritional space.
- Translate segments into original-unit nutritional profiles, manufacturer portfolios, and underserved market niches.
- Persist deployable `joblib` inference bundles for classifying new cereal formulations.

---

## Project Structure

Folders and files are listed in exact repository order (figure PNGs are summarized by count per directory):

```text
Clustering_Cereal-Product-Segmentation-for-Nutritional-Strategy_TMP/
├── data/
│   ├── processed/
│   │   ├── dbscan/
│   │   │   ├── cereal_cleaned.csv
│   │   │   ├── cereal_segmented.csv
│   │   │   └── cereal_standardized.csv
│   │   ├── hierarchical/
│   │   │   ├── cereal_cleaned.csv
│   │   │   ├── cereal_segmented.csv
│   │   │   └── cereal_standardized.csv
│   │   └── kmeans/
│   │       ├── cereal_cleaned.csv
│   │       ├── cereal_segmented.csv
│   │       └── cereal_standardized.csv
│   └── raw/
│       └── cereal.csv
├── models/
│   ├── dbscan/
│   │   └── dbscan_bundle.joblib
│   ├── hierarchical/
│   │   └── hierarchical_bundle.joblib
│   └── kmeans/
│       └── kmeans_pipeline.joblib
├── notebooks/
│   ├── 01_exploratory_data_analysis.ipynb
│   ├── 02a_kmeans_clustering.ipynb
│   ├── 02b_hierarchical_clustering.ipynb
│   └── 02c_dbscan_clustering.ipynb
├── references/
│   ├── problem_statement.md
│   └── project_workflow.png
├── reports/
│   ├── artifacts/
│   │   ├── dbscan/
│   │   │   ├── cluster_profiles_mean.csv
│   │   │   ├── cluster_profiles_median.csv
│   │   │   ├── dbscan_grid_metrics.csv
│   │   │   └── dbscan_metrics.json
│   │   ├── hierarchical/
│   │   │   ├── cluster_profiles_mean.csv
│   │   │   ├── cluster_profiles_median.csv
│   │   │   ├── hierarchical_grid_metrics.csv
│   │   │   ├── hierarchical_metrics.json
│   │   │   └── linkage_cophenetic.csv
│   │   └── kmeans/
│   │       ├── cluster_profiles_mean.csv
│   │       ├── cluster_profiles_median.csv
│   │       ├── kmeans_k_scan_metrics.csv
│   │       └── kmeans_metrics.json
│   └── figures/
│       ├── eda/                        (10 PNG visualizations)
│       └── modeling/
│           ├── dbscan/                 (4 PNG visualizations)
│           ├── hierarchical/           (4 PNG visualizations)
│           └── kmeans/                 (4 PNG visualizations)
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Environment Setup & Execution

### Local Setup

```bash
# Create the virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

# Install project dependencies
pip install -r requirements.txt
```

> **Windows Path-Length Tip:** If `pip` fails while installing `jupyter`/`jedi` due to the 260-character path limit, enable Windows Long Paths once in an Administrator PowerShell (`New-ItemProperty -Path "HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem" -Name "LongPathsEnabled" -Value 1 -PropertyType DWORD -Force`) and restart.

### Notebook Execution Order

1. `notebooks/01_exploratory_data_analysis.ipynb` — Data quality audit, univariate/bivariate EDA, correlations, VIF, and exploratory PCA.
2. `notebooks/02a_kmeans_clustering.ipynb` — K-Means scan (`k ∈ [2, 10]`), stability checks, profiling, and `joblib` pipeline export.
3. `notebooks/02b_hierarchical_clustering.ipynb` — Linkage comparison, Ward dendrogram, profiling, and nearest-centroid bundle export.
4. `notebooks/02c_dbscan_clustering.ipynb` — Sorted *k*-distance graph, `(ε, min_samples)` grid search, noise audit, and core-point radius bundle export.

All notebooks resolve paths dynamically from the project root (`pathlib.Path`), so they run identically from either the repository root or inside `notebooks/`.

> **Windows Environment Note:** If local Windows Application Control blocks compiled `scikit-learn` DLLs (e.g., `_dbscan_inner` / `_vector_sentinel`), execute notebooks `02a`–`02c` on **Google Colab**, zip `data/processed`, `models`, `reports/artifacts`, and `reports/figures/modeling`, and extract them back into the project root.

---

## Feature Engineering

All three modeling notebooks share the same preprocessing sequence derived from Notebook 01:

- **Schema Separation:** Metadata (`Cereal Name`, `Manufacturer`) is excluded from distance calculations and retained strictly for post-clustering profiling.
- **Sentinel Remediation:** The single physically impossible negative value (`Quaker_Oatmeal`, `Sugars = -1`) is converted to `NaN` and imputed via `SimpleImputer(strategy="median")` inside a single reproducible `Pipeline`.
- **Standardization:** `StandardScaler` (`μ = 0, σ = 1`) corrects severe raw scale disparity where `Vitamins and Minerals` (58.91%) and `Calories` (38.59%) drive **97.50%** of unscaled variance, while `Protein (g)` (0.13%) and `Fat` (0.11%) contribute less than 0.25%.
- **Full Feature Retention:** All 5 nutritional features are retained because multicollinearity is low (`VIF` ranges from `1.14` to `1.84`). Genuine niche extremes (`0%` / `100%` DV fortification, `5 g` fat, `6 g` protein, `50 kcal`) are preserved without clipping.
- **Full-Dimensional Modeling:** Clustering runs on the full **5D standardized space** rather than 2D PCA (`PC1 + PC2` capture only `63.2%` of variance, whereas `PC3` carries `20.3%` — primarily the fortification axis).

<!--
Pipeline reproducibility & validation notes:
- All preprocessing steps (median imputation for the Sugars = -1 sentinel and Z-score scaling)
  are encapsulated inside scikit-learn Pipelines before fitting and persisted with joblib.
- Fixed RANDOM_STATE = 42 governs K-Means initializations, bootstrap ARI subsampling, and PCA projections.
- Project architecture and pipeline maintained by Rittik Das.
- Raw data (data/raw/cereal.csv) and reference materials are treated as immutable read-only inputs.
- Repository paths are resolved dynamically relative to the project root to avoid leaking machine-specific paths.
-->

---

## Summary of Results

| Algorithm | Selected Config | Silhouette | Calinski-Harabasz | Davies-Bouldin | Additional Metric | Cluster Sizes |
|---|---|---:|---:|---:|---|---|
| **K-Means** (`02a`) | `k = 6`, `k-means++` | **`0.342`** *(full)* | **`31.91`** | **`0.965`** | WCSS `110.57`, Bootstrap ARI **`0.947`**, Imputation ARI **`1.000`** | `22, 22, 8, 6, 4, 12` |
| **Hierarchical** (`02b`) | `ward`, `k = 8` | `0.313` | `25.11` | `0.975` | Cophenetic `r = 0.545` | `5, 25, 6, 10, 16, 6, 3, 3` |
| **DBSCAN** (`02c`) | `eps = 1.25`, `min_samples = 3` | **`0.449`** *(non-noise)* | — | — | `2` clusters, `12` noise points (`16.2%`) | `58, 4` (`-1`: `12`) |

### Best-Performing Segment Overview (K-Means, `k = 6`)

- **Cluster 0 (`n = 22`, 29.7%) — High-Sugar Mainstream:** 111.8 kcal, 1.7 g protein, 11.8 g sugar, 25% DV.
- **Cluster 1 (`n = 22`, 29.7%) — Light / Low-Sugar Everyday:** 100.0 kcal, 2.4 g protein, 0.3 g fat, 3.4 g sugar, 21.6% DV.
- **Cluster 2 (`n = 8`, 10.8%) — High-Protein Balanced:** 95.0 kcal, 4.6 g protein, 1.3 g fat, 4.5 g sugar.
- **Cluster 3 (`n = 6`, 8.1%) — 100% DV Fortified:** 116.7 kcal, 2.7 g protein, 6.3 g sugar, 100% DV.
- **Cluster 4 (`n = 4`, 5.4%) — Ultra-Light / Puffed & Extra-Fiber:** 57.5 kcal, 0.0 g fat, 0.0 g sugar, 6.3% DV.
- **Cluster 5 (`n = 12`, 16.2%) — Calorie- & Fat-Dense Granola/Nut:** 121.7 kcal, 2.5 g fat, 8.3 g sugar, 22.9% DV.

---

## Key Insights & Interpretation

- **K-Means (`k = 6`)** delivers the most balanced, actionable segmentation for portfolio planning, combining the highest full-dataset Silhouette (`0.342`), best Calinski-Harabasz (`31.91`), lowest Davies-Bouldin (`0.965`), high bootstrap stability (`ARI = 0.947`), and complete insensitivity to `Quaker_Oatmeal`'s imputation (`ARI = 1.000`).
- **Hierarchical Agglomerative (`ward`, `k = 8`)** excels at exposing nested structure — isolating *100% DV Fortified* (`n = 6`), *0% DV Zero-Sugar* (`n = 6`), *High-Protein Niche* (`n = 3`, 5.7 g protein), and *Low-Calorie Bran* (`n = 3`, 63.3 kcal).
- **DBSCAN (`eps = 1.25`, `min_samples = 3`)** groups dense mainstream products (`n = 58`) separately from the *100% DV Low-Sugar* core (`n = 4`) while flagging **12 atypical cereals (16.2%)** as noise (`-1`).
- **Market Whitespace:** Across all 74 products, only 3 cereals (`Cheerios`, `Special_K`, `Quaker_Oatmeal`) combine `Protein ≥ 5 g` with `Sugars ≤ 3 g`, and **none** of them offer `100% DV` fortification — highlighting a clear product-innovation opportunity.

---

## Saved Artifacts & Visualizations

- **EDA Figures (`reports/figures/eda/`):** 10 PNG charts covering data quality, univariate distributions, outliers/scale disparity, manufacturer portfolios, bivariate trade-offs, correlation/VIF, multivariate profiles/distances, and exploratory PCA.
- **Modeling Figures (`reports/figures/modeling/`):** 4 PNG charts per algorithm (12 total) covering parameter tuning diagnostics, dendrogram / *k*-distance / Silhouette profiles, dual PCA projections (`PC1 vs. PC2` & `PC1 vs. PC3`), and profile/manufacturer heatmaps.
- **Processed Datasets (`data/processed/<algo>/`):** `cereal_cleaned.csv`, `cereal_standardized.csv`, and `cereal_segmented.csv` for each algorithm.
- **Metrics & Profiles (`reports/artifacts/<algo>/`):** JSON metrics summaries, parameter-scan CSVs, linkage cophenetic scores (Hierarchical), and original-unit mean/median cluster profiles.
- **Deployable Models (`models/<algo>/`):** `kmeans_pipeline.joblib`, `hierarchical_bundle.joblib`, and `dbscan_bundle.joblib`.

---

## Notes & Limitations

- **Serving-size terminology:** Although the problem statement describes quantities as "per 100g serving," observed magnitudes (`Calories` 50–160 kcal, `Sugars` 0–15 g) match standard single-serving (~30 g) nutrition labels; `Vitamins and Minerals` represents discrete % DV fortification tiers (`0`, `25`, `100`).
- **Small sample size (`n = 74`):** Small niche clusters (`n = 3–6`) should be interpreted as exploratory product archetypes rather than large market segments; `American Home Food Products` is represented by only one cereal (`Maypo`).
- **Algorithm trade-offs:** K-Means assumes roughly spherical clusters; Hierarchical merges are greedy and irreversible; DBSCAN's single global `ε` merges most mainstream products into one dense core when density varies across fortification tiers.
