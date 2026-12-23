# west-mi-hmda-spatial-disparities
**Spatial Data Science** — *2025 West Michigan HMDA Mortgage Pricing & Lending Disparity Analysis Across Protected and Low-Income Neighborhoods*

## Overview
This repository implements a reproducible Python **Three-Pillar Spatial Knowledge Graph & Econometric Pipeline** evaluating 2025 Home Mortgage Disclosure Act (HMDA) mortgage pricing (APR-over-APOR rate spreads), High-Priced/High-Cost incidence (HPML/HOEPA), and underwriting denial rates across **10 contiguous West Michigan counties** (`409` populated Census tracts and `305` active originating Legal Entity Identifiers [`LEIs`]).

---

## Reproducible Four-Notebook Architecture

Start with `00` for a self-contained executive walkthrough, or run `01` through `03` sequentially to reproduce the full data-to-map pipeline from raw filings. Relative repository paths (`processed/`, `data/processed/`) resolve automatically in local clones and fall back to Google Drive when executed in Google Colab.

| Stage | Notebook | Scope & Analytical Role | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **00** | `00_executive_summary_west_michigan_housing.ipynb` | **Executive Walkthrough & Multiplicity Summary:** Synthesizes two-stage sample hygiene, the 4-panel disparity collapse, 7-channel pricing & Benjamini–Hochberg FDR / Holm–Bonferroni checks, the 5-loan stylized rate-sheet decomposition, and spatial chattel hotspot diagnostics. | Executive tables (`Table 4B`), summary figures, and inline multiplicity diagnostics |
| **01** | `01_data_prep_west_michigan_housing.ipynb` | **Data Ingestion & Multi-Source Fusion:** Filters 2025 Michigan HMDA LAR (`78,788` regional filings), pulls 2020–2024 Census ACS (`B15003`, `B19013`, `B03002`, `DP03`) & FFIEC MFI ratios, caches TIGER/Line geometries, and resolves all `305` active LEIs + parent Bank Holding Companies via GLEIF. | `west_mi_2025_master.parquet`, `west_mi_tract_demographics_master.csv`, `west_mi_tract_education_detailed.csv`, `lei_institution_names.csv` |
| **02** | `02_analysis_west_michigan_housing.ipynb` | **Two-Stage Econometrics, Multiplicity Audit & Institutional Pricing:** Executes Stage 1 (`N = 21,972` decided / `17,916` priced) $\rightarrow$ Stage 2 (`N = 16,638` real-property) chattel & decimal-error hygiene, tract-clustered OLS/Logit/LEI-FE models, 7-channel & BHC pricing decompositions, `"Neither"`-tract counterfactuals (`N = 13,170`), and 95% CI / FDR contrast checks (`CELL 4H`). | **Tables 1–4 & 4B**, **Figures 1–6 & 8** (300-DPI PNGs), companion forest & BHC leaderboard charts + summary CSVs |
| **03** | `03_map_analysis_west_michigan_housing.ipynb` | **Spatial Knowledge Graph, Anselin LISA & Interactive Maps:** Computes Queen-contiguity Global/Local Moran's $I$ (`esda`/`libpysal`), NetworkX `Tract–LEI–Outcome` hotspot centrality, static spatial diagnostics, and standalone Plotly MapLibre HTML explorers. | **Figure 7**, **Table 5**, `west_mi_2025_interactive_choropleth.html`, `west_mi_2025_bank_lender_applications_map.html` |

> **Important — Viewing Interactive Maps & Notebook Outputs (Run Code to Render):**  
> Inline Plotly MapLibre cell outputs in **`03_map_analysis_west_michigan_housing.ipynb`** are intentionally cleared prior to committing to GitHub because (1) embedded 409-tract GeoJSON geometries and multi-channel application coordinates exceed GitHub's notebook API payload limits, and (2) GitHub's static `.ipynb` viewer blocks WebGL/JavaScript execution. **To render and interact with the live maps, open Notebook `03` in Google Colab or JupyterLab and run all cells (`Runtime -> Run all`)**, or download and open the generated `.html` map files directly in any desktop web browser.

---

## Prerequisites & Data Acquisition

- **Environment:** Python 3.10+ (tested in Google Colab Pro and local JupyterLab). Install dependencies via:
  ```bash
  pip install -r requirements.txt
