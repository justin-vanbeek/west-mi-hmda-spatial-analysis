# west-mi-hmda-spatial-disparities
**CIS 635 Spatial Data Science** — *2025 West Michigan HMDA Mortgage Pricing & Lending Disparity Analysis Across Protected and Low-Income Neighborhoods*

## Overview
This repository implements a reproducible Python **Three-Pillar Spatial Knowledge Graph & Econometric Pipeline** evaluating 2025 Home Mortgage Disclosure Act (HMDA) mortgage pricing (APR-over-APOR rate spreads), High-Priced/High-Cost incidence (HPML/HOEPA), and underwriting denial rates across **10 contiguous West Michigan counties** (`409` populated Census tracts and `305` active originating Legal Entity Identifiers [`LEIs`]).

---

## Reproducible Three-Notebook Architecture

Run the notebooks sequentially from `01` to `03`. Relative repository paths (`processed/`, `data/processed/`) resolve automatically in local clones and fall back to Google Drive when executed in Google Colab.

| Stage | Notebook | Scope & Analytical Role | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **01** | `01_data_prep_west_michigan_housing.ipynb` | **Data Ingestion & Multi-Source Fusion:** Filters 2025 Michigan HMDA LAR (`78,788` regional filings), pulls 2020–2024 Census ACS (`B15003`, `B19013`, `B03002`, `DP03`) & FFIEC MFI ratios, caches TIGER/Line geometries, and resolves all `305` active LEIs + parent Bank Holding Companies via GLEIF. | `west_mi_2025_master.parquet`, `west_mi_tract_demographics_master.csv`, `west_mi_tract_education_detailed.csv`, `lei_institution_names.csv` |
| **02** | `02_analysis_west_michigan_housing.ipynb` | **Two-Stage Econometrics & Institutional Channel Pricing:** Executes Stage 1 (`N = 21,972` decided / `17,916` priced) $\rightarrow$ Stage 2 (`N = 16,638` real-property) chattel & decimal-error hygiene, tract-clustered OLS/Logit/LEI-FE models, 7-channel & BHC pricing decompositions, and `"Neither"`-tract counterfactuals (`N = 13,170`). | **Tables 1–4**, **Figures 1–4 & 6** (300-DPI PNGs), companion forest & BHC leaderboard charts + summary CSVs |
| **03** | `03_map_analysis_west_michigan_housing.ipynb` | **Spatial Knowledge Graph, Anselin LISA & Interactive Maps:** Computes Queen-contiguity Global/Local Moran's $I$ (`esda`/`libpysal`), NetworkX `Tract–LEI–Outcome` hotspot centrality, static spatial diagnostics, and standalone Plotly MapLibre HTML explorers. | **Figure 5**, **Table 5**, `west_mi_2025_interactive_choropleth.html`, `west_mi_2025_bank_lender_applications_map.html` |

> **Important — Viewing Interactive Maps & Notebook Outputs (Run Code to Render):**  
> Inline Plotly MapLibre cell outputs in **`03_map_analysis_west_michigan_housing.ipynb`** are intentionally cleared prior to committing to GitHub because (1) embedded 409-tract GeoJSON geometries and multi-channel application coordinates exceed GitHub's notebook API payload limits, and (2) GitHub's static `.ipynb` viewer blocks WebGL/JavaScript execution. **To render and interact with the live maps, open Notebook `03` in Google Colab or JupyterLab and run all cells (`Runtime -> Run all`)**, or download and open the generated `.html` map files directly in any desktop web browser.

---

## Prerequisites & Data Acquisition

* **Environment:** Python 3.10+ (tested in Google Colab Pro and local JupyterLab). Install dependencies via:
  ```bash
  pip install -r requirements.txt
  ```

Raw statewide HMDA Loan Application Register (LAR) files exceed GitHub's 100 MB file-size limit and are excluded via `.gitignore`. To reproduce the pipeline from raw filings:

1. **HMDA LAR Data (2025 Michigan):**
   * Visit the [FFIEC HMDA Data Browser (2025 Michigan)](https://ffiec.cfpb.gov/data-browser/data/2025?category=states&items=MI).
   * Select **Year:** `2025` and **Geography (State):** `Michigan (MI)`.
   * Click **Download Dataset** (CSV format) and save to `data/raw/2025_MI_hmda.csv` (or `state_MI.csv` in your configured `PROJECT_DIR`).
2. **U.S. Census ACS 5-Year API & TIGER/Line Geometries:**
   * Tract-level socioeconomic variables (`B15003` educational attainment, `B19013` / `B19113` income, `B03002` race/ethnicity, and `DP03` employment/unemployment) are fetched per county via the Census API in Notebook `01`.
   * Re-running the live Census API pull recommends a free [U.S. Census Data API key](https://api.census.gov/data/key_signup.html). In Google Colab, add it via the **Secrets** sidebar as `CENSUS_API_KEY` (with notebook access enabled). *(Note: Pre-fetched tract tables are cached in `data/processed/west_mi_tract_demographics_master.csv`, so Notebooks `02` and `03` run without an API key.)*
   * 2024/2025 Michigan Census tract, hydrography (inland lakes), and primary/secondary highway TIGER/Line shapefiles (`tl_2024_26_tract.zip`, etc.) are auto-fetched and cached (`west_mi_tracts_2024_cached.geojson`).
3. **GLEIF Legal Entity Identifier Hierarchy:**
   * Notebook `01` queries the [GLEIF API](https://api.gleif.org/api/v1/lei-records) to resolve all `305` active West Michigan originating LEIs to legal entity names (`lei_institution_names.csv`) and ultimate parent Bank Holding Companies (`lei_ultimate_parents_cached.csv`), consolidating multi-charter subsidiaries (e.g., rolling *Barrington Bank & Trust*, *Macatawa Bank*, and sister charters into *Wintrust Financial Corp.*).

---

## Execution Order & Methodology Breakdown

### Step 1: Run `01_data_prep_west_michigan_housing.ipynb`
Filters statewide records to the 10 West Michigan counties (`Allegan`, `Barry`, `Ionia`, `Kalamazoo`, `Kent`, `Montcalm`, `Muskegon`, `Newaygo`, `Oceana`, `Ottawa`), enforces zero-padded 11-digit `GEOID` strings, merges FFIEC/ACS tract baselines and GLEIF hierarchies, and exports `west_mi_2025_master.parquet`.

### Step 2: Run `02_analysis_west_michigan_housing.ipynb`
Executes the tabular econometric investigation and exports all 300-DPI statistical charts and regression tables:

1. **Scope Enforcement & Statutory Regulation C / Z Indicators (`Table 1` & `Table 2`):**
   * **Homeownership Entry Scope:** Isolates first-lien, principal-residence, closed-end, non-commercial home purchases (`loan_purpose == 1`, `lien_status == 1`, `occupancy_type == 1`, `open_end_line_of_credit != 1`, `reverse_mortgage != 1`, `business_or_commercial_purpose != 1`), yielding **`N = 21,972` Stage 1 decided applications** and **`N = 17,916` Stage 1 priced originations**.
   * **Three Disparity Pillars:**
     * *Continuous APR Rate Spread (`rate_spread`):* Originated all-in APR minus the weekly FFIEC Average Prime Offer Rate (APOR), expressed in basis points (`1 pp = 100 bps`).
     * *Dual-Threshold High-Priced & High-Cost Triggers (`is_hpml`, 12 CFR 1026.35; `hoepa_status`, 12 CFR 1026.32):* Flags first-lien conforming purchases at `>= 150 bps` over APOR (`>= 250 bps` jumbo) alongside statutory HOEPA triggers.
     * *Decided Underwriting Denial Rate (`is_denied`, 12 CFR 1003.4(a)(16)):* Formal denials (`action_taken == 3`) over decided applications (`action_taken in {1, 3}`), paired with primary denial-reason decomposition (`denial_reason_1`).
   * **Two-Stage Data Hygiene & Collateral Quarantine:** Separates *Race Not Available* filings (`n = 3,216`) from demographic reference groups, quarantines a 100x decimal-vs.-percentage-point `rate_spread` reporting defect at specialty chattel filer *Zippy Loans, LLC* (`n = 66`, `9.48%` mean note rate reported as `0.038 pp` spread), and carves out personal-property manufactured-housing chattel specialists (`n = 745`, `$65k` median loan, `+456.3 bps` mean spread, `99.6%` HPML incidence) to isolate the **`N = 16,638` Stage 2 real-property final analyzed sample** (`Figure 6`).
2. **Expected-vs.-Actual Multivariate Regressions (`statsmodels` -> `Table 3`, `Figure 1`, `Figure 2`):**
   * Fits Census-tract-clustered (`GEOID`) OLS, Logit (Odds Ratios & Average Marginal Effects), and high-dimensional Linear Probability Models across nested specifications:
     * **Spec A:** Borrower financials (`log(loan_amount)`, `log(income)`, continuous DTI) + ACS tract education & unemployment + county fixed effects.
     * **Spec B & Spec B Clean (`N = 16,638`):** Adds CLTV, the `DTI >= 50%` Automated Underwriting System (AUS) cliff (`OR = 15.41`, `+33.80 pp` denial jump), and loan program (`Conventional`, `FHA`, `VA`, `USDA`), confirming geographic parity on clean real-property loans (`-2.0 bps` in LMI and Majority-Minority tracts, `p > 0.16`).
     * **Spec C (+ Originating-Lender `LEI` Fixed Effects):** Absorbs cross-lender sorting (`Adjusted R² = 0.7322` on Stage 1 `N = 17,449`; `Adjusted R² = 0.46` on Stage 2 real-property `N = 16,638`), leaving within-lender tract pricing (`-1.2` to `-1.3 bps`) and denial differentials (`+0.22` to `+0.82 pp`) statistically indistinguishable from zero.
3. **Seven-Channel Institutional Taxonomy & `"Neither"`-Tract Counterfactual (`Table 4`, `Figure 3`, `Figure 4`):**
   * Classifies all real-property originators (`N = 16,638`) across **7 lending channels**:
     1. *Money-Center & Super-Regional Chartered Banks (`>= $100B` assets — CRA-examined)*
     2. *Mid-Size Regional Chartered Banks (`$10B–$100B` assets — CRA-examined, BHC-consolidated)*
     3. *Local & Community Chartered Banks (`< $10B` assets — CRA-examined)*
     4. *Credit Unions (NCUA-regulated member portfolio lenders — CRA-exempt)*
     5. *Direct-to-Consumer (DTC) Algorithmic FinTechs (e.g., Rocket, Zillow, Guaranteed Rate, MRC)*
     6. *Wholesale / Broker Automated Platforms (e.g., UWM, Canopy, PennyMac)*
     7. *Traditional Retail Non-Banks (branch loan-officer / warehouse-to-securitization model)*
   * **Within-Lender CRA Discounts vs. Non-CRA Neutrality:** Chartered banks price comparable LMI and Majority-Minority tract loans `-7.7` to `-12.9 bps` below their own Non-LMI loans (`p < 0.02`), whereas credit unions, FinTechs, wholesale platforms, and traditional retail non-banks price flat across tract borders.
   * **Out-of-LMI (`"Neither"`-Tract) Counterfactual (`N = 13,170`):** Portable `<80% Area MFI` borrower discounts (`-10.2` to `-33.9 bps`, `p < 0.01`) persist across all 7 channels via GSE *HomeReady*/*Home Possible* LLPA waivers and CRA Borrower Distribution scoring, whereas place-gated minority discounts vanish—exposing a `+6.0 bps` (`p = 0.0215`) within-lender minority spread premium at traditional retail non-banks alongside statistical parity at algorithmic DTC FinTechs (`+2.6 bps`, `p = 0.5926`).

### Step 3: Run `03_map_analysis_west_michigan_housing.ipynb`
Executes spatial autocorrelation diagnostics, graph centrality queries, and interactive cartographic exports:

1. **Spatial Autocorrelation (Anselin LISA) & Manufactured-Housing Hotspot Discovery (`Figure 5`):**
   * Joins TIGER/Line Census tract polygons (`GeoPandas`), constructs row-standardized Queen contiguity weights (`libpysal.weights.Queen`), and computes Global Moran's $I$ (`I = 0.1778`, `p = 0.001` on Stage 1 excess spreads) and 999-permutation Local Moran's $I$ (`esda.Moran_Local`) across `409` tracts.
   * Demonstrates that **all 11 of the Top 11 Stage 1 excess-spread tracts** (`+61.0` to `+356.8 bps` above underwriting fundamentals) reflect localized manufactured-home chattel lending dominated by *21st Mortgage Corp.* and *Triad Financial Services*, overlaid with `82` geocoded Manufactured Home Communities.
2. **Spatial Knowledge Graph (`NetworkX`) & Standalone MapLibre HTML Explorers (`Plotly` -> `Table 5`):**
   * Encodes heterogeneous `Tract–Lender (LEI)–Outcome` graph edges to extract dominant lender shares, active lender degree centrality, and GLEIF BHC consolidations.
   * Exports browser-ready interactive MapLibre (`carto-positron`) HTML artifacts overlaid with TIGER/Line inland lakes, primary West Michigan freeways (`US-131`, `I-96`, `I-196`, `I-94`, `US-31`, `M-6`), and 10-county boundaries:
     * `west_mi_2025_interactive_choropleth.html` (8-layer demographic, pricing, denial, HPML, and LISA explorer with `B15003` education hovercards)
     * `west_mi_2025_bank_lender_applications_map.html` (7-channel and BHC-consolidated application disposition dot map)

---

## Key References
* Anselin, L. (1995). Local indicators of spatial association—LISA. *Geographical Analysis*, 27(2), 93–115.
* Avery, R. B., Brevoort, K. P., & Canner, G. B. (2007). Opportunities and issues in using HMDA data. *Journal of Real Estate Research*, 29(4), 351–380.
* Bartlett, R., Morse, A., Stanton, R., & Wallace, N. (2022). Consumer-lending discrimination in the FinTech era. *Journal of Financial Economics*, 143(1), 30–56.
* Bayer, P., Ferreira, F., & Ross, S. L. (2018). What drives racial and ethnic differences in high-cost mortgages? The role of high-risk lenders. *The Review of Financial Studies*, 31(1), 175–205.
* Bhutta, N., & Hizmo, A. (2021). Do minorities pay more for mortgages? *The Review of Financial Studies*, 34(2), 763–789.
