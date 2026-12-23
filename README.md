# west-mi-hmda-spatial-disparities
**Spatial Data Science** — *2025 West Michigan HMDA Mortgage Pricing & Lending Analysis*

## Overview
This repository implements a reproducible Python **Three-Pillar Spatial Knowledge Graph & Econometric Pipeline** evaluating 2025 Home Mortgage Disclosure Act (HMDA) mortgage pricing (APR-over-APOR rate spreads), High-Priced/High-Cost incidence (HPML/HOEPA), and underwriting denial rates across **10 contiguous West Michigan counties** (`409` populated Census tracts and `305` active originating Legal Entity Identifiers [`LEIs`]).

### Headline Empirical Findings (2025 West Michigan, *N* = 21,972 Decided / 16,638 Clean Real-Property Originations)
- **Within-Lender Geographic & Hispanic Sorting Parity:** Large unadjusted APR-spread gaps (`+58.7 bps` in LMI-Only and `+79.3 bps` in Dual LMI + Majority-Minority tracts vs. `+38.5 bps` in `"Neither"` tracts), elevated HPML shares, and higher denial rates dissipate within originating lenders (`-1.5 bps`, `95% CI [-4.1, +1.1]`, `p = 0.2661` in LMI; `-2.2 bps`, `95% CI [-5.4, +1.0]`, `p = 0.1726` in Majority-Minority tracts) once fixed closing-cost scaling (`$4,201` median), CLTV, the `50%` DTI cliff (`+33.80 pp` denial jump), product mix, and personal-property chattel credit are controlled. Exact `LEI` fixed effects likewise collapse market-wide Hispanic sorting gaps to `+2.2 bps` (`95% CI [-0.7, +5.1]`, `p = 0.1314`).
- **Chattel Credit Drives Spatial Hotspots:** Spatial Knowledge Graph and Anselin LISA diagnostics isolate `745` personal-property manufactured-home chattel loans (`+456.3 bps` mean spread; `99.6%` HPML) at specialist originators (*21st Mortgage Corp.* and *Triad Financial Services*) as the primary driver across all Top 11 Stage 1 excess-spread tracts.
- **Depository Rate Leadership, CRA Compression & Non-Bank Deal-Flow Share:** Member-owned Credit Unions (`-15.4 bps` vs. peer-adjusted regional mean; `~33.7%` share) and Mid-Size Regional Chartered Banks (`-10.3 bps`) anchor low-cost regional lending ahead of market-parity DTC FinTechs (`+2.0 bps`; `~6.3%` share), Wholesale Brokers (`+6.9 bps`; `7.8%` share), and Traditional Retail Non-Banks (`+15.0 bps`; `~30.8%` share). Non-CRA channels price flat across tract borders, whereas CRA-examined chartered banks (`~21.4%` combined share) price comparable LMI and Majority-Minority loans `-7.7` to `-12.9 bps` below their own Non-LMI originations (reaching `-9.0` to `-19.4 bps` at leading regional and community charters; `FDR q < 0.02`).
- **Outside CRA Borders (`"Neither"` Tracts, *N* = 13,170):** Portable `<80% Area MFI` borrower discounts persist across all 7 channels (`-10.2` to `-33.9 bps`, `FDR q < 0.01`), while place-gated bank discounts turn off—making ~13 to 30 bps of **between-channel sorting** into higher-spread Traditional Retail Non-Banks (`+15.0 bps` baseline, alongside an exploratory `+6.0 bps` unadjusted within-lender minority residual, `95% CI [+0.9, +11.1]`, `p = 0.0215`, `FDR q = 0.15`) the primary driver of elevated borrowing costs.

---

## Reproducible Four-Notebook Architecture

Start with `00` for a self-contained executive walkthrough, or run `01` through `03` sequentially to reproduce the full data-to-map pipeline from raw filings. Relative repository paths (`processed/`, `data/processed/`) resolve automatically in local clones and fall back to Google Drive when executed in Google Colab.

| Stage | Notebook | Scope & Analytical Role | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **00** | `00_executive_summary_west_michigan_housing.ipynb` | **Executive Walkthrough & Multiplicity Summary:** Synthesizes two-stage sample hygiene, the 4-panel pricing and approval decomposition, 7-channel pricing & Benjamini–Hochberg FDR / Holm–Bonferroni checks, the 5-loan stylized rate-sheet decomposition, and spatial chattel hotspot diagnostics. | Executive tables (`Table 4B`), summary figures, and inline multiplicity diagnostics |
| **01** | `01_data_prep_west_michigan_housing.ipynb` | **Data Ingestion & Multi-Source Fusion:** Filters 2025 Michigan HMDA LAR (`78,788` regional filings), pulls 2020–2024 Census ACS (`B15003`, `B19013`, `B03002`, `DP03`) & FFIEC MFI ratios, caches TIGER/Line geometries, and resolves all `305` active LEIs + parent Bank Holding Companies via GLEIF. | `west_mi_2025_master.parquet`, `west_mi_tract_demographics_master.csv`, `west_mi_tract_education_detailed.csv`, `lei_institution_names.csv` |
| **02** | `02_analysis_west_michigan_housing.ipynb` | **Two-Stage Econometrics, Multiplicity Audit & Institutional Pricing:** Executes Stage 1 (`N = 21,972` decided / `17,916` priced) -> Stage 2 (`N = 16,638` real-property) chattel & decimal-error hygiene, tract-clustered OLS/Logit/LEI-FE models, 7-channel & BHC pricing decompositions, `"Neither"`-tract counterfactuals (`N = 13,170`), and 95% CI / FDR contrast checks (`CELL 4H`). | **Tables 1–4 & 4B**, **Figures 1–5 & 7** (300-DPI PNGs), companion charts + summary CSVs |
| **03** | `03_map_analysis_west_michigan_housing.ipynb` | **Spatial Knowledge Graph, Anselin LISA & Interactive Maps:** Computes Queen-contiguity Global/Local Moran's *I* (`esda`/`libpysal`), NetworkX `Tract–LEI–Outcome` hotspot centrality, static spatial diagnostics, and standalone Plotly MapLibre HTML explorers. | **Figure 6**, **Table 5**, `west_mi_2025_interactive_choropleth.html`, `west_mi_2025_bank_lender_applications_map.html` |

> **Important — Viewing Interactive Maps & Notebook Outputs (Run Code to Render):**  
> Inline Plotly MapLibre cell outputs in **`03_map_analysis_west_michigan_housing.ipynb`** are intentionally cleared prior to committing to GitHub because (1) embedded 409-tract GeoJSON geometries and multi-channel application coordinates exceed GitHub's notebook API payload limits, and (2) GitHub's static `.ipynb` viewer blocks WebGL/JavaScript execution. **To render and interact with the live maps, open Notebook `03` in Google Colab or JupyterLab and run all cells (`Runtime -> Run all`)**, or download and open the generated `.html` map files directly in any desktop web browser.

---

## Prerequisites & Data Acquisition

- **Environment:** Python 3.10+ (tested in Google Colab Pro and local JupyterLab). Install dependencies via:

      pip install -r requirements.txt

Raw statewide HMDA Loan Application Register (LAR) files exceed GitHub's 100 MB file-size limit and are excluded via `.gitignore`. To reproduce the pipeline from raw filings:

1. **HMDA LAR Data (2025 Michigan):**
  - Visit the [FFIEC HMDA Data Browser (2025 Michigan)](https://ffiec.cfpb.gov/data-browser/data/2025?category=states&items=MI).
  - Select **Year:** `2025` and **Geography (State):** `Michigan (MI)`.
  - Click **Download Dataset** (CSV format) and save to `data/raw/2025_MI_hmda.csv` (or `state_MI.csv` in your configured `PROJECT_DIR`).
2. **U.S. Census ACS 5-Year API & TIGER/Line Geometries:**
  - Tract-level socioeconomic variables (`B15003` educational attainment, `B19013` / `B19113` income, `B03002` race/ethnicity, and `DP03` employment/unemployment) are fetched per county via the Census API in Notebook `01`.
  - Re-running the live Census API pull recommends a free [U.S. Census Data API key](https://api.census.gov/data/key_signup.html). In Google Colab, add it via the **Secrets** sidebar as `CENSUS_API_KEY` (with notebook access enabled). *(Note: Pre-fetched tract tables are cached in `data/processed/west_mi_tract_demographics_master.csv`, so Notebooks `00`, `02`, and `03` run without an API key.)*
  - 2024/2025 Michigan Census tract, hydrography (inland lakes), and primary/secondary highway TIGER/Line shapefiles (`tl_2024_26_tract.zip`, etc.) are auto-fetched and cached (`west_mi_tracts_2024_cached.geojson`).
3. **GLEIF Legal Entity Identifier Hierarchy:**
  - Notebook `01` queries the [GLEIF API](https://api.gleif.org/api/v1/lei-records) to resolve all `305` active West Michigan originating LEIs to legal entity names (`lei_institution_names.csv`) and ultimate parent Bank Holding Companies (`lei_ultimate_parents_cached.csv`), consolidating multi-charter subsidiaries (e.g., rolling *Barrington Bank & Trust*, *Macatawa Bank*, and sister charters into *Wintrust Financial Corp.*).

---

## Execution Order & Methodology Breakdown

### Step 1: Run `01_data_prep_west_michigan_housing.ipynb`
Filters statewide records to the 10 West Michigan counties (`Allegan`, `Barry`, `Ionia`, `Kalamazoo`, `Kent`, `Montcalm`, `Muskegon`, `Newaygo`, `Oceana`, `Ottawa`), enforces zero-padded 11-digit `GEOID` strings, merges FFIEC/ACS tract baselines and GLEIF hierarchies, and exports `west_mi_2025_master.parquet`.

### Step 2: Run `02_analysis_west_michigan_housing.ipynb`
Executes the tabular econometric investigation, multiplicity diagnostics, and 300-DPI statistical chart exports:

1. **Scope Enforcement & Statutory Regulation C / Z Indicators (`Table 1` & `Table 2`):**
  - **Homeownership Entry Scope:** Isolates first-lien, principal-residence, closed-end, non-commercial home purchases (`loan_purpose == 1`, `lien_status == 1`, `occupancy_type == 1`, `open_end_line_of_credit != 1`, `reverse_mortgage != 1`, `business_or_commercial_purpose != 1`), yielding **`N = 21,972` Stage 1 decided applications** and **`N = 17,916` Stage 1 priced originations**.
  - **Three Evaluation Pillars:**
    - *Continuous APR Rate Spread (`rate_spread`):* Originated all-in APR minus the weekly FFIEC Average Prime Offer Rate (APOR), expressed in basis points (`1 pp = 100 bps`).
    - *Dual-Threshold High-Priced & High-Cost Triggers (`is_hpml`, 12 CFR 1026.35; `hoepa_status`, 12 CFR 1026.32):* Flags first-lien conforming purchases at `>= 150 bps` over APOR (`>= 250 bps` jumbo) alongside statutory HOEPA triggers.
    - *Decided Underwriting Denial Rate (`is_denied`, 12 CFR 1003.4(a)(16)):* Formal denials (`action_taken == 3`) over decided applications (`action_taken in {1, 3}`), paired with primary denial-reason decomposition (`denial_reason_1`).
  - **Two-Stage Data Hygiene & Collateral Quarantine:** Separates *Race Not Available* filings (`n = 3,216`) from demographic reference groups, quarantines a 100x decimal-vs.-percentage-point `rate_spread` reporting defect at specialty chattel filer *Zippy Loans, LLC* (`n = 66`, `9.48%` mean note rate reported as `0.038 pp` spread), and carves out personal-property manufactured-housing chattel specialists (`n = 745`, `$65k` median loan, `+456.3 bps` mean spread, `99.6%` HPML incidence; `Figure 7`) to isolate the **`N = 16,638` Stage 2 real-property final analyzed sample**.
2. **Expected-vs.-Actual Multivariate Regressions (`statsmodels` -> `Table 3`, `Figure 1`, `Figure 2`):**
  - Fits Census-tract-clustered (`GEOID`, `VIF = 1.11–2.69`) OLS, Logit (Odds Ratios & Average Marginal Effects), and high-dimensional Linear Probability Models across nested specifications:
    - **Spec A:** Borrower financials (`log(loan_amount)`, `log(income)`, continuous DTI) + ACS tract education & unemployment + county fixed effects (`Adjusted R² = 0.3161`).
    - **Spec B & Spec B Clean (`N = 16,638`):** Adds CLTV, the `DTI >= 50%` Automated Underwriting System (AUS) cliff (`OR = 15.41`, `+33.80 pp` denial jump), and loan program (`Conventional`, `FHA`, `VA`, `USDA`), confirming geographic parity on clean real-property loans (`Adjusted R² = 0.2224`; `-2.0 bps` in LMI and Majority-Minority tracts, `p > 0.16`).
    - **Spec C & Spec C Clean (+ Originating-Lender `LEI` Fixed Effects):** Absorbs cross-lender sorting (`Adjusted R² = 0.7734` on Stage 1 `N = 17,449`, `-1.2` to `-1.3 bps`; `Adjusted R² = 0.3678` on Stage 2 real-property `N = 16,638`), leaving within-lender real-property tract pricing (`-1.5 bps`, `95% CI [-4.1, +1.1]`, `p = 0.2661` in LMI; `-2.2 bps`, `95% CI [-5.4, +1.0]`, `p = 0.1726` in Majority-Minority), HPML incidence (`+0.13` to `+0.26 pp`, `p > 0.60`), and denial differentials (`+0.22` to `+0.82 pp`, `p > 0.53`) statistically indistinguishable from zero.
3. **Seven-Channel Institutional Taxonomy, Multiplicity Audit & `"Neither"`-Tract Counterfactual (`Tables 4 & 4B`, `Figures 3–5`, `CELL 4H`):**
  - Classifies all real-property originators (`N = 16,638`) across **7 lending channels** (evaluated against the `0.0 bps` peer-adjusted regional mean):
    1. *Money-Center & Super-Regional Chartered Banks (`>= $100B` assets; `-2.6 bps`, `7.4%` share — CRA-examined)*
    2. *Mid-Size Regional Chartered Banks (`$10B–$100B` assets; `-10.3 bps`, `3.8%` share — CRA-examined, BHC-consolidated)*
    3. *Local & Community Chartered Banks (`< $10B` assets; `+4.6 bps`, `10.2%` share — CRA-examined)*
    4. *Credit Unions (`-15.4 bps`, `33.7%` share — NCUA-regulated member portfolio lenders, CRA-exempt)*
    5. *Direct-to-Consumer (DTC) Algorithmic FinTechs (`+2.0 bps`, `6.3%` share — e.g., Rocket, Zillow, Guaranteed Rate, MRC)*
    6. *Wholesale / Broker Automated Platforms (`+6.9 bps`, `7.8%` share — e.g., UWM, Canopy, PennyMac)*
    7. *Traditional Retail Non-Banks (`+15.0 bps`, `30.8%` share — branch loan-officer / warehouse-to-securitization model)*
  - **Within-Lender CRA Discounts vs. Non-CRA Neutrality:** CRA-examined chartered banks price comparable LMI and Majority-Minority tract loans `-7.7` to `-12.9 bps` below their own Non-LMI originations (`95% CI [-14.1, -1.3]` at `>= $100B` banks, `p = 0.0187`; `95% CI [-20.1, -5.7]` at `< $10B` banks, `p = 0.0005`, `FDR q = 0.0035`; reaching `-9.0` to `-19.4 bps`, `FDR q < 0.02` at leading regional and community charters), whereas credit unions, FinTechs, wholesale platforms, and traditional retail non-banks price flat across tract borders.
  - **Out-of-LMI (`"Neither"`-Tract) Counterfactual & Multiplicity Standard (`N = 13,170`, `CELL 4H`):** Portable `<80% Area MFI` borrower discounts (`-10.2` to `-33.9 bps`, `p < 0.01`, `FDR q < 0.01`) persist across all 7 channels via GSE *HomeReady*/*Home Possible* LLPA waivers and CRA Borrower-Distribution scoring. Once place-gated bank discounts turn off, borrower cost differences hinge primarily on ~13 to 30 bps of **between-channel sorting** (`+15.0 bps` Traditional Retail Non-Bank baseline vs. `-15.4 bps` Credit Unions, `-10.3 bps` Regional Chartered Banks, and `+2.0 bps` DTC FinTechs), while within-lender minority differentials do not survive Benjamini–Hochberg FDR or Holm–Bonferroni multiplicity checks across any channel—including an exploratory `+6.0 bps` unadjusted residual at Traditional Retail Non-Banks (`95% CI [+0.9, +11.1]`, `p = 0.0215`, `FDR q = 0.1505`, `n = 417`) that overlaps DTC FinTech's wide interval (`+2.6 bps`, `95% CI [-6.9, +12.1]`, `p = 0.5926`, `n = 106`; contrast `p = 0.54`).

### Step 3: Run `03_map_analysis_west_michigan_housing.ipynb`
Executes spatial autocorrelation diagnostics, graph centrality queries, and interactive cartographic exports:

1. **Spatial Autocorrelation (Anselin LISA) & Manufactured-Housing Hotspot Discovery (`Figure 6`):**
  - Joins TIGER/Line Census tract polygons (`GeoPandas`), constructs row-standardized Queen contiguity weights (`libpysal.weights.Queen`), and computes Global Moran's *I* (`I = 0.1778`, `p = 0.001` on Stage 1 excess spreads) and 999-permutation Local Moran's *I* (`esda.Moran_Local`) across `409` tracts.
  - Demonstrates that **all 11 of the Top 11 Stage 1 excess-spread tracts** (`+61.0` to `+356.8 bps` above underwriting fundamentals) reflect localized manufactured-home chattel lending dominated by *21st Mortgage Corp.* and *Triad Financial Services*, overlaid with `82` geocoded Manufactured Home Communities.
2. **Spatial Knowledge Graph (`NetworkX`) & Standalone MapLibre HTML Explorers (`Plotly` -> `Table 5`):**
  - Encodes heterogeneous `Tract–Lender (LEI)–Outcome` graph edges to extract dominant lender shares, active lender degree centrality, and GLEIF BHC consolidations.
  - Exports browser-ready interactive MapLibre (`carto-positron`) HTML artifacts overlaid with TIGER/Line inland lakes, primary West Michigan freeways (`US-131`, `I-96`, `I-196`, `I-94`, `US-31`, `M-6`), and 10-county boundaries:
    - `west_mi_2025_interactive_choropleth.html` (8-layer demographic, pricing, denial, HPML, and LISA explorer with `B15003` education hovercards)
    - `west_mi_2025_bank_lender_applications_map.html` (7-channel and BHC-consolidated application disposition dot map)

---

## Key References
- Anselin, L. (1995). Local indicators of spatial association—LISA. *Geographical Analysis*, 27(2), 93–115.
- Avery, R. B., Brevoort, K. P., & Canner, G. B. (2007). Opportunities and issues in using HMDA data. *Journal of Real Estate Research*, 29(4), 351–380.
- Bartlett, R., Morse, A., Stanton, R., & Wallace, N. (2022). Consumer-lending discrimination in the FinTech era. *Journal of Financial Economics*, 143(1), 30–56.
- Bayer, P., Ferreira, F., & Ross, S. L. (2018). What drives racial and ethnic differences in high-cost mortgages? The role of high-risk lenders. *The Review of Financial Studies*, 31(1), 175–205.
- Bhutta, N., & Hizmo, A. (2021). Do minorities pay more for mortgages? *The Review of Financial Studies*, 34(2), 763–789.
