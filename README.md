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

## How the Baseline vs. Audit Test Models Work (Plain-English Intuition, Equations & Worked Examples)

A naive comparison of raw neighborhood averages confuses **deal math** and **which lender a buyer chooses** with within-lender pricing bias. Because APR measures *total* annual borrowing cost—folding roughly `$4,201` in median fixed closing costs plus mortgage insurance onto the note rate—spreading `$4,201` across a `$140,000` starter home raises APR roughly twice as much in basis points as spreading the same `$4,201` across a `$350,000` suburban purchase, even on an identical rate sheet.

To separate underwriting math from neighborhood and channel pricing, the pipeline estimates four transparent stages:

### 1. Stage I — Pure Observable-Credit Baseline ("Rate-Sheet Benchmark")
First, we predict what a loan *should* cost (`Spread` = APR minus weekly FFIEC APOR, in basis points) based strictly on observable deal terms and county market baselines—**deliberately excluding** race, ethnicity, and LMI/Majority-Minority neighborhood flags:

$$\widehat{\text{Spread}}_{i}^{\text{Credit}} = \hat{\alpha} + \hat{\beta}_{1}\ln(\text{Loan}_{i}) + \hat{\beta}_{2}\ln(\text{Inc}_{i}) + \hat{\beta}_{3}\text{DTI}_{i} + \hat{\beta}_{4}\mathbb{I}(\text{DTI}_{i} \ge 50\%) + \hat{\beta}_{5}\text{CLTV}_{i} + \sum_{p \in \{\text{FHA,VA,USDA}\}} \hat{\theta}_{p}\mathbb{I}(\text{Type}_{i}=p) + \hat{\mu}_{c(i)}$$

- **Plain-English reading:** $\ln(\text{Loan}_i)$ captures fixed closing costs scaling across smaller vs. larger loans; $\text{CLTV}_i$ and $\text{DTI}_i$ capture leverage and debt-burden pricing grids; $\mathbb{I}(\text{DTI}_i \ge 50\%)$ captures the discrete Automated Underwriting System (AUS) debt-to-income cutoff; $\text{Type}_i$ separates Conventional from FHA/VA/USDA insurance structures; and $\mu_{c(i)}$ holds county-level housing markets constant.

### 2. Stage II — Fundamentals-Adjusted Tract Excess Residuals (Spatial LISA Input)
Subtracting each loan's pure-credit benchmark from its actual spread isolates the unexplained residual averaged across each Census tract $t$:

$$\overline{e}_{t} = \frac{1}{n_{t}} \sum_{i \in t} \left(\text{Spread}_{i} - \widehat{\text{Spread}}_{i}^{\text{Credit}}\right)$$

- **Plain-English reading:** Mapping $\overline{e}_{t}$ via Anselin LISA tests whether neighborhoods cluster into unexplained high-cost "hotspots" beyond what loan size, leverage, and DTI explain—which unmasks all Top 11 initial West Michigan hotspots as manufactured-home chattel installment loans pooled inside HMDA (`Figure 6`).

### 3. Stage III — Nested Geographic Audit & Within-Lender (`LEI`) Sorting Decomposition
On clean real-property mortgages (`N = 16,638`), `LMI` (`<80%` Area MFI) and `MajMin` (`>=50%` minority population) enter strictly as **audit test flags**—first across the pooled market, then adding exact originating-lender fixed effects ($\eta_{\ell(i)}$ across all `305` `LEIs`) so borrowers are compared *inside the exact same institution*:

$$\text{Spread}_{i} = \alpha + \gamma_{1}\text{LMI}_{t(i)} + \gamma_{2}\text{MajMin}_{t(i)} + \mathbf{X}_{i}'\boldsymbol{\beta} + \mu_{c(i)} + \eta_{\ell(i)} + \varepsilon_{i}$$

Underwriting denials (`action_taken == 3` vs. `1`) are tested in parallel via tract-clustered Logit (`Spec B`) and high-dimensional `LEI` fixed-effects Linear Probability Models (`Spec C`):

$$\Pr(\text{Denied}_{i} = 1) = \Lambda\!\left(\alpha + \gamma_{1}\text{LMI}_{t(i)} + \gamma_{2}\text{MajMin}_{t(i)} + \mathbf{X}_{i}'\boldsymbol{\beta} + \mu_{c(i)}\right), \qquad \text{Denied}_{i} = \alpha + \gamma_{1}\text{LMI}_{t(i)} + \gamma_{2}\text{MajMin}_{t(i)} + \mathbf{X}_{i}'\boldsymbol{\beta} + \mu_{c(i)} + \eta_{\ell(i)} + u_{i}$$

- **Plain-English reading:** When $\gamma_1$ and $\gamma_2$ drop to statistical zero once $\eta_{\ell(i)}$ enters (`-1.5 bps` and `-2.2 bps`, both *n.s.*), any remaining neighborhood cost difference comes from **which lenders operate in which neighborhoods** (*sorting*), rather than a given lender marking up LMI or Majority-Minority tracts.

### 4. Stage IV — Channel Regulatory Asymmetry & Out-of-CRA (`"Neither"`-Tract) Counterfactuals
Finally, we test whether CRA-examined banks and non-CRA lenders price tract borders differently across all 7 lending channels $g \in \{1,\dots,7\}$, and then isolate the `77%` of applications *outside* CRA tracts (`"Neither"` tracts, `N = 13,170`) to test portable borrower-level traits $D_i$ (`Minority`, `<80% Area MFI`, `CLTV >= 95%`, `DTI >= 45%`) within each channel:

$$\text{Spread}_{i} = \sum_{g=1}^{7} \delta_{g}\!\left(\mathbb{I}(G_{\ell(i)}=g)\times \text{LMIMM}_{t(i)}\right) + \mathbf{X}_{i}'\boldsymbol{\beta} + \mu_{c(i)} + \eta_{\ell(i)} + \varepsilon_{i}$$

$$\text{Spread}_{i}\big|_{t(i)\in\text{Neither},\, G_{\ell(i)}=g} = \tau_{g} D_{i} + \mathbf{X}_{i}'\boldsymbol{\beta}_{g} + \mu_{c(i)} + \eta_{\ell(i)} + \varepsilon_{i}$$

### Worked Baseline vs. Tested Scenarios (`Table 4B` — Five Representative Purchase Examples)
The stylized examples below trace how the regression estimates translate onto five concrete Conventional 30-year purchase scenarios (benchmarking against a `$270,000` prime purchase at `~6.6%` prevailing rates; all spreads in basis points over weekly FFIEC APOR):

| Scenario | Borrower, Tract & Deal Profile | Pure-Credit Rate-Sheet Baseline (Eq. 1) | Channel Base & Regulatory / `<80% MFI` Shift | Unexplained Within-Lender Residual | Predicted APR-over-APOR Spread | Primary Mechanism Illustrated |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Loan 1 (Baseline)** | **Reference Buyer in `"Neither"` Tract:** `$270k` loan, `85%` CLTV, `38%` DTI, `>=80%` MFI, peer-mean lender (`0.0 bps`) | `+38.5 bps` | `0.0 bps` | `0.0 bps` | **`+38.5 bps`** | Pure observable rate-sheet benchmark before geography or channel sorting |
| **Loan 2a (Dual -> Retail Non-Bank)** | **Dual (`LMI + Maj-Min`) Tract Buyer at Retail Non-Bank:** `$185k` loan (fixed `~$4.2k` fees on smaller balance + higher LTV/DTI = `+27.3 bps` deal math) | `+65.8 bps` | `+15.0 bps` *(Retail Non-Bank base; `0.0` CRA shift)* | `0.0 bps` *(`-1.3 bps` n.s.)* | **`+80.8 bps`** | Reproduces raw `~+79.3 bps` Dual-tract average purely via deal math + high-cost channel sorting |
| **Loan 2b (Dual -> CRA Regional Bank)** | **Identical Dual-Tract Deal at Regional CRA Bank:** Same `$185k` Dual-tract profile originated at a Mid-Size Regional Bank | `+65.8 bps` | `-19.3 bps` *(`-10.3` bank base + `-9.0` in-house CRA discount)* | `0.0 bps` | **`+46.5 bps`** | Depository base rate + place-gated CRA compression saves **`~34 bps`** (`~$4.8k–$5.5k` over 10 yrs) vs. Loan 2a |
| **Loan 3a (`"Neither"` -> Retail Non-Bank)** | **Minority `<80% MFI` Buyer in `"Neither"` Tract at Retail Non-Bank:** `$235k` loan, `95%` CLTV, `43%` DTI (`+27.3 bps` deal math) | `+65.8 bps` | `-4.4 bps` *(`-19.4` portable `<80% MFI` waiver + `+15.0` Retail base)* | `+6.0 bps` *(unadjusted; `FDR q = 0.15`)* | **`+61.4 bps`** *(`+67.4` w/ residual)* | Place-gated bank CRA turns off; portable `<80% MFI` credit holds, leaving `+15.0 bps` channel sorting (+ `+6.0 bps` residual for FICO/points exploration) |
| **Loan 3b (`"Neither"` -> DTC FinTech)** | **Identical `"Neither"`-Tract Buyer at Algorithmic FinTech:** Same `$235k`, `95%` CLTV, `<80% MFI` profile at DTC FinTech | `+65.8 bps` | `-8.2 bps` *(`-10.2` portable `<80% MFI` waiver + `+2.0` FinTech base)* | `0.0 bps` *(`+2.6 bps` n.s.)* | **`+57.6 bps`** | Standardized algorithmic pricing avoids Retail Non-Bank sorting premium *(and drops further at `-10.3` to `-15.4 bps` local depositories)* |

---

## Reproducible Four-Notebook Architecture

Start with `00` for a self-contained executive walkthrough, or run `01` through `03` sequentially to reproduce the full data-to-map pipeline from raw filings. Relative repository paths (`processed/`, `data/processed/`) resolve automatically in local clones and fall back to Google Drive when executed in Google Colab.

| Stage | Notebook | Scope & Analytical Role | Primary Outputs |
| :---: | :--- | :--- | :--- |
| **00** | `00_executive_summary_west_michigan_housing.ipynb` | **Executive Walkthrough & Multiplicity Summary:** Synthesizes two-stage sample hygiene, the 4-panel pricing and approval decomposition, 7-channel pricing & Benjamini–Hochberg FDR / Holm–Bonferroni checks, the 5-loan stylized rate-sheet decomposition, and spatial chattel hotspot diagnostics. | Executive tables (`Table 4B`), summary figures, and inline multiplicity diagnostics |
| **01** | `01_data_prep_west_michigan_housing.ipynb` | **Data Ingestion & Multi-Source Fusion:** Filters 2025 Michigan HMDA LAR (`78,788` regional filings), pulls 2020–2024 Census ACS (`B15003`, `B19013`, `B03002`, `DP03`) & FFIEC MFI ratios, caches TIGER/Line geometries, and resolves all `305` active LEIs + parent Bank Holding Companies via GLEIF. | `west_mi_2025_master.parquet`, `west_mi_tract_demographics_master.csv`, `west_mi_tract_education_detailed.csv`, `lei_institution_names.csv` |
| **02** | `02_analysis_west_michigan_housing.ipynb` | **Two-Stage Econometrics, Multiplicity Audit & Institutional Pricing:** Executes Stage 1 (`N = 21,972` decided / `17,916` priced) -> Stage 2 (`N = 16,638` real-property) chattel & decimal-error hygiene, tract-clustered OLS/Logit/LEI-FE models, 7-channel & BHC pricing decompositions (`CELL 4C`), `"Neither"`-tract counterfactuals (`N = 13,170`), and 95% CI / FDR contrast checks (`CELL 4H`). | **Tables 1–4 & 4B**, **Figures 1–5 & 7** (300-DPI PNGs), companion charts + summary CSVs |
| **03** | `03_map_analysis_west_michigan_housing.ipynb` | **Spatial Knowledge Graph, Anselin LISA & Interactive Maps:** Computes Queen-contiguity Global/Local Moran's *I* (`esda`/`libpysal`), NetworkX `Tract–LEI–Outcome` hotspot centrality, static spatial diagnostics, and standalone Plotly MapLibre HTML explorers. | **Figure 6**, **Table 5**, `west_mi_2025_interactive_choropleth.html`, `west_mi_2025_bank_lender_applications_map.html` |

> **Important — Viewing Interactive Maps & Notebook Outputs (Run Code to Render):**  
> Inline Plotly MapLibre cell outputs in **`03_map_analysis_west_michigan_housing.ipynb`** are intentionally cleared prior to committing to GitHub because (1) embedded 409-tract GeoJSON geometries and multi-channel application coordinates exceed GitHub's notebook API payload limits, and (2)
