# Spatial Pricing Disparities & Seven-Channel Institutional Sorting in 2025 West Michigan Mortgage Lending

Empirical spatial econometric and institutional-channel analysis of **2025 FFIEC Home Mortgage Disclosure Act (HMDA)** filings across **10 West Michigan counties** (*Allegan, Barry, Ionia, Kalamazoo, Kent, Montcalm, Muskegon, Newaygo, Ottawa, and Van Buren*).

## 1. Data Funnel & Sample Architecture

| Pipeline Stage | Filter / Methodological Scope | Filings / Loans | Active LEIs | Mean APR Spread |
| :--- | :--- | :---: | :---: | :---: |
| **Regional HMDA Universe** | All 2025 LAR filings across 10 West Michigan counties | 78,788 | 432 | — |
| **Stage 1 Priced Purchases** | First-lien, principal-residence home-purchase originations (`action_taken = 1`) with reported `rate_spread` across `416` land-only Census tracts (`409` LISA-evaluated tracts with `>= 5` priced loans; `9900` Great Lakes offshore water tracts excluded) | 17,916 | 306 | ~41.6 bps *(includes chattel)* |
| **Gate-1 Chattel & Hygiene Screen** | Isolates **11 Tier 8 Manufactured-Home / Chattel Specialists** (e.g., *21st Mortgage*, *Triad*, *Vanderbilt*) and HMDA decimal/unit outliers prior to real-property pricing regressions; backfills missing bank CLTVs from `loan_amount / property_value` (*JPMorgan Chase*, *PNC*) | −1,281 | −11 | — |
| **Stage 2 Real-Property Sample** | **Canonical real-property purchase sample (`stage2_clean_real_property_2025.csv`)** | **16,635** | **295** | **23.9 bps** |

## 2. Deterministic 5-Gate Institutional Taxonomy & Dual-Channel Intake Split

`channel_taxonomy_engine.py` classifies all 432 filing LEIs via FFIEC/NIC/NCUA charter records, GLEIF ultimate-parent BHC consolidation (e.g., rolling *Macatawa Bank* and sister charters into *Wintrust Financial Corp.*, while disambiguating East Lansing's *First National Bank of America* from *Bank of America* by LEI), and loan-level `submission_of_application` broker/TPO intake flags:

| Tier | Institutional Channel | Stage 2 Loans (`entity_tier_id`) | Share | Loan-Intake Count (`orig_tier_id`) | Pricing Regime vs. Controls |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1** | **Money-Center & Super-Regional Banks (`>=$100B`)** | 1,237 | 7.4% | 1,237 | Net Discount (`~ -8.5 to -11.4 bps`) |
| **2** | **Mid-Size Regional Banks (`$10B–$100B`)** | 578 | 3.5% | 578 | Net Discount (`~ -8.5 to -11.4 bps`) |
| **3** | **Local & Community Banks (`<$10B`)** | 1,750 | 10.5% | 1,750 | Net Discount (`~ -8.5 to -11.4 bps`) |
| **4** | **Credit Unions (Member Portfolio)** | 5,610 | 33.7% | 5,610 | Deepest Discount (`~ -15.5 bps`) |
| **5** | **Direct-to-Consumer FinTechs (Online Algorithmic)** | 748 | 4.5% | ~690 | Near-Benchmark / Mild Positive |
| **6** | **Wholesale / Broker Platforms (`UWM` / TPO)** | 1,492 | 9.0% | **1,816** *(+324 hybrid TPO)* | Positive Premium (`~ +10.1 to +11.6 bps`) |
| **7** | **Traditional Distributed-Retail Non-Banks** | 5,220 | 31.4% | ~4,954 | Positive Premium (`~ +13.1 bps`) |
| *(8)* | *Manufactured-Home / Chattel Specialists (Stage 1 LISA only)* | *Excluded* | — | *Excluded* | *Chattel APR regime (`+210 to +450 bps`)* |

*Note on Dual-Channel Hybrid Originators:* `324` Stage 2 loans submitted through third-party mortgage brokers (`submission_of_application = 2`) were funded by hybrid retail/FinTech LEIs (such as *Rocket Pro TPO* and *NewRez* wholesale divisions), shifting Channel 6 from `1,492` (`9.0%`) on an entity-modal basis to `1,816` (`10.9%`) on a loan-intake basis.

## 3. Core Econometric & Spatial Findings


1. **Place-Based CRA Asymmetry & Cross-Channel Sorting (`5-Panel Series, N = 16,635`):**
   * **Overall Market (`Panel A`):** Objective loan and borrower underwriting controls (`log_loan_amount`, `log_income`, `CLTV`, `DTI`, `50% AUS cliff`, `FHA/VA/USDA`, and county fixed effects) reduce raw Black–White (`+13.5 bps`) and Hispanic–White (`+13.0 bps`) spread differences to `+2.2 bps` and `+5.3 bps`.
   * **Inside CRA-Targeted Tracts (`Panels B & D`) vs. Outside (`Panel E`, `'Neither'` Tracts, `N = 13,168`):** Inside LMI-Only (`0.0 bps`) and Dual LMI & Majority-Minority (`-6.7 bps`, `61.4%` bank and credit-union capture) tracts, Black pricing gaps disappear. Outside designated neighborhoods in `'Neither'` tracts—where place-based CRA tract credit turns off—Black chartered-bank share falls from `28.5%` to `17.8%`, non-bank share rises to `50.9%` (vs. `38.7%` for `>=80% MFI` Non-Hispanic White buyers at `+1.0 bps` parity), and a `+7.6 bps` gap reappears.
   * **Within-Lender Collapse (`LEI FE`):** Adding institution fixed effects (`C(lei)`) collapses post-fundamentals Hispanic/Latino residuals from `+5.3` to `+1.8 bps` regionally, `+9.9` to `+1.8 bps` in Dual tracts, and `+6.0` to `+2.6 bps` in `'Neither'` tracts, demonstrating cross-channel sorting between deposit-funded banks/credit unions and higher-spread broker/retail non-banks.
2. **Manufactured-Home Chattel Drives Macro Spatial Hotspots (`Stage 1 LISA`):** Across the `409` evaluated land tracts, excess rate spread exhibits strong spatial clustering (Global Moran's $I = 0.1778$, $Z = 6.15$, $p = 0.001$), with `13` High-High hotspots aligning with manufactured-home communities and Tier 8 chattel lending rather than conventional neighborhood redlining. Real-estate-titled manufactured homes inside Stage 2 (`n = 433`) carry a `+18.82 bps` collateral premium, and restricting Stage 2 to site-built-only homes (`N = 16,202`) leaves all seven channel differentials intact.

## 4. Repository Pipeline & Three-Map Interactive Suite

* `00_pipeline_overview_west_michigan_housing.ipynb` — Pipeline architecture and artifact integrity checks.
* `01_data_prep_west_michigan_housing.ipynb` — HMDA LAR ingestion, FFIEC/ACS demographic joins, and land-only tract filtering.
* `channel_taxonomy_engine.py` — Deterministic 5-gate institutional scorecard and Stage 2 real-property export engine.
* `02_analysis_west_michigan_housing.ipynb` — Staged OLS / `LEI FE` models, 5-panel location progression, 7-channel BHC leaderboard, dual-channel intake split, and tail-bar audit (*AFR* FHA/USDA MIP & *Arbor Financial CU* Kalamazoo portfolio discount).
* `03_map_analysis_west_michigan_housing.ipynb` — Builds `tract_7channel_maplibre_layer_2025.csv` and three symmetrical MapLibre HTML explorers:
  1. **`west_mi_2025_interactive_choropleth.html`** — 8-layer tract geography, LISA spread hotspots, and manufactured-home/chattel overlays.
  2. **`west_mi_2025_bank_lender_applications_map.html`** — Tract application and origination counts with dark-rimmed disposition dots.
  3. **`west_mi_2025_channel_originator_apor_map.html`** — Unshaded 7-channel and originator APOR pricing explorer with per-loan contract note rates, APR spreads over APOR, underwriting-expected spreads, net excess spreads, intake mode, and HPML status.
