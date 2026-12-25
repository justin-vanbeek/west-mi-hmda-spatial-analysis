# Spatial Pricing & Seven-Channel Origination Source Sorting in 2025 West Michigan Mortgage Lending

Empirical spatial econometric and institutional-channel analysis of **2025 FFIEC Home Mortgage Disclosure Act (HMDA)** filings across **10 West Michigan counties** (*Allegan, Barry, Ionia, Kalamazoo, Kent, Montcalm, Muskegon, Newaygo, Oceana, and Ottawa*).

## Quick Links: Whitepaper & Live Interactive MapLibre Suite

- 📄 **Full Whitepaper (PDF):** [`West_Michigan_2025_HMDA_Mortgage_Pricing_Whitepaper.pdf`](West_Michigan_2025_HMDA_Mortgage_Pricing_Whitepaper.pdf)
- 🗺️ **Map 1 — Regional Geography, LISA Hotspots & Chattel Overlay:** [Open Live Map](https://justin-vanbeek.github.io/west-mi-hmda-spatial-analysis/maps/west_mi_2025_interactive_choropleth.html) | [Source HTML](maps/west_mi_2025_interactive_choropleth.html)
- 🗺️ **Map 2 — Tract Application & Origination Counts:** [Open Live Map](https://justin-vanbeek.github.io/west-mi-hmda-spatial-analysis/maps/west_mi_2025_bank_lender_applications_map.html) | [Source HTML](maps/west_mi_2025_bank_lender_applications_map.html)
- 🗺️ **Map 3 — 7-Channel & Originator APOR Spread Explorer:** [Open Live Map](https://justin-vanbeek.github.io/west-mi-hmda-spatial-analysis/maps/west_mi_2025_channel_originator_apor_map.html) | [Source HTML](maps/west_mi_2025_channel_originator_apor_map.html)

> **Spatial Privacy & Coordinate Note (Tract-Bounded Dry-Land Jittering):** Under Regulation C (`12 CFR § 1003.6`), public HMDA filings redact property street addresses and report geography at the 11-digit Census tract (`GEOID`) level. To prevent overlapping markers from stacking on a single tract centroid while preserving loan-level hover diagnostics, Maps 2 and 3 place each filing via deterministic seeded sampling inside its reported Census tract polygon (after masking Great Lakes `9900` tracts and Census TIGER/Line inland water bodies). Coordinates represent **tract-level density and pricing mix**—not specific parcels, residential lots, or borrower street addresses at high zoom.

## 1. Data Funnel & Sample Architecture

| Pipeline Stage | Filter / Methodological Scope | Filings / Loans | Active LEIs | Mean APR Spread |
| :--- | :--- | :---: | :---: | :---: |
| **Regional HMDA Universe** | All 2025 LAR filings across 10 West Michigan counties | 78,788 | 432 | — |
| **Stage 1 Priced Purchases** | First-lien, principal-residence home-purchase originations (`action_taken = 1`) with reported `rate_spread` across `416` land-only Census tracts (`409` LISA-evaluated tracts with `>= 5` priced loans; `9900` Great Lakes offshore water tracts excluded) | 17,916 | 306 | +43.7 bps *(includes chattel)* |
| **Gate-1 Chattel & Hygiene Screen** | Isolates **11 Tier 8 Manufactured-Home / Chattel Specialists** (e.g., *21st Mortgage*, *Triad*, *Vanderbilt*) and HMDA decimal/unit outliers prior to real-property pricing regressions; backfills missing bank CLTVs from `loan_amount / property_value` (*JPMorgan Chase*, *PNC*) | −1,281 | −11 | — |
| **Stage 2 Real-Property Sample** | **Canonical real-property purchase sample (`stage2_clean_real_property_2025.csv`)** | **16,635** | **295** | **23.9 bps** |

## 2. Deterministic 5-Gate Institutional Taxonomy & Dual-Channel Intake Split

`channel_taxonomy_engine.py` classifies all 432 filing LEIs via FFIEC/NIC/NCUA charter records, GLEIF ultimate-parent consolidation (collapsing multi-charter financial institutions under their parent holding company and reviewing similarly named institutions—such as *Citizens*, *Peoples*, *First National*, etc.—by exact LEI to prevent cross-entity conflation), and loan-level `submission_of_application` broker/TPO intake flags:

| Tier | Institutional Channel | Modal Loans (`entity_tier_id`) | Modal Share | Loan-Intake Count (`orig_tier_id`) | Net Intake Shift | Peer-Adjusted Spread vs. Controls |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | **Money-Center & Super-Regional Banks (`>=$100B`)** | 1,237 | 7.4% | 1,237 | `0` | `-8.5 bps` (`-6.7 bps` within-LEI CRA diff.) |
| **2** | **Mid-Size Regional Banks (`$10B–$100B`)** | 578 | 3.5% | 578 | `0` | `-11.4 bps` (`-18.1 bps` in LMI/Maj-Min) |
| **3** | **Local & Community Banks (`<$10B`)** | 1,750 | 10.5% | 1,750 | `0` | `+9.1 bps` (`-12.6 bps` within-LEI CRA discount) |
| **4** | **Credit Unions (Member Portfolio)** | 5,610 | 33.7% | 5,610 | `0` | `-15.5 bps` (Deepest regional discount) |
| **5** | **Direct-to-Consumer FinTechs (Online Algorithmic)** | 748 | 4.5% | 510 | `-238` *(Rocket TPO -> Ch.6)* | `+2.9 bps` modal (`+6.7 bps` direct-only) |
| **6** | **Wholesale / Broker Platforms (`UWM` / TPO)** | 1,492 | 9.0% | 1,816 | `+324` *(+351 TPO in, -27 direct out)* | `+11.6 bps` modal (`+10.1 bps` intake) |
| **7** | **Traditional Distributed-Retail Non-Banks** | 5,220 | 31.4% | 5,134 | `-86` *(-113 TPO out, +27 direct in)* | `+13.1 bps` modal (`+12.9 bps` intake) |
| **Total** | **Stage 2 Clean Real-Property Sample (`295` LEIs)** | **16,635** | **100.0%** | **16,635** | **`0` (Zero-Sum)** | **`0.0 bps` Centered (`23.9 bps` Raw Mean)** |
| *(8)* | *Manufactured-Home / Chattel (`11` LEIs, Stage 1 LISA)* | *Excluded* | — | *Excluded* | — | *`+456.3 bps` raw chattel regime (`99.6%` HPML)* |

*Note on Dual-Channel Hybrid Originators:* `324` Stage 2 loans submitted through third-party mortgage brokers (`submission_of_application = 2`) were funded by hybrid retail/FinTech LEIs (such as *Rocket Pro TPO* and *NewRez* wholesale divisions), shifting Channel 6 from `1,492` (`9.0%`) on an entity-modal basis to `1,816` (`10.9%`) on a loan-intake basis.

## 3. Core Econometric & Spatial Findings

1. **Place-Based CRA Asymmetry & Cross-Channel Sorting (`5-Panel Series, N = 16,635`):**
   - **Overall Market (`Panel A`):** Objective loan and borrower underwriting controls (`log_loan_amount`, `log_income`, `CLTV`, `DTI`, `50% AUS cliff`, `FHA/VA/USDA`, and county fixed effects) reduce raw Black–White (`+13.5 bps`) and Hispanic–White (`+13.0 bps`) spread differences to `+2.2 bps` and `+5.3 bps`.
   - **Inside CRA-Targeted Tracts (`Panels B & D`) vs. Outside (`Panel E`, `'Neither'` Tracts, `N = 13,168`):** Inside LMI-Only (`0.0 bps`) and Dual LMI & Majority-Minority (`-6.7 bps`, `61.4%` bank and credit-union capture) tracts, Black pricing gaps disappear. Outside designated neighborhoods in `'Neither'` tracts—where place-based CRA tract credit turns off—Black chartered-bank share falls from `28.5%` to `17.8%`, non-bank share rises to `50.9%` (vs. `38.7%` for `>=80% MFI` Non-Hispanic White buyers at `+1.0 bps` parity), and a `+7.6 bps` gap reappears.
   - **Within-Lender Collapse (`LEI FE`):** Adding institution fixed effects (`C(lei)`) collapses post-fundamentals Hispanic/Latino residuals from `+5.3` to `+1.8 bps` regionally, `+9.9` to `+1.8 bps` in Dual tracts, and `+6.0` to `+2.6 bps` in `'Neither'` tracts, demonstrating cross-channel sorting between deposit-funded banks/credit unions and higher-spread broker/retail non-banks.
2. **Manufactured-Home Chattel Drives Macro Spatial Hotspots (`Stage 1 LISA`):** Across the `409` evaluated land tracts, excess rate spread exhibits strong spatial clustering (Global Moran's $I = 0.1778$, $z = 6.72$, $p = 0.001$), with `13` High-High hotspots aligning with manufactured-home communities and Tier 8 chattel lending rather than conventional neighborhood redlining. Real-estate-titled manufactured homes inside Stage 2 (`n = 433`) carry a `+18.8 bps` collateral premium, and restricting Stage 2 to site-built-only homes (`N = 16,202`) leaves all seven channel differentials intact.

## 4. Repository Pipeline & Three-Map Interactive Suite

- `00_executive_summary_west_michigan_housing.ipynb` — Executive summary, pipeline architecture, and artifact integrity checks.
- `01_data_prep_west_michigan_housing.ipynb` — HMDA LAR ingestion, FFIEC/ACS demographic joins, and land-only tract filtering.
- `channel_taxonomy_engine.py` — Deterministic 5-gate institutional scorecard and Stage 2 real-property export engine.
- `02_analysis_west_michigan_housing.ipynb` — Staged OLS / `LEI FE` models, 5-panel location progression, 7-channel BHC leaderboard, dual-channel intake split, and tail-bar audit (*AFR* FHA/USDA MIP & *Arbor Financial CU* Kalamazoo portfolio discount).
- `03_map_analysis_west_michigan_housing.ipynb` — Builds `tract_7channel_maplibre_layer_2025.csv` and three symmetrical MapLibre HTML explorers:
  1. **`west_mi_2025_interactive_choropleth.html`** — 8-layer tract geography, LISA spread hotspots, and manufactured-home/chattel overlays.
  2. **`west_mi_2025_bank_lender_applications_map.html`** — Tract application and origination counts with dark-rimmed disposition dots.
  3. **`west_mi_2025_channel_originator_apor_map.html`** — Unshaded 7-channel and originator APOR pricing explorer with per-loan contract note rates, APR spreads over APOR, underwriting-expected spreads, net excess spreads, intake mode, and HPML status.


## Replication Notes: Landmines to Avoid if Replicating Internally

Replicating regional mortgage pricing and spatial econometric models directly from public FFIEC/CFPB HMDA files surfaces several data-hygiene and specification traps that materially distort naive regressions:

1. **Unscaled 100x Decimal `rate_spread` Filing Errors (`interest_rate` Cross-Check Required):**
   FFIEC instructions require `rate_spread` in percentage points (`3.80` = `380 bps`), not decimal proportions (`0.038`). In the 2025 West Michigan release, a state-licensed FinTech chattel lender (Zippy Loans, LLC; `n = 66` complete-data originations) reported a mean `rate_spread` of `0.038` on loans carrying `9.48%` mean contract note rates in a `~6.6%` APOR market. Because `+0.038 pp` (`+3.8 bps`) falls inside prime conforming mortgage ranges, it passed federal syntactic edit checks and masquerades in uncleaned summaries as the lowest-cost lender in the region. Always audit `rate_spread` against `interest_rate - APOR` by LEI before modeling.

2. **Personal-Property Chattel Masquerading as Geographic "Redlining" (Gate 1 vs. Gate 2 Precedence):**
   HMDA pools UCC Article 9 personal-property manufactured-home installment loans (`+456.3 bps` mean spread, `99.6%` HPML, `$65k` median loan) with real-estate mortgages, while partially exempt community depositories report `Exempt` on `manufactured_home_secured_property_type`. Without quarantining chattel-specialist LEIs (Tier 8: `11` LEIs, `n = 748` loans), rural/suburban manufactured-home parks dominate all `11` top Stage 1 Anselin LISA "excess-spread hotspots" and steepen the `log(loan_amount)` slope from `-40.0 bps` to `-170.8 bps` (artificially flipping `is_LMI` to `-12.1 bps` in pooled OLS). Note that `channel_taxonomy_engine.py` evaluates Gate 1 (Chattel Quarantine, including the `<$90k` regional median-loan cutoff) ahead of Gate 2 (Depository Charter), sweeping `3` low-dollar out-of-footprint depository loans into Tier 8 (`16,635` vs. `16,638`).

3. **Money-Center Bank `CLTV` Backfill (`loan_amount / property_value`):**
   Several large chartered banks (including JPMorgan Chase, `n = 194`, and PNC Bank, `n = 77`) leave `combined_loan_to_value_ratio` blank or `Exempt` on purchase originations where numeric `loan_amount` and `property_value` are fully populated. Dropping missing `CLTV` rows naively purges ~270 prime super-regional bank loans; backfilling `100 * (loan_amount / property_value)` (bounded to `[1, 200]`) preserves representative Tier 1 depository volume.

4. **Fixed Closing-Cost Amortization & Portable vs. Place-Gated Discounts:**
   HMDA `rate_spread` reflects all-in APR rather than note rate alone, so amortizing `$4,201` in median fixed closing costs over smaller starter principals mechanically inflates APR (`ln(loan_amount)` must be controlled). Separately, borrower `<80% Area MFI` must be modeled alongside tract LMI flags to avoid ecological fallacy: GSE *HomeReady*/*Home Possible* LLPA waivers and CRA Borrower-Distribution scoring travel into non-CRA "Neither" tracts (`-10.2` to `-33.9 bps`), whereas place-gated CRA/SPCP bank discounts (`-7` to `-19 bps`) shut off at the tract boundary.

5. **GLEIF Parent Consolidation vs. Homonym Charters & Hybrid Wholesale Desks:**
   Multi-charter banks must be consolidated to ultimate parent BHCs via GLEIF API relationships for supervisory asset-tiering (`>=$100B`, `$10B-$100B`, `<$10B`), while keying strictly on 20-character `lei` strings so similarly named independent charters (*Citizens*, *Peoples*, *First National*) are never merged by name. In addition, modal entity classification (`entity_tier_id`) should be paired with loan-level `submission_of_application == 2` checks, which uncover `324` net broker-originated loans routed through wholesale desks of hybrid Retail/FinTech IMBs (`-8.0 bps` within-LEI wholesale discount, `p = 0.028` across `n = 716` hybrid loans).

6. **Target Leakage in Denial Models, Incidental Parameters & `Race Not Available` Selection:**
   Post-decision pricing fields (`rate_spread`, `total_loan_costs`, `hoepa_status`) exist only on originated/approved loans and cause severe target leakage if included in denial models. For binary `is_hpml` and `is_denied` outcomes across `295–306` LEIs, pair Spec B Logit with a Spec C fixed-effects Linear Probability Model (LPM) and tract-clustered (`GEOID`) SEs so smaller single-outcome lenders are not dropped via logit separation. Keep `Race Not Available` (`n = 3,216` decided apps; `36.50%` denial; `+79.6 bps` spread, concentrated in online intake) as an explicit category rather than folding it into the reference group.

7. **Regulation C Address Redaction & GitHub Map Deployment:**
   Public HMDA redacts street addresses to 11-digit Census tracts (`12 CFR 1003.6`). Point-level MapLibre layers (`maps/*.html`) subtract Great Lakes water tracts (`9900xx`) and TIGER/Line inland lakes before applying fixed-seed dry-land jitter within each filing's reported tract—depicting tract-level density rather than parcel addresses. Strip inline Plotly HTML outputs from `03_map_analysis_west_michigan_housing.ipynb` before committing so `.ipynb` files stay lightweight (~125 KB), and push the standalone `maps/*.html` artifacts (34–78 MB) via Git CLI with `.nojekyll` at the repo root.
