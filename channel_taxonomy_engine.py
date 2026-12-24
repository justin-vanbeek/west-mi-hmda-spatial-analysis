"""
Centralized 5-Gate Channel Scoring Engine & Extensible LEI Taxonomy (2025 West Michigan HMDA).
Aligned with `OUT_DIR = /content/drive/MyDrive/processed` and local GitHub `processed/`.
"""
from pathlib import Path
import re
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

ACTIVE_TAXONOMY_MODE = "canonical_7_entity"  # "canonical_7_entity" | "canonical_7_orig" | "extended_edge_v2"

TPO_MAJORITY_CUTOFF = 0.50
TPO_HYBRID_LOW      = 0.20
TPO_HYBRID_HIGH     = 0.80
CHATTEL_MEDIAN_K    = 90.0

TIER_CATALOG = {
    1:  "1. Money-Center & Super-Regional Chartered Banks (>=$100B)",
    2:  "2. Mid-Size Regional Chartered Banks ($10–100B)",
    3:  "3. Local & Community Chartered Banks (<$10B)",
    4:  "4. Credit Unions (Member Portfolio)",
    5:  "5. Direct-to-Consumer FinTechs (Online Algorithmic)",
    6:  "6. Wholesale / Broker Platforms (UWM Model)",
    7:  "7. Traditional Retail Non-Banks",
    8:  "8. Manufactured Housing & Chattel Specialists",
    9:  "9. Hybrid Multi-Channel IMBs (Dual Wholesale TPO & Direct Desks)",
    10: "10. Hybrid Digital-Branch FinTechs (Online Algorithmic + Local LOs)",
    11: "11. Homebuilder-Captive Mortgage Subsidiaries (Builder Rate Buydowns)",
}

EDGE_PROMOTION_RULES = {
    "HYBRID_TPO_DIRECT_IMB": 9,
    "HYBRID_FINTECH_BRANCH": 10,
    "BUILDER_CAPTIVE_IMB":   11,
}

PURE_FINTECH_PATTERNS    = ("rocket", "quicken", "zillow", "better mortgage", "sofi", "amerisave")
HYBRID_FINTECH_PATTERNS  = ("guaranteed rate", "loandepot", "loan depot")
FALLBACK_TPO_PATTERNS    = ("united wholesale", "uwm", "canopy", "newrez", "pennymac")
BUILDER_CAPTIVE_PATTERNS = (
    "dhi mortgage", "lennar mortgage", "eagle home mortgage", "pulte mortgage",
    "nvr mortgage", "meritage", "kbhs home loans", "m/i financial", "allen edwin",
)
ADVISOR_DTC_PATTERNS = ("mortgage research", "veterans united")
MH_CHATTEL_KEYWORDS  = (
    "21ST", "TRIAD", "VANDERBILT", "CASCADE", "TAMMAC",
    "ZIPPY", "GREENSTATE", "CREDIT HUMAN", "CIS FINANCIAL", "COUNTRYPLACE",
)

WINTRUST_BHC_RX = re.compile(
    r"wintrust|barrington\s+bank|macatawa|lake\s+forest\s+bank|hinsdale\s+bank|"
    r"northbrook\s+bank|libertyville\s+bank|beverly\s+bank|\btown\s+bank\b|"
    r"old\s+plank\s+trail|schaumburg\s+bank|state\s+bank\s+of\s+the\s+lakes|"
    r"crystal\s+lake\s+bank|st\.?\s*charles\s+bank|village\s+bank\s*(?:&|and)\s*trust",
    re.I,
)
BANK_CHARTER_RX = re.compile(r"\bbank\b|\bsavings\b|\bf\.?s\.?b\.?\b|\btrust\s+company\b", re.I)


def resolve_data_dir(g_dict: dict | None = None) -> Path:
    g = g_dict or {}
    for key in ("OUT_DIR", "DATA_DIR", "PROCESSED_DIR", "PROC_DIR"):
        if key in g and g[key]:
            return Path(g[key])
    for cand in (
        Path("/content/drive/MyDrive/processed"),
        Path("processed"),
        Path("/content/drive/MyDrive/Colab Notebooks/processed"),
    ):
        if cand.exists():
            return cand
    if Path("/content/drive/MyDrive").exists():
        return Path("/content/drive/MyDrive/processed")
    return Path("processed")


def get_lei_col(df: pd.DataFrame) -> str | None:
    return next((c for c in df.columns if str(c).lower() == "lei"), None)


def load_cached_lei_maps(data_dir: Path | str | None = None, g_dict: dict | None = None) -> tuple[dict, dict]:
    ddir = Path(data_dir) if data_dir is not None else resolve_data_dir(g_dict)
    g = g_dict or {}
    lei_map = dict(g.get("lei_lookup") or g.get("lei_map") or {})
    if not lei_map and (ddir / "lei_institution_names.csv").exists():
        dln = pd.read_csv(ddir / "lei_institution_names.csv", dtype=str)
        nc = [c for c in dln.columns if c.lower() != "lei"][0]
        lei_map = dict(zip(dln["lei"].str.strip(), dln[nc]))

    gleif_map = dict(g.get("gleif_parent_lookup") or g.get("gleif_parent_map") or {})
    if not gleif_map and (ddir / "lei_ultimate_parents_cached.csv").exists():
        dlp = pd.read_csv(ddir / "lei_ultimate_parents_cached.csv", dtype=str).dropna()
        gleif_map = dict(zip(dlp["lei"].str.strip(), dlp["ultimate_parent_name"]))
    return lei_map, gleif_map


def clean_institution_display_name(raw_name: str) -> str:
    s = re.sub(
        r",?\s*\b(National Association|N\.?A\.?|S\.?S\.?B\.?|F\.?S\.?B\.?|L\.?L\.?C\.?|L\.?P\.?|Limited Partnership|Inc\.?|Incorporated|Corporation|Corp\.?)\s*$",
        "", str(raw_name).strip(), flags=re.I,
    )
    s = re.sub(r"\.com\b", "", s, flags=re.I)
    s = re.sub(r"\s+Company\s*$", "", s, flags=re.I).strip(" ,.")
    out = s.title()
    for k_old, k_new in {
        "Jpmorgan": "JPMorgan", "Pnc ": "PNC ", "Usaa ": "USAA ", "Mrc": "MRC",
        "Uwm": "UWM", "Choiceone": "ChoiceOne", "Pennymac": "PennyMac",
        "Newrez": "NewRez", "Loandepot": "loanDepot", "Cibc": "CIBC", "Bmo ": "BMO ",
        "Dhi ": "DHI ", "Nvr ": "NVR ", "Cmg ": "CMG ", " Bank Of ": " Bank of ",
    }.items():
        out = out.replace(k_old, k_new)
    return out


def _stage2_candidate_mask(df: pd.DataFrame) -> pd.Series:
    """Identifies 1st-lien closed-end non-commercial home-purchase priced originations inside full HMDA frames."""
    if len(df) <= 25000:
        return pd.Series(True, index=df.index)
    m = pd.Series(True, index=df.index)
    if "action_taken" in df.columns:
        m &= (pd.to_numeric(df["action_taken"], errors="coerce") == 1)
    if "loan_purpose" in df.columns:
        m &= (pd.to_numeric(df["loan_purpose"], errors="coerce") == 1)
    if "lien_status" in df.columns:
        m &= (pd.to_numeric(df["lien_status"], errors="coerce") == 1)
    if "business_or_commercial_purpose" in df.columns:
        m &= (pd.to_numeric(df["business_or_commercial_purpose"], errors="coerce") != 1)
    if "open_end_line_of_credit" in df.columns:
        m &= (pd.to_numeric(df["open_end_line_of_credit"], errors="coerce") != 1)
    if "reverse_mortgage" in df.columns:
        m &= (pd.to_numeric(df["reverse_mortgage"], errors="coerce") != 1)
    rs_c = next((c for c in ["rate_spread", "rate_spread_bps", "spread_bps"] if c in df.columns), None)
    if rs_c:
        m &= pd.to_numeric(df[rs_c], errors="coerce").notna()
    return m if m.sum() >= 5000 else pd.Series(True, index=df.index)


def apply_scorecard_to_df(
    target_df: pd.DataFrame,
    lei_sc: pd.DataFrame,
    active_mode: str = ACTIVE_TAXONOMY_MODE,
) -> pd.DataFrame:
    """Merges LEI 5-gate scorecard onto any loan DataFrame and builds loan-level `orig_tier_id` & `channel_score_trace`."""
    df = target_df.copy()
    lei_col = get_lei_col(df)
    if lei_col is None:
        raise KeyError("Target DataFrame has no `lei` column.")
    df["lei"] = df[lei_col].astype(str).str.strip()

    ag_col = next((c for c in ["agency_code", "agency"] if c in df.columns), None)
    ag_map = dict(zip(lei_sc["lei"].astype(str), lei_sc["agency_code"].astype(str))) if "agency_code" in lei_sc.columns else {}
    if ag_col:
        df["_ag_str"] = df[ag_col].astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
    else:
        df["_ag_str"] = df["lei"].map(lambda x: ag_map.get(x, "NA"))

    if "submission_of_application" in df.columns:
        sub_v = pd.to_numeric(df["submission_of_application"], errors="coerce")
        df["gate3_loan_tpo_code"] = np.where(sub_v == 2, 2, np.where(sub_v == 1, 1, 0))
        df["is_broker_submitted"] = np.where(sub_v == 2, 1.0, np.where(sub_v == 1, 0.0, np.nan))
    elif "gate3_loan_tpo_code" not in df.columns:
        df["gate3_loan_tpo_code"] = 0
        df["is_broker_submitted"] = np.nan

    cm_v = pd.to_numeric(df["construction_method"], errors="coerce") if "construction_method" in df.columns else pd.Series(1, index=df.index)
    mh_sec_v = (
        pd.to_numeric(df["manufactured_home_secured_property_type"], errors="coerce")
        if "manufactured_home_secured_property_type" in df.columns
        else pd.Series(np.nan, index=df.index)
    )
    df["_loan_mh_pts"] = np.where(mh_sec_v == 2, 2, np.where(cm_v == 2, 1, 0))

    join_cols = [
        "lei", "lb_entity_key", "lb_entity_name", "lei_tpo_share", "lei_not_payable_share",
        "lei_chattel_pts", "gate2_depository_code", "gate4_fintech_code",
        "edge_case_tag", "entity_tier_id", "ext_tier_id", "decision_rule",
    ]
    avail_join = [c for c in join_cols if c in lei_sc.columns]
    df = df.drop(columns=[c for c in avail_join if c != "lei" and c in df.columns], errors="ignore")
    df = df.merge(lei_sc[avail_join].drop_duplicates("lei"), on="lei", how="left", validate="m:1")

    # Safe defaults if an unpriced Stage-1-only LEI was absent from a Stage-2-only scorecard
    df["entity_tier_id"]        = df["entity_tier_id"].fillna(7).astype(int)
    df["ext_tier_id"]           = df["ext_tier_id"].fillna(df["entity_tier_id"]).astype(int)
    df["lei_chattel_pts"]       = df["lei_chattel_pts"].fillna(0).astype(int)
    df["gate2_depository_code"] = df["gate2_depository_code"].fillna(0).astype(int)
    df["gate4_fintech_code"]    = df["gate4_fintech_code"].fillna(0).astype(int)
    df["edge_case_tag"]         = df["edge_case_tag"].fillna("STANDARD").astype(str)
    df["lb_entity_key"]         = df["lb_entity_key"].fillna(df["lei"]).astype(str)
    df["lb_entity_name"]        = df["lb_entity_name"].fillna(df["lei"]).astype(str)

    df["gate1_chattel_pts"] = np.maximum(df["lei_chattel_pts"], df["_loan_mh_pts"]).astype(int)
    direct_imb_tier = np.where(df["gate4_fintech_code"].isin([1, 2]), 5, 7)
    df["orig_tier_id"] = np.select(
        condlist=[
            df["entity_tier_id"] == 8,
            df["gate2_depository_code"].isin([1, 2, 3, 4]),
            df["gate3_loan_tpo_code"] == 2,
            df["gate3_loan_tpo_code"] == 1,
        ],
        choicelist=[8, df["entity_tier_id"], 6, direct_imb_tier],
        default=df["entity_tier_id"],
    ).astype(int)
    df["is_channel_split"] = (df["orig_tier_id"] != df["entity_tier_id"]).astype(int)

    mode_col_map = {
        "canonical_7_entity": "entity_tier_id",
        "canonical_7_orig":   "orig_tier_id",
        "extended_edge_v2":   "ext_tier_id",
    }
    df["tier_id"]           = df[mode_col_map[active_mode]].astype(int)
    df["full_tier"]         = df["tier_id"].map(TIER_CATALOG)
    df["channel_tier_7"]    = df["entity_tier_id"].map(TIER_CATALOG)
    df["clean_lender_name"] = df["lb_entity_name"]

    tpo_str = df["lei_tpo_share"].map(lambda x: "NA" if pd.isna(x) else f"{x:.2f}")
    df["channel_score_trace"] = (
        "G1_CHAT=" + df["gate1_chattel_pts"].astype(str)
        + " | G2_DEP=" + df["gate2_depository_code"].astype(str) + "(ag=" + df["_ag_str"] + ")"
        + " | G3_TPO=" + df["gate3_loan_tpo_code"].astype(str) + "(lei=" + tpo_str + ")"
        + " | G4_FIN=" + df["gate4_fintech_code"].astype(str)
        + " | EDGE=" + df["edge_case_tag"]
        + " -> orig=" + df["orig_tier_id"].astype(str)
        + ", ent=" + df["entity_tier_id"].astype(str)
        + ", ext=" + df["ext_tier_id"].astype(str)
        + pd.Series(np.where(df["is_channel_split"] == 1, " [SPLIT]", ""), index=df.index)
    )
    return df.drop(columns=["_ag_str", "_loan_mh_pts"], errors="ignore")


def score_originations_and_leis(
    df_input: pd.DataFrame,
    lei_name_map: dict | None = None,
    gleif_parent_map: dict | None = None,
    data_dir: Path | str | None = None,
    active_mode: str = ACTIVE_TAXONOMY_MODE,
    g_dict: dict | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    ddir = Path(data_dir) if data_dir is not None else resolve_data_dir(g_dict)
    c_lei_map, c_gleif_map = load_cached_lei_maps(ddir, g_dict)
    lei_name_map = lei_name_map if lei_name_map else c_lei_map
    gleif_parent_map = gleif_parent_map if gleif_parent_map else c_gleif_map

    df = df_input.copy()
    lei_col = get_lei_col(df)
    if lei_col is None:
        raise KeyError("DataFrame has no `lei` column.")
    df["lei"] = df[lei_col].astype(str).str.strip()

    name_col = next((c for c in ["institution_name", "lender_name", "Lender_Raw"] if c in df.columns), None)
    df["raw_institution_name"] = df["lei"].map(lei_name_map)
    if name_col:
        non_unk = df[name_col].where(~df[name_col].astype(str).str.startswith("Unknown ("))
        df["raw_institution_name"] = df["raw_institution_name"].fillna(non_unk)
    df["raw_institution_name"] = df["raw_institution_name"].fillna(df["lei"]).astype(str)

    par_col = next((c for c in ["ultimate_parent_name", "bhc_name", "gleif_parent_name"] if c in df.columns), None)
    df["ultimate_parent_name"] = df["lei"].map(gleif_parent_map)
    if par_col:
        df["ultimate_parent_name"] = df[par_col].fillna(df["ultimate_parent_name"])
    df["ultimate_parent_name"] = df["ultimate_parent_name"].fillna("").astype(str)

    ag_col = next((c for c in ["agency_code", "agency"] if c in df.columns), None)
    df["_ag_str"] = df[ag_col].astype(str).str.replace(r"\.0$", "", regex=True).str.strip() if ag_col else "NA"

    if "submission_of_application" in df.columns:
        sub_v = pd.to_numeric(df["submission_of_application"], errors="coerce")
        df["_is_brk"] = np.where(sub_v == 2, 1.0, np.where(sub_v == 1, 0.0, np.nan))
    else:
        df["_is_brk"] = np.nan

    if "initially_payable_to_institution" in df.columns:
        pay_v = pd.to_numeric(df["initially_payable_to_institution"], errors="coerce")
        df["_not_pay"] = np.where(pay_v == 2, 1.0, np.where(pay_v == 1, 0.0, np.nan))
    else:
        df["_not_pay"] = np.nan

    # Compute LEI empirical medians & TPO shares on Stage 2 priced purchase subset (with full-frame fallback)
    s2_mask = _stage2_candidate_mask(df)
    df_s2_ref = df.loc[s2_mask]

    med_s2  = (pd.to_numeric(df_s2_ref["loan_amount"], errors="coerce").groupby(df_s2_ref["lei"]).median() / 1000.0).to_dict()
    med_all = (pd.to_numeric(df["loan_amount"], errors="coerce").groupby(df["lei"]).median() / 1000.0).to_dict()

    tpo_s2  = df_s2_ref.groupby("lei")["_is_brk"].mean().to_dict()
    tpo_all = df.groupby("lei")["_is_brk"].mean().to_dict()

    val_s2  = df_s2_ref.groupby("lei")["_is_brk"].apply(lambda s: int(s.notna().sum())).to_dict()
    brk_s2  = df_s2_ref.groupby("lei")["_is_brk"].apply(lambda s: int((s == 1.0).sum())).to_dict()
    npay_s2 = df_s2_ref.groupby("lei")["_not_pay"].mean().to_dict()
    n_s2_map  = df_s2_ref.groupby("lei").size().to_dict()
    n_all_map = df.groupby("lei").size().to_dict()

    lei_rows = []
    for lid, nm_raw, pr_raw, ag in df[["lei", "raw_institution_name", "ultimate_parent_name", "_ag_str"]].drop_duplicates("lei").itertuples(index=False, name=None):
        lid, nm_raw, pr_raw, ag = str(lid), str(nm_raw), str(pr_raw), str(ag)
        nm, pr = nm_raw.lower().strip(), pr_raw.lower().strip()
        combo = f"{nm} | {pr}"

        med_k   = med_s2.get(lid, np.nan) if pd.notna(med_s2.get(lid, np.nan)) else med_all.get(lid, np.nan)
        tpo_sh  = tpo_s2.get(lid, np.nan) if pd.notna(tpo_s2.get(lid, np.nan)) else tpo_all.get(lid, np.nan)
        not_pay = npay_s2.get(lid, np.nan)
        n_pr    = int(n_s2_map.get(lid, 0))
        n_tot   = int(n_all_map.get(lid, 0))
        n_val   = int(val_s2.get(lid, 0))
        n_brk   = int(brk_s2.get(lid, 0))

        lei_chattel_pts = 2 if (
            any(k in nm_raw.upper() for k in MH_CHATTEL_KEYWORDS)
            or (pd.notna(med_k) and med_k < CHATTEL_MEDIAN_K)
        ) else 0

        if (
            ag == "5"
            or any(k in nm for k in ["credit union", "lmcu", "pfcu", "dfcu", "msufcu", "lafcu", "michigan schools", "michigan educational"])
            or bool(re.search(r"\bfcu\b", nm))
        ):
            dep_code = 4
        elif (
            any(k in combo for k in [
                "fifth third", "huntington", "jpmorgan", "pnc", "usaa",
                "bank of america, n", "bank of america corp", "wells fargo", "citibank", "citigroup",
                "citizens financial", "citizens bank, n", "first citizens",
                "bmo", "montreal", "montréal", "truist",
                "u.s. bank", "us bank", "u.s. bancorp",
                "morgan stanley", "goldman sachs", "charles schwab", "northern trust",
                "capital one", "discover bank", "discover financial",
                "keybank", "keycorp", "regions bank", "regions financial",
                "manufacturers and traders", "m&t bank", "royal bank of canada", "ubs",
            ])
            or bool(re.search(r"\bchase\s+bank\b", combo)) or ("bank of america" in combo and "first national bank of america" not in combo)
        ):
            dep_code = 1
        elif bool(WINTRUST_BHC_RX.search(combo)) or any(k in combo for k in [
            "old national", "flagstar", "new york community", "comerica",
            "first merchants", "associated bank", "cibc", "canadian imperial",
            "first financial bank", "first financial bancorp", "umb bank",
            "heartland financial", "zions", "merchants bancorp", "third federal", "southstate",
        ]):
            dep_code = 2
        elif (
            ag in ("1", "2", "3")
            or bool(BANK_CHARTER_RX.search(nm))
            or bool(re.search(r"\bbancorp\b|\bbancshares\b", pr))
        ) and not re.search(r"mortgage\s+bank", nm):
            dep_code = 3
        else:
            dep_code = 0

        if dep_code == 0 and (any(k in nm for k in PURE_FINTECH_PATTERNS) or bool(re.search(r"\bally\b", nm))):
            fin_code = 2
        elif dep_code == 0 and any(k in nm for k in HYBRID_FINTECH_PATTERNS):
            fin_code = 1
        else:
            fin_code = 0

        edge_tag = "STANDARD"
        if lei_chattel_pts >= 2:
            ent_tier, rule_reason = 8, "G1_chattel_specialist_or_med_lt_90k"
            edge_tag = "CHATTEL_SPECIALIST"
        elif dep_code in (1, 2, 3, 4):
            ent_tier = dep_code
            rule_reason = f"G2_depository_tier_{dep_code}"
            if pd.notna(tpo_sh) and tpo_sh >= TPO_HYBRID_LOW:
                edge_tag = "DEPOSITORY_WITH_TPO_DESK"
        else:
            is_builder = any(k in combo for k in BUILDER_CAPTIVE_PATTERNS)
            is_advisor = any(k in combo for k in ADVISOR_DTC_PATTERNS)
            if pd.notna(tpo_sh):
                if tpo_sh >= TPO_HYBRID_HIGH:
                    ent_tier, edge_tag, rule_reason = 6, "PURE_WHOLESALE_TPO", "G3_tpo_ge_80pct"
                elif tpo_sh >= TPO_MAJORITY_CUTOFF:
                    ent_tier, edge_tag, rule_reason = 6, "HYBRID_TPO_DIRECT_IMB", "G3_tpo_50_to_80pct_modal_wholesale"
                elif tpo_sh >= TPO_HYBRID_LOW:
                    ent_tier = 5 if fin_code in (1, 2) else 7
                    edge_tag = "HYBRID_TPO_DIRECT_IMB"
                    rule_reason = "G3_tpo_20_to_50pct_modal_direct"
                else:
                    if fin_code == 2:
                        ent_tier, edge_tag, rule_reason = 5, "PURE_ONLINE_FINTECH", "G4_fuster_buchak_pure_fintech"
                    elif fin_code == 1:
                        ent_tier, edge_tag, rule_reason = 5, "HYBRID_FINTECH_BRANCH", "G4_fuster_hybrid_digital_branch"
                    elif is_builder:
                        ent_tier, edge_tag, rule_reason = 7, "BUILDER_CAPTIVE_IMB", "G5_builder_captive_direct_imb"
                    elif is_advisor:
                        ent_tier, edge_tag, rule_reason = 7, "HIGH_TOUCH_ADVISOR_DTC", "G5_advisor_callcenter_direct_imb"
                    else:
                        ent_tier, edge_tag, rule_reason = 7, "STANDARD", "G5_distributed_retail_nonbank"
            else:
                if any(k in nm for k in FALLBACK_TPO_PATTERNS):
                    ent_tier, rule_reason = 6, "G3_fallback_name_wholesale"
                    edge_tag = "HYBRID_TPO_DIRECT_IMB" if any(k in nm for k in ("newrez", "pennymac")) else "PURE_WHOLESALE_TPO"
                elif fin_code == 2:
                    ent_tier, edge_tag, rule_reason = 5, "PURE_ONLINE_FINTECH", "G4_fuster_buchak_pure_fintech"
                elif fin_code == 1:
                    ent_tier, edge_tag, rule_reason = 5, "HYBRID_FINTECH_BRANCH", "G4_fuster_hybrid_digital_branch"
                elif is_builder:
                    ent_tier, edge_tag, rule_reason = 7, "BUILDER_CAPTIVE_IMB", "G5_builder_captive_direct_imb"
                else:
                    ent_tier, edge_tag, rule_reason = 7, "STANDARD", "G5_distributed_retail_nonbank"

        ext_tier = EDGE_PROMOTION_RULES.get(edge_tag, ent_tier) if ent_tier != 8 else 8

        if bool(WINTRUST_BHC_RX.search(combo)) and ent_tier != 8:
            ekey, ename, ent_tier = "BHC_WINTRUST", "Wintrust Financial Corp.", 2
            if ext_tier in (1, 2, 3):
                ext_tier = 2
        elif ent_tier in (1, 2):
            if "fifth third" in combo: ekey, ename = "BHC_FITB", "Fifth Third Bank"
            elif "huntington" in combo: ekey, ename = "BHC_HBAN", "The Huntington National Bank"
            elif "jpmorgan" in combo or re.search(r"\bchase\b", combo): ekey, ename = "BHC_JPM", "JPMorgan Chase Bank"
            elif re.search(r"\bpnc\b", combo): ekey, ename = "BHC_PNC", "PNC Bank"
            elif re.search(r"\busaa\b", combo): ekey, ename = "BHC_USAA", "USAA Federal Savings Bank"
            elif "old national" in combo: ekey, ename = "BHC_ONB", "Old National Bank"
            elif "flagstar" in combo or "new york community" in combo: ekey, ename = "BHC_FLG", "Flagstar Bank"
            else: ekey, ename = lid, clean_institution_display_name(nm_raw)
        else:
            ekey, ename = lid, clean_institution_display_name(nm_raw)

        lei_rows.append({
            "lei": lid, "lb_entity_key": ekey, "lb_entity_name": ename,
            "raw_institution_name": nm_raw, "ultimate_parent_name": pr_raw, "agency_code": ag,
            "n_all_filings": n_tot, "n_priced_loans": n_pr,
            "median_loan_k": round(float(med_k), 1) if pd.notna(med_k) else np.nan,
            "tpo_broker_n": n_brk, "tpo_valid_n": n_val,
            "lei_tpo_share": round(float(tpo_sh), 4) if pd.notna(tpo_sh) else np.nan,
            "lei_not_payable_share": round(float(not_pay), 4) if pd.notna(not_pay) else np.nan,
            "lei_chattel_pts": lei_chattel_pts, "gate2_depository_code": dep_code,
            "gate4_fintech_code": fin_code, "edge_case_tag": edge_tag,
            "entity_tier_id": int(ent_tier), "entity_tier_label": TIER_CATALOG[int(ent_tier)],
            "ext_tier_id": int(ext_tier), "ext_tier_label": TIER_CATALOG[int(ext_tier)],
            "decision_rule": rule_reason,
            "tier_id": int(ent_tier), "full_tier": TIER_CATALOG[int(ent_tier)],
            "classification_basis": rule_reason,
        })

    lei_sc = pd.DataFrame(lei_rows).sort_values(["entity_tier_id", "n_priced_loans"], ascending=[True, False]).reset_index(drop=True)
    df_clean_in = df.drop(columns=["_ag_str", "_is_brk", "_not_pay"], errors="ignore")
    df_scored = apply_scorecard_to_df(df_clean_in, lei_sc, active_mode=active_mode)

    s2_scored = df_scored.loc[s2_mask & df_scored["entity_tier_id"].between(1, 7)].copy()
    split_counts = s2_scored.groupby("lei")["is_channel_split"].sum().to_dict()
    lei_sc["n_split_loans"] = lei_sc["lei"].map(lambda x: int(split_counts.get(x, 0)))
    return df_scored, s2_scored, lei_sc


def sync_notebook_globals(g_dict: dict, data_dir: Path | str | None = None, skip_names: set | None = None):
    ddir = Path(data_dir) if data_dir is not None else resolve_data_dir(g_dict)
    tax_path = ddir / "lei_channel_taxonomy_2025.csv"
    if not tax_path.exists():
        return
    lei_sc = pd.read_csv(tax_path, dtype={"lei": str})
    lei_sc["lei"] = lei_sc["lei"].str.strip()
    known_leis = set(lei_sc["lei"])
    skip = (skip_names or set()) | {"agg", "lb_plot", "res_7c", "lei_scorecard_df", "df_audit", "df_demo"}

    for gname, gdf in list(g_dict.items()):
        if gname.startswith("_") or gname in skip or not isinstance(gdf, pd.DataFrame):
            continue
        lcol = get_lei_col(gdf)
        if lcol is None or len(gdf) < 5000 or "const" in gdf.columns:
            continue
        if gdf[lcol].astype(str).str.strip().isin(known_leis).mean() < 0.80:
            continue
        g_dict[gname] = apply_scorecard_to_df(gdf, lei_sc, active_mode=ACTIVE_TAXONOMY_MODE)
        print(f"[TAXONOMY SYNC] Aligned '{gname}' (N={len(gdf):,})")


def inspect_channel_scoring(df_scored: pd.DataFrame, lei_scorecard: pd.DataFrame, lender_query: str | None = None, edge_only: bool = False, splits_only: bool = False, max_rows: int = 25):
    if lender_query:
        mask_l = lei_scorecard["lb_entity_name"].str.contains(lender_query, case=False, na=False) | lei_scorecard["raw_institution_name"].str.contains(lender_query, case=False, na=False)
        cols_l = ["lei", "lb_entity_name", "agency_code", "n_priced_loans", "tpo_broker_n", "tpo_valid_n", "lei_tpo_share", "edge_case_tag", "entity_tier_id", "ext_tier_id", "n_split_loans", "decision_rule"]
        print(f"\n=== LEI SCORECARD: '{lender_query}' ===")
        print(lei_scorecard.loc[mask_l, cols_l].to_string(index=False))
        mask_d = df_scored["lb_entity_name"].str.contains(lender_query, case=False, na=False)
        tc = df_scored.loc[mask_d].groupby("channel_score_trace", as_index=False).size().rename(columns={"size": "n_originations"}).sort_values("n_originations", ascending=False)
        print(tc.head(max_rows).to_string(index=False))
        return

    view = lei_scorecard[lei_scorecard["entity_tier_id"].between(1, 7) & (lei_scorecard["n_priced_loans"] > 0)].copy()
    tag_label = "ALL STAGE 2"
    if edge_only:
        view = view[~view["edge_case_tag"].isin(["STANDARD", "PURE_WHOLESALE_TPO", "PURE_ONLINE_FINTECH"])]
        tag_label = "EDGE-CASE"
    if splits_only:
        view = view[view["n_split_loans"] > 0]
        tag_label = "CHANNEL-SPLIT"
    cols_v = ["lb_entity_name", "n_priced_loans", "lei_tpo_share", "edge_case_tag", "entity_tier_id", "ext_tier_id", "n_split_loans", "decision_rule"]
    print(f"\n=== [01 {tag_label} AUDIT] ({len(view)} Stage 2 LEIs) ===")
    print(view[cols_v].head(max_rows).to_string(index=False))


def run_hybrid_spread_diagnostics(d: pd.DataFrame, rhs_s2: str):
    if "orig_tier_id" not in d.columns or "entity_tier_id" not in d.columns or "_s2_resid_bps" not in d.columns:
        return
    rows = []
    for t_id in range(1, 8):
        s_ent  = d.loc[d["entity_tier_id"] == t_id, "_s2_resid_bps"]
        s_orig = d.loc[d["orig_tier_id"]   == t_id, "_s2_resid_bps"]
        rows.append({
            "channel_id": t_id, "n_entity": len(s_ent), "n_orig_level": len(s_orig),
            "n_reallocated": len(s_orig) - len(s_ent),
            "mean_bps_entity": round(float(s_ent.mean()), 2),
            "mean_bps_orig": round(float(s_orig.mean()), 2),
            "diff_bps": round(float(s_orig.mean() - s_ent.mean()), 2),
        })
    print("\n=== 7-CHANNEL SPREAD SENSITIVITY: ENTITY MODAL vs. LOAN-LEVEL INTAKE ===")
    print(pd.DataFrame(rows).to_string(index=False))

    if "ext_tier_id" in d.columns and "edge_case_tag" in d.columns:
        ext_s = d.groupby(["ext_tier_id", "edge_case_tag"], as_index=False).agg(n_loans=("_s2_resid_bps", "size"), mean_cond_bps=("_s2_resid_bps", "mean")).round(2)
        print("\n=== EXTENDED EDGE-CASE SUB-CHANNEL PRICING PREVIEW (`ext_tier_id`) ===")
        print(ext_s.to_string(index=False))

    if "is_broker_submitted" in d.columns and "edge_case_tag" in d.columns:
        hyb = d[(d["edge_case_tag"] == "HYBRID_TPO_DIRECT_IMB") & d["is_broker_submitted"].notna()].copy()
        if hyb["_lei"].nunique() >= 2 and hyb["is_broker_submitted"].nunique() == 2:
            m_hyb = smf.ols(f"_spread_bps ~ is_broker_submitted + {rhs_s2} + C(_lei)", data=hyb).fit(cov_type="cluster", cov_kwds={"groups": hyb["_geoid"]})
            print(f"\n[WITHIN-HYBRID IMB FE] Brokered vs. Direct within same Hybrid LEI (n={len(hyb):,}): {m_hyb.params['is_broker_submitted']:+.2f} bps (p={m_hyb.pvalues['is_broker_submitted']:.4f})")
