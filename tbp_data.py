from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd




BASELINE_WINDOW_DAYS = 90          
DST_METHODS = ["bactec", "le", "hain", "lpaother", "genexpert", "truenat"]
DRUG_GROUPS = {
    "INH": ["isoniazid"],
    "RIF": ["rifampicin"],
    "EMB": ["ethambutol"],
    "PZA": ["pyrazinamide"],
    "SM": ["streptomycin"],
    "FQ": ["ofloxacin", "levofloxacin", "moxifloxacin", "moxifloxacin_0_25",
           "moxifloxacin_1_0", "fluoroquinolones"],
    "INJ": ["amikacin", "kanamycin", "capreomycin", "aminoglycosides_injectible_agents"],
    "BDQ": ["bedaquiline"],
    "LZD": ["linezolid"],
}
COMORBIDITIES = ["Anemia", "COVID-19", "Cytostatics", "Diabetes", "Hepatic diseases",
                 "Hepatitis B", "Hepatitis C", "HIV", "Pneumoconiosis", "Post-COVID-19",
                 "Psychiatric illness", "Renal disease",
                 "Systemically administered glucocorticoids", "TNF-alpha antagonists"]
SOCIAL_TOKENS = {
    "Current smoker": "srf_smoker",
    "Patient alcohol abuse": "srf_alcohol",
    "Ex prisoner": "srf_ex_prisoner",
    "Patient drug abuse": "srf_drug_use",
    "Documented MDR contact": "srf_mdr_contact",
    "Worked abroad": "srf_worked_abroad",
    "Homeless": "srf_homeless",
    "Immigrants": "srf_migrant", "refugees": "srf_migrant", "internal migrants": "srf_migrant",
    "TB care worker": "srf_tb_care_worker",
}
MICROSCOPY_GRADE = {"Negative": 0, "1 to 9 in 100 (1-9/100)": 1, "10 to 99 in 100 (1+)": 2,
                    "1 to 9 in 1 (2+)": 3, "10 to 99 in 1 (3+)": 4, "More than 99 in 1 (4+)": 5}
CULTURE_GRADE = {"Negative": 0, "Positive": 1, "1 to 19": 1, "20 to 100": 2,
                 "100 to 200": 3, "More than 200": 4}
BMI_PLAUSIBLE = (10.0, 60.0)

FILES = {
    "cases": "TB_Portals_Patient_Cases_August_2023.csv",
    "dst": "TB_Portals_DST_August_2023.csv",
    "regimens": "TB_Portals_Regimens_August_2023.csv",
    "specimen": "TB_Portals_Specimen_August_2023.csv",
    "biochem": "TB_Portals_Biochemistry_August_2023.csv",
}


def load_raw(data_dir: str | Path) -> dict[str, pd.DataFrame]:
    data_dir = Path(data_dir)
    out = {}
    for k, f in FILES.items():
        p = data_dir / f
        if not p.exists():
            raise FileNotFoundError(f"Expected TB Portals file not found: {p}")
        out[k] = pd.read_csv(p, low_memory=False)
    return out





def _drug_columns(dst: pd.DataFrame, drugs: list[str]) -> list[str]:
    return [f"{m}_{d}" for m in DST_METHODS for d in drugs if f"{m}_{d}" in dst.columns]


def drug_status(dst: pd.DataFrame, window_days: float | None) -> pd.DataFrame:
    """Per-condition, per-drug-group status: 'R' (any resistant result), 'S' (tested, no R),
    or NaN (not tested). 'I' (intermediate) results are treated as non-informative.
    window_days=None uses all specimens ("ever" definition, sensitivity analysis)."""
    d = dst.copy()
    d["_day"] = pd.to_numeric(d["specimen_collection_date"], errors="coerce")
    if window_days is not None:
        d = d[d["_day"] <= window_days]
    res = {}
    for g, drugs in DRUG_GROUPS.items():
        cols = _drug_columns(d, drugs)
        vals = d[cols].astype("string")
        is_r = vals.eq("R").any(axis=1)
        is_s = vals.eq("S").any(axis=1)
        tmp = pd.DataFrame({"cid": d["condition_id"], "r": is_r, "s": is_s})
        agg = tmp.groupby("cid").agg(r=("r", "any"), s=("s", "any"))
        res[g] = np.where(agg["r"], "R", np.where(agg["s"], "S", None))
        res_index = agg.index
    out = pd.DataFrame(res, index=res_index)
    out.index.name = "condition_id"
    return out


def harmonised_labels(status: pd.DataFrame) -> pd.DataFrame:
    """WHO-2021-consistent phenotypes derived from per-drug status.

    target_rr      : 1 = rifampicin-resistant (RR/MDR-TB), 0 = rifampicin-susceptible; NaN untested
    target_fq      : among RR only: 1 = FQ-resistant (pre-XDR or XDR, WHO 2021), 0 = FQ-susceptible
    class4         : Sensitive | DR non-RR | RR FQ-S | RR FQ-R  (NaN if not classifiable)
    who2021_xdr    : RR & FQ-R & (BDQ-R or LZD-R)
    """
    s = status
    rif, inh, fq = s["RIF"], s["INH"], s["FQ"]
    out = pd.DataFrame(index=s.index)
    out["target_rr"] = np.select([rif.eq("R"), rif.eq("S")], [1, 0], default=np.nan)
    out["target_fq"] = np.where(rif.eq("R"),
                                np.select([fq.eq("R"), fq.eq("S")], [1, 0], default=np.nan),
                                np.nan)
    other_fl_r = s[["INH", "EMB", "PZA", "SM"]].eq("R").any(axis=1)
    sens = rif.eq("S") & inh.eq("S") & ~other_fl_r
    dr_non_rr = rif.eq("S") & other_fl_r
    rr_fqs = rif.eq("R") & fq.eq("S")
    rr_fqr = rif.eq("R") & fq.eq("R")
    out["class4"] = np.select([sens, dr_non_rr, rr_fqs, rr_fqr],
                              ["Sensitive", "DR non-RR", "RR FQ-S", "RR FQ-R"], default=None)
    out["who2021_xdr"] = rr_fqr & (s["BDQ"].eq("R") | s["LZD"].eq("R"))
    out["who2021_preXDR_only"] = rr_fqr & ~out["who2021_xdr"]
    out["pre2021_xdr"] = rif.eq("R") & inh.eq("R") & fq.eq("R") & s["INJ"].eq("R")
    return out





def _multi_hot(series: pd.Series, vocab: dict[str, str]) -> pd.DataFrame:
    toks = series.fillna("").astype(str).str.split(", ")
    cols = sorted(set(vocab.values()))
    out = pd.DataFrame(0, index=series.index, columns=cols, dtype=int)
    for i, tl in toks.items():
        for t in tl:
            if t in vocab:
                out.at[i, vocab[t]] = 1
    return out


def _comorbidity_frame(series: pd.Series) -> pd.DataFrame:
    """14 comorbidity indicators + 'comorbidity_recorded'.
    Records whose comorbidity field is empty or 'Not specified' are NOT treated as
    'comorbidity absent': comorbidity_recorded = 0 and indicators are set to NaN-safe 0 with
    the recorded flag carrying the missingness (missing-indicator method, Methods S1)."""
    norm = {c.lower(): c for c in COMORBIDITIES}
    norm.update({"covid-19": "COVID-19", "post-covid-19": "Post-COVID-19", "hiv": "HIV",
                 "tnf-α antagonists": "TNF-alpha antagonists", "hepatitis b": "Hepatitis B",
                 "hepatitis c": "Hepatitis C"})
    raw = series.astype("string")
    recorded = ~(raw.isna() | raw.eq("Not specified"))
    out = pd.DataFrame(0, index=series.index, columns=[f"cm_{c}" for c in COMORBIDITIES], dtype=int)
    for i, v in raw.items():
        if pd.isna(v):
            continue
        for t in str(v).split(", "):
            c = norm.get(t.strip().lower())
            if c is not None:
                out.at[i, f"cm_{c}"] = 1
    out["comorbidity_recorded"] = recorded.astype(int)
    return out


def baseline_bacteriology(dst: pd.DataFrame, window_days: float = 30) -> pd.DataFrame:
    """Highest smear grade and culture grade among specimens collected <= window_days
    after registration (T1 tier: information available after initial microbiology)."""
    d = dst[["condition_id", "specimen_collection_date", "microscopyresults", "cultureresults"]].copy()
    d["_day"] = pd.to_numeric(d["specimen_collection_date"], errors="coerce")
    d = d[d["_day"] <= window_days]
    d["smear"] = d["microscopyresults"].map(MICROSCOPY_GRADE)
    d["culture"] = d["cultureresults"].map(CULTURE_GRADE)
    agg = d.groupby("condition_id").agg(smear_grade_bl=("smear", "max"),
                                        culture_grade_bl=("culture", "max"))
    return agg


def build_features(raw: dict[str, pd.DataFrame]) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    pc = raw["cases"].set_index("condition_id")
    X = pd.DataFrame(index=pc.index)
    
    X["age"] = pd.to_numeric(pc["age_of_onset"], errors="coerce")
    X["sex_male"] = (pc["gender"] == "Male").astype(int)
    for c in ["education", "employment", "case_definition", "lung_localization"]:
        X[c] = pc[c].astype("string")
    bmi = pd.to_numeric(pc["bmi"], errors="coerce")
    bmi = bmi.where(bmi.between(*BMI_PLAUSIBLE))
    X["bmi"] = bmi
    contacts = pc["number_of_daily_contacts"].astype("string").replace({">10": "11"})
    X["daily_contacts"] = pd.to_numeric(contacts, errors="coerce")
    srf = _multi_hot(pc["social_risk_factors"], SOCIAL_TOKENS)
    srf["srf_recorded"] = (pc["social_risk_factors"].astype("string") != "Not Reported").astype(int)
    X = X.join(srf).join(_comorbidity_frame(pc["comorbidity"]))
    
    X["country"] = pc["country"].astype("string")
    
    X = X.join(baseline_bacteriology(raw["dst"]))
    
    lin = pc["main_lineage"].astype("string")
    lin = lin.where(~lin.str.contains(",|;", regex=True), "mixed")
    X["lineage"] = lin.replace({"Not Reported": pd.NA})
    
    for c in ["bactec_test", "le_test", "hain_test", "lpaother_test", "genexpert_test",
              "outcome", "treatment_status"]:
        X[f"leak_{c}"] = pc[c].astype("string")
    drugs = pc["regimen_drug"].fillna("").astype(str).str.split(", ").explode().str.strip()
    drugs = drugs[(drugs != "") & (drugs != "Not reported")]
    reg = pd.crosstab(drugs.index, drugs).clip(upper=1)
    reg.columns = [f"leak_rx_{re.sub(r'[^A-Za-z0-9]+', '_', c).strip('_')}" for c in reg.columns]
    X = X.join(reg).fillna({c: 0 for c in reg.columns})

    t0 = (["age", "sex_male", "education", "employment", "case_definition", "lung_localization",
           "bmi", "daily_contacts"] + list(srf.columns)
          + [f"cm_{c}" for c in COMORBIDITIES] + ["comorbidity_recorded"])
    
    X["miss_education"] = (pc["education"] == "Not Reported").astype(int)
    X["miss_employment"] = (pc["employment"] == "Not Reported").astype(int)
    X["miss_bmi"] = X["bmi"].isna().astype(int)
    X["miss_daily_contacts"] = X["daily_contacts"].isna().astype(int)
    X["miss_case_definition"] = pc["case_definition"].isin(["Unknown"]).astype(int)
    X["miss_lung_localization"] = pc["lung_localization"].isin(["Unknown"]).astype(int)
    X["miss_social_risk"] = 1 - X["srf_recorded"]
    X["miss_comorbidity"] = 1 - X["comorbidity_recorded"]
    prov = [c for c in X.columns if c.startswith("miss_")]
    tiers = {
        "PROV": prov + ["country"],
        "T0": t0,
        "T0+site": t0 + ["country"],
        "T1": t0 + ["country", "smear_grade_bl", "culture_grade_bl"],
        "T2": t0 + ["country", "smear_grade_bl", "culture_grade_bl", "lineage"],
        "LEAK": t0 + ["country", "smear_grade_bl", "culture_grade_bl"]
                + [c for c in X.columns if c.startswith("leak_")],
        "SITE_ONLY": ["country"],
    }
    return X, tiers


CATEGORICAL = ["education", "employment", "case_definition", "lung_localization", "country",
               "lineage"]


def is_categorical(col: str) -> bool:
    return col in CATEGORICAL or (col.startswith("leak_") and not col.startswith("leak_rx_"))





def analysis_frame(data_dir: str | Path, window_days: float | None = BASELINE_WINDOW_DAYS):
    raw = load_raw(data_dir)
    pc = raw["cases"].set_index("condition_id")
    status = drug_status(raw["dst"], window_days)
    labels = harmonised_labels(status)
    X, tiers = build_features(raw)
    meta = pd.DataFrame({
        "patient_id": pc["patient_id"],
        "country": pc["country"],
        "year": pd.to_numeric(pc["registration_date"], errors="coerce"),
        "supplied_label": pc["type_of_resistance"],
        "sex_male": (pc["gender"] == "Male").astype(int),
    })
    meta = meta.join(labels, how="left").join(status.add_prefix("dst_"), how="left")
    return raw, X, tiers, meta
