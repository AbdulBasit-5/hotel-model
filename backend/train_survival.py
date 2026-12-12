"""Stage 2 - train, benchmark and export the DC-CRH time-to-cancellation model.

Run from the project root:
    python -m backend.train_survival              # full run (~20-30 min on a laptop CPU)
    python -m backend.train_survival --quick      # small smoke run (~2 min)
    python -m backend.train_survival --with-legacy  # also re-run CoxPH / XGBoost-Cox / XGBoost-AFT
                                                    # (needs lifelines + xgboost installed)

Outputs:
    backend/survival_pipeline.joblib     deployed model (unified, both hotels, P3 training data)
    backend/survival_metadata.json       deployed-model metrics + dataset summary
    backend/data/metrics.json            "stage2" section (also copied to frontend/public/data)
"""

from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from backend.survival_metrics import (
    LANDMARKS,
    CensoringModel,
    calibration_table,
    ctd_antolini,
    evaluate_curves,
    integrated_brier,
    ipcw_brier,
    kaplan_meier,
    landmark_mask,
    safe_auc,
)
from backend.survival_utils import (
    OTB_COLS,
    STAGE2_CAT_COLS,
    STAGE2_NUM_COLS,
    DCCRHModel,
    compute_booking_profile,
    reconstruct_survival_dataset,
)

HOTELS = [("H1 (Resort)", "Resort Hotel"), ("H2 (City)", "City Hotel")]
PROTOCOLS = ["P1 random, raw", "P2 random, dedup", "P3 time-based, dedup"]
MODEL_NAME = "DC-CRH (Dual-Clock Competing-Risk Hazard Boosting)"

PAPER = {
    "reference": "Duong & Phan (2026), Information Technology & Tourism 28:54",
    "stage1_model": "TabNet",
    "stage1_auc_roc": {"H1 (Resort)": 0.862, "H2 (City)": 0.846},
    "stage2_model": "DeepHit (single event, static prediction at booking time)",
    "stage2_c_index": 0.812,
    "note": ("The paper reports one C-index for DeepHit; its split is not confirmed. Our closest comparable "
             "setting is P1 (random split, raw data). P3 is the honest out-of-time setting."),
}

ABLATIONS = [
    ("A. Elapsed clock only (conventional discrete-time)", dict(clock="elapsed", use_otb=False, recalibrate=False)),
    ("B. + Dual clock (countdown-to-arrival intervals)", dict(clock="dual", use_otb=False, recalibrate=False)),
    ("C. + On-the-books demand features", dict(clock="dual", use_otb=True, recalibrate=False)),
    ("D. + Recency recalibration = DC-CRH (full)", dict(clock="dual", use_otb=True, recalibrate=True)),
]


# --------------------------------------------------------------------------------------
def make_split(df, protocol, seed=42):
    if protocol.startswith("P3"):
        ordered = df.sort_values("arrival_date", kind="mergesort").reset_index(drop=True)
        cut = int(len(ordered) * 0.8)
        return ordered.iloc[:cut].reset_index(drop=True), ordered.iloc[cut:].reset_index(drop=True)
    tr, te = train_test_split(df, test_size=0.2, stratify=df["event_type"], random_state=seed)
    return tr.reset_index(drop=True), te.reset_index(drop=True)


def km_matrix(tr, te, horizon):
    km = kaplan_meier(tr["duration_days"].to_numpy(), tr["event_any"].to_numpy(), horizon)
    return np.tile(km.astype(np.float32), (len(te), 1))


def fit_and_eval(tr, te, cat_cols, num_cols, **kw):
    t0 = time.time()
    model = DCCRHModel(cat_cols, num_cols, **kw).fit(tr)
    fit_s = time.time() - t0
    horizon = int(te["lead_time"].max())
    _, S, C1, C2 = model.predict_daily(te, horizon)
    G = CensoringModel(tr["duration_days"].to_numpy(), tr["event_any"].to_numpy(), max(horizon, 800))
    res, cal, risk = evaluate_curves(S, C1, C2, te, G)
    res["fit_seconds"] = round(fit_s, 1)
    return model, res, cal, (S, C1, C2, G)


def add_ipa(res, km_res):
    res["ibs_km"] = km_res["ibs"]
    res["ipa"] = round(1 - res["ibs"] / km_res["ibs"], 4) if km_res["ibs"] > 0 else None
    return res


def bootstrap_ci(S, te, G, n_boot, seed=0):
    rng = np.random.default_rng(seed)
    dur = te["duration_days"].to_numpy()
    evt = te["event_any"].to_numpy()
    lead = te["lead_time"].to_numpy().astype(int)
    s_arr = S[np.arange(len(te)), np.minimum(lead, S.shape[1] - 1)]
    stats = {"c_index_td": [], "ibs": [], "arrival_auc": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(te), len(te))
        stats["c_index_td"].append(ctd_antolini(S[idx], dur[idx], evt[idx]))
        stats["ibs"].append(integrated_brier(ipcw_brier(S[idx], dur[idx], evt[idx], G)))
        stats["arrival_auc"].append(safe_auc(evt[idx], 1 - s_arr[idx]))
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]
            for k, v in stats.items()}


def landmark_eval(models: dict, te, static_model):
    """Novelty 4: remaining-risk AUC for bookings still active N days before arrival."""
    out = []
    for n in LANDMARKS:
        m = landmark_mask(te, n)
        sub = te[m].reset_index(drop=True)
        if len(sub) < 50 or sub["event_any"].nunique() < 2:
            continue
        y = sub["event_any"].to_numpy()
        row = {"days_before_arrival": n, "n_active": int(len(sub)), "event_rate": round(float(y.mean()), 4)}
        static_risk = 1 - static_model.predict_arrival(sub)["survival"].to_numpy()
        row["static_at_booking_auc"] = safe_auc(y, static_risk)
        for name, mdl in models.items():
            p = mdl.conditional_attrition(sub, np.full(len(sub), n))
            row[f"{name}_auc"] = safe_auc(y, p)
            row[f"{name}_brier"] = round(float(np.mean((p - y) ** 2)), 4)
        out.append(row)
    return out


def aalen_johansen(dur, etype, grid):
    horizon = int(max(grid))
    dur = np.minimum(dur, horizon + 1)
    n_leave = np.bincount(dur, minlength=horizon + 2)
    at_risk = len(dur) - np.r_[0, np.cumsum(n_leave)[:-1]]
    d1 = np.bincount(dur[etype == 1], minlength=horizon + 2)
    d2 = np.bincount(dur[etype == 2], minlength=horizon + 2)
    h1 = np.where(at_risk > 0, d1 / np.maximum(at_risk, 1), 0)
    h2 = np.where(at_risk > 0, d2 / np.maximum(at_risk, 1), 0)
    S = np.cumprod(1 - h1 - h2)
    S_prev = np.r_[1.0, S[:-1]]
    C1, C2 = np.cumsum(S_prev * h1), np.cumsum(S_prev * h2)
    return S, C1, C2


def cohort_curves(df):
    grid = [0, 1, 3, 7, 14, 30, 60, 90, 120, 180, 270, 365]

    def km_curve(mask, label):
        sub = df[mask]
        S, _, _ = aalen_johansen(sub["duration_days"].to_numpy(), sub["event_type"].to_numpy(), grid)
        below = np.flatnonzero(S <= 0.5)
        return {
            "cohort": label,
            "n_bookings": int(mask.sum()),
            "event_rate": round(float(sub["event_any"].mean()), 4),
            "median_survival_days": int(below[0]) if len(below) else None,
            "points": [{"day": t, "survival": round(float(S[t]) if t > 0 else 1.0, 4)} for t in grid],
        }

    out = {
        "by_hotel": [km_curve((df["hotel"] == h).to_numpy(), lbl) for lbl, h in HOTELS],
        "by_deposit": [km_curve((df["deposit_type"] == d).to_numpy(), d)
                       for d in ["No Deposit", "Non Refund", "Refundable"] if (df["deposit_type"] == d).sum() >= 30],
        "by_segment": [km_curve((df["market_segment"] == s).to_numpy(), s)
                       for s in ["Online TA", "Offline TA/TO", "Direct", "Corporate", "Groups"]
                       if (df["market_segment"] == s).sum() >= 50],
        "competing_risks": [],
    }
    for lbl, h in HOTELS:
        sub = df[df["hotel"] == h]
        S, C1, C2 = aalen_johansen(sub["duration_days"].to_numpy(), sub["event_type"].to_numpy(), grid)
        out["competing_risks"].append({
            "hotel": lbl,
            "canceled_count": int((sub["event_type"] == 1).sum()),
            "noshow_count": int((sub["event_type"] == 2).sum()),
            "checkout_count": int((sub["event_type"] == 0).sum()),
            "points": [{"day": t, "cancel_cif": round(float(C1[t]) if t > 0 else 0.0, 4),
                        "noshow_cif": round(float(C2[t]) if t > 0 else 0.0, 4),
                        "survival": round(float(S[t]) if t > 0 else 1.0, 4)} for t in grid],
        })
    # countdown histogram: when (days before arrival) do cancellations happen?
    c = df[df["event_type"] == 1]["days_before_arrival"]
    buckets = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 14), (15, 30), (31, 60), (61, 90), (91, 10_000)]
    out["cancel_timing_before_arrival"] = [
        {"label": "Arrival day" if a == b == 0 else (f"{a}+ days" if b > 1000 else (f"{a} day" if a == b else f"{a}-{b} days")),
         "share": round(float(((c >= a) & (c <= b)).mean()), 4)}
        for a, b in buckets
    ]
    return out


# --------------------------------------------------------------------------------------
# Optional legacy baselines (CoxPH, XGBoost-Cox, XGBoost-AFT) evaluated with the SAME metrics
# --------------------------------------------------------------------------------------
def legacy_baselines(tr, te, cat_cols, num_cols):
    rows = []
    horizon = int(te["lead_time"].max())
    grid = np.arange(horizon + 1, dtype=float)
    G = CensoringModel(tr["duration_days"].to_numpy(), tr["event_any"].to_numpy(), max(horizon, 800))
    km_res, _, _ = evaluate_curves(km_matrix(tr, te, horizon), None, None, te, G)

    def finish(name, S, fit_s):
        lead = te["lead_time"].to_numpy().astype(int)
        for i, L in enumerate(lead):  # no cancellation is possible after arrival
            S[i, L + 1:] = S[i, L]
        res, _, _ = evaluate_curves(S.astype(np.float32), None, None, te, G)
        res["fit_seconds"] = round(fit_s, 1)
        rows.append({"model": name, **add_ipa(res, km_res)})

    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

    dur_tr = np.maximum(tr["duration_days"].to_numpy(dtype=float), 0.5)
    evt_tr = tr["event_any"].to_numpy(dtype=int)

    try:
        from lifelines import CoxPHFitter
        t0 = time.time()
        cox_cats = [c for c in cat_cols if c not in ("agent", "company", "country")]
        prep = ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30, sparse_output=False), cox_cats),
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
        ])
        Xtr = prep.fit_transform(tr)
        Xte = prep.transform(te)
        cols = [f"f{i}" for i in range(Xtr.shape[1])]
        dtr = pd.DataFrame(Xtr, columns=cols)
        dtr["duration"], dtr["event"] = dur_tr, evt_tr
        cph = CoxPHFitter(penalizer=0.1).fit(dtr, "duration", "event")
        S = cph.predict_survival_function(pd.DataFrame(Xte, columns=cols), times=np.maximum(grid, 0.5)).to_numpy().T
        finish("CoxPH (lifelines)", S, time.time() - t0)
    except Exception as exc:  # noqa: BLE001
        print(f"  [legacy] CoxPH skipped: {exc}")

    try:
        import xgboost as xgb
        from scipy.stats import norm
        prep = ColumnTransformer([
            ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
                              ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1))]), cat_cols),
            ("num", SimpleImputer(strategy="median"), num_cols),
        ])
        Xtr, Xte = prep.fit_transform(tr), prep.transform(te)

        t0 = time.time()
        cox = xgb.XGBRegressor(objective="survival:cox", n_estimators=220, learning_rate=0.06, max_depth=5,
                               subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1)
        cox.fit(Xtr, np.where(evt_tr == 1, dur_tr, -dur_tr))
        r_tr, r_te = np.clip(cox.predict(Xtr), 1e-6, 1e6), np.clip(cox.predict(Xte), 1e-6, 1e6)
        # Breslow cumulative baseline hazard on the daily grid
        d_int = tr["duration_days"].to_numpy().astype(int)
        risk_sum = np.cumsum(np.bincount(d_int, weights=r_tr, minlength=horizon + 2)[::-1])[::-1]
        d_evt = np.bincount(d_int[evt_tr == 1], minlength=horizon + 2)
        H0 = np.cumsum(d_evt / np.maximum(risk_sum, 1e-9))[: horizon + 1]
        finish("XGBoost-Cox", np.exp(-np.outer(r_te, H0)), time.time() - t0)

        t0 = time.time()
        dtrain = xgb.DMatrix(Xtr)
        dtrain.set_float_info("label_lower_bound", dur_tr)
        dtrain.set_float_info("label_upper_bound", np.where(evt_tr == 1, dur_tr, np.inf))
        booster = xgb.train({"objective": "survival:aft", "aft_loss_distribution": "normal",
                             "aft_loss_distribution_scale": 1.2, "learning_rate": 0.06, "max_depth": 5,
                             "subsample": 0.85, "colsample_bytree": 0.85, "seed": 42}, dtrain, 220)
        mu = np.log(np.clip(booster.predict(xgb.DMatrix(Xte)), 0.1, 2000.0))
        z = (np.log(np.maximum(grid, 0.5))[None, :] - mu[:, None]) / 1.2
        finish("XGBoost-AFT", 1 - norm.cdf(z), time.time() - t0)
    except Exception as exc:  # noqa: BLE001
        print(f"  [legacy] XGBoost baselines skipped: {exc}")
    return rows


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="subsample data for a fast smoke run")
    ap.add_argument("--with-legacy", action="store_true", help="also run CoxPH / XGBoost survival baselines")
    ap.add_argument("--bootstrap", type=int, default=100)
    ap.add_argument("--csv", default="hotel_bookings.csv")
    args = ap.parse_args()
    if not os.path.isfile(args.csv):
        raise FileNotFoundError(f"{args.csv} not found (run from the project root).")

    t_all = time.time()
    print("1. Reconstructing survival timelines ...")
    df_dedup = reconstruct_survival_dataset(args.csv, deduplicate=True)
    df_raw = reconstruct_survival_dataset(args.csv, deduplicate=False)
    if args.quick:
        df_dedup = df_dedup.sample(frac=0.15, random_state=0).reset_index(drop=True)
        df_raw = df_raw.sample(frac=0.15, random_state=0).reset_index(drop=True)
        args.bootstrap = min(args.bootstrap, 10)
    print(f"   {len(df_dedup):,} unique bookings | canceled={int((df_dedup.event_type == 1).sum()):,} "
          f"no-show={int((df_dedup.event_type == 2).sum()):,} check-out={int((df_dedup.event_type == 0).sum()):,}")

    cat_h = [c for c in STAGE2_CAT_COLS if c != "hotel"]
    num = list(STAGE2_NUM_COLS)

    print("2. Cohort Kaplan-Meier / Aalen-Johansen curves ...")
    cohorts = cohort_curves(df_dedup)

    benchmarks, ablation, landmarks, calibration, seeds, cis, legacy = [], [], [], {}, [], {}, []
    print("3. Benchmark: DC-CRH vs Kaplan-Meier across P1/P2/P3 and both hotels ...")
    for h_label, h_name in HOTELS:
        for protocol in PROTOCOLS:
            data = df_raw if protocol.startswith("P1") else df_dedup
            sub = data[data["hotel"] == h_name].reset_index(drop=True)
            tr, te = make_split(sub, protocol)
            horizon = int(te["lead_time"].max())
            model, res, cal, (S, C1, C2, G) = fit_and_eval(tr, te, cat_h, num)
            km_res, _, _ = evaluate_curves(km_matrix(tr, te, horizon), None, None, te, G)
            km_res["fit_seconds"] = 0.0
            benchmarks.append({"hotel": h_label, "protocol": protocol, "model": "Kaplan-Meier (no-skill baseline)",
                               **add_ipa(dict(km_res), km_res)})
            benchmarks.append({"hotel": h_label, "protocol": protocol, "model": MODEL_NAME, **add_ipa(res, km_res)})
            print(f"   {h_label:12s} {protocol:22s} Ctd={res['c_index_td']:.4f} IBS={res['ibs']:.4f} "
                  f"(KM {km_res['ibs']:.4f}) ArrAUC={res['arrival_auc']:.4f} ECE={res['arrival_ece']:.4f} "
                  f"fit={res['fit_seconds']}s")

            if protocol.startswith("P3"):
                calibration[h_label] = cal
                print(f"   bootstrap CI ({args.bootstrap}) ...")
                cis[h_label] = bootstrap_ci(S, te, G, args.bootstrap)
                print(f"4. Ablation + landmark evaluation for {h_label} (P3) ...")
                ab_models = {}
                for name, kw in ABLATIONS:
                    if kw["recalibrate"]:
                        m_ab, r_ab = model, dict(res)
                    else:
                        m_ab, r_ab, _, _ = fit_and_eval(tr, te, cat_h, num, **kw)
                    ab_models[name] = m_ab
                    ablation.append({"hotel": h_label, "variant": name, **add_ipa(r_ab, km_res)})
                    print(f"     {name:52s} Ctd={r_ab['c_index_td']:.4f} IBS={r_ab['ibs']:.4f} "
                          f"ArrAUC={r_ab['arrival_auc']:.4f} ECE={r_ab['arrival_ece']:.4f}")
                lm = landmark_eval({"elapsed_only": ab_models[ABLATIONS[0][0]], "dc_crh": model}, te, model)
                for row in lm:
                    landmarks.append({"hotel": h_label, **row})
                if args.with_legacy:
                    print("   legacy baselines ...")
                    for row in legacy_baselines(tr, te, cat_h, num):
                        legacy.append({"hotel": h_label, "protocol": protocol, **row})

            if protocol.startswith("P2"):
                vals = [res]
                for seed in (1, 2):
                    tr_s, te_s = make_split(sub, protocol, seed=seed)
                    _, r_s, _, _ = fit_and_eval(tr_s, te_s, cat_h, num)
                    vals.append(r_s)
                agg = {"hotel": h_label, "protocol": protocol, "n_seeds": len(vals)}
                for k in ("c_index_td", "ibs", "arrival_auc", "auc_30d"):
                    arr = np.array([v[k] for v in vals], dtype=float)
                    agg[k] = {"mean": round(float(arr.mean()), 4), "std": round(float(arr.std(ddof=1)), 4)}
                seeds.append(agg)

    print("5. Training deployed unified DC-CRH (both hotels, P3 training data) ...")
    tr_all, te_all = make_split(df_dedup, "P3 time-based, dedup")
    deployed, dep_res, dep_cal, (S_u, _, _, G_u) = fit_and_eval(tr_all, te_all, STAGE2_CAT_COLS, num)
    km_u, _, _ = evaluate_curves(km_matrix(tr_all, te_all, int(te_all["lead_time"].max())), None, None, te_all, G_u)
    add_ipa(dep_res, km_u)
    print(f"   Unified P3 test: {dep_res}")

    sample = te_all.iloc[[0]].reset_index(drop=True)
    prof = compute_booking_profile(deployed, sample, 0)
    print(f"   sample profile: tier={prof['risk_tier']} attrition={prof['total_attrition_probability']}")

    otb_defaults = {
        h_name: {c: round(float(df_dedup.loc[df_dedup["hotel"] == h_name, c].median()), 4) for c in OTB_COLS}
        for _, h_name in HOTELS
    }
    import sklearn
    artifact = {
        "sklearn_version": sklearn.__version__,
        "model": deployed,
        "model_name": MODEL_NAME,
        "otb_defaults": otb_defaults,
        "cat_cols": STAGE2_CAT_COLS,
        "num_cols": num,
        "otb_cols": OTB_COLS,
    }
    os.makedirs("backend", exist_ok=True)
    joblib.dump(artifact, "backend/survival_pipeline.joblib", compress=3)

    summary = {
        "model_name": MODEL_NAME,
        "model_short_name": "DC-CRH",
        "evaluation_protocol": f"P3 time-based, dedup (unified model, both hotels, {len(df_dedup):,} unique bookings)",
        "competing_events": {"0": "Check-Out (censored at arrival)", "1": "Canceled", "2": "No-Show"},
        "novelties": [
            "Competing risks: cancellation and no-show modelled as separate outcomes (paper: single event).",
            "Dual-clock hazard: intervals cut on days-since-booking AND days-before-arrival, isolating the arrival day.",
            "On-the-books demand context: rooms already held for the same night and recent hotel-wide cancellation pressure, computed leakage-safe.",
            "Dynamic landmark prediction: remaining risk for a booking that is still active N days before arrival.",
            "Recency recalibration: cloglog correction of the cumulative hazard learned on the newest training bookings.",
            "Honest evaluation: deduplicated, out-of-time split, Ctd + IPCW IBS against a Kaplan-Meier baseline (IPA), calibration and bootstrap CIs.",
        ],
        "metrics": dep_res,
        "calibration_recency_params": {"a": round(deployed.cal_[0], 4), "b": round(deployed.cal_[1], 4)} if deployed.cal_ else None,
        "otb_defaults": otb_defaults,
        "dataset_summary": {
            "unique_bookings": int(len(df_dedup)),
            "canceled_count": int((df_dedup["event_type"] == 1).sum()),
            "noshow_count": int((df_dedup["event_type"] == 2).sum()),
            "checkout_count": int((df_dedup["event_type"] == 0).sum()),
            "median_days_from_booking_to_cancel": int(df_dedup.loc[df_dedup["event_type"] == 1, "duration_days"].median()),
            "median_days_before_arrival_when_canceled": int(df_dedup.loc[df_dedup["event_type"] == 1, "days_before_arrival"].median()),
            "same_day_cancellations": int(((df_dedup["event_type"] == 1) & (df_dedup["duration_days"] == 0)).sum()),
            "arrival_day_cancellations": int(((df_dedup["event_type"] == 1) & (df_dedup["days_before_arrival"] == 0)).sum()),
            "clipped_below_zero": int(df_dedup.attrs.get("clipped_below_zero", 0)),
            "clipped_above_lead_time": int(df_dedup.attrs.get("clipped_above_lead", 0)),
        },
        "quick_run": bool(args.quick),
        "trained_with": {"sklearn": __import__("sklearn").__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    with open("backend/survival_metadata.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    stage2 = {
        "summary": summary,
        "paper_comparison": PAPER,
        "benchmarks": benchmarks,
        "ablation": ablation,
        "seed_stability": seeds,
        "bootstrap_ci_p3": cis,
        "landmarks": landmarks,
        "calibration_p3": calibration,
        "deployed_calibration": dep_cal,
        "legacy_baselines": legacy,
        "cohorts": cohorts,
        "metric_notes": {
            "c_index_td": "Antolini time-dependent concordance (higher is better; 0.5 = random).",
            "ibs": "IPCW Integrated Brier Score over days 1-90 (lower is better), divided by all test rows.",
            "ipa": "1 - IBS/IBS_KM: share of the no-skill error removed (higher is better).",
            "arrival_auc": "AUC for cancel-or-no-show before arrival (fully observed outcome).",
            "arrival_ece": "Expected calibration error of P(cancel or no-show before arrival), 10 quantile bins.",
            "landmarks": "AUC of remaining risk for bookings still active N days before arrival.",
        },
    }
    for path in ["backend/data/metrics.json", "frontend/public/data/metrics.json"]:
        if not os.path.isfile(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            existing = json.load(f)
        existing["stage2"] = stage2
        with open(path, "w", encoding="utf-8") as f:
            json.dump(existing, f, indent=2)
        print(f"   updated {path}")
    print(f"Done in {(time.time() - t_all) / 60:.1f} min.")


if __name__ == "__main__":
    main()
