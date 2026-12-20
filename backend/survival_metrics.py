"""Survival evaluation metrics for Stage 2 (pure NumPy / scikit-learn).

* Antolini time-dependent concordance (Ctd) - the C-index DeepHit-style papers report.
* IPCW Brier score and Integrated Brier Score (Graf et al. 1999), divided by ALL test rows.
* IPA = 1 - IBS_model / IBS_KaplanMeier (share of no-skill error removed).
* Cumulative/dynamic time-dependent AUC with IPCW case weights.
* Arrival-outcome AUCs and calibration (outcome by arrival is fully observed, no censoring).
* Landmark (dynamic) AUC: remaining risk for bookings still active N days before arrival.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy 1.x and 2.x

IBS_HORIZONS = [1, 7, 14, 30, 60, 90]
AUC_HORIZONS = [7, 30, 90]
LANDMARKS = [60, 30, 14, 7, 3]


def kaplan_meier(durations: np.ndarray, events: np.ndarray, horizon: int) -> np.ndarray:
    """KM survival P(T > t) on daily grid t = 0..horizon (events counted at end of day)."""
    d = np.asarray(durations, dtype=int)
    e = np.asarray(events, dtype=int)
    n_event = np.bincount(d[e == 1], minlength=horizon + 1)[: horizon + 1]
    n_leave = np.bincount(d, minlength=horizon + 1)[: horizon + 1]
    at_risk = len(d) - np.r_[0, np.cumsum(n_leave)[:-1]]
    haz = np.where(at_risk > 0, n_event / np.maximum(at_risk, 1), 0.0)
    return np.cumprod(1 - haz)


class CensoringModel:
    """G(t) = P(C > t): Kaplan-Meier of censoring times fitted on the TRAINING set."""

    def __init__(self, dur_train, event_train, horizon: int, floor: float = 0.02):
        self.g = kaplan_meier(dur_train, 1 - np.asarray(event_train), horizon)
        self.floor = floor
        self.horizon = horizon

    def at(self, t):
        t = np.clip(np.asarray(t, dtype=int), -1, self.horizon)
        vals = np.where(t < 0, 1.0, self.g[np.maximum(t, 0)])
        return np.maximum(vals, self.floor)


def ctd_antolini(S: np.ndarray, dur: np.ndarray, evt: np.ndarray) -> float:
    """Antolini et al. (2005) time-dependent concordance.

    Pair (i, j) is comparable when T_i < T_j and i had the event (or T_i == T_j and j censored).
    Concordant when S_i(T_i) < S_j(T_i). Ties in prediction count 0.5.
    """
    dur = np.asarray(dur, dtype=int)
    evt = np.asarray(evt, dtype=int)
    conc = 0.0
    total = 0.0
    order = np.argsort(dur)
    dur_sorted = dur[order]
    for t in np.unique(dur[evt == 1]):
        cases = np.flatnonzero((dur == t) & (evt == 1))
        lo = np.searchsorted(dur_sorted, t, side="right")
        ctrl = order[lo:]
        tied_cens = np.flatnonzero((dur == t) & (evt == 0))
        ctrl = np.concatenate([ctrl, tied_cens])
        if len(ctrl) == 0:
            continue
        col = S[:, min(t, S.shape[1] - 1)]
        ctrl_vals = np.sort(col[ctrl])
        case_vals = col[cases]
        greater = len(ctrl_vals) - np.searchsorted(ctrl_vals, case_vals, side="right")
        equal = np.searchsorted(ctrl_vals, case_vals, side="right") - np.searchsorted(ctrl_vals, case_vals, side="left")
        conc += float(np.sum(greater) + 0.5 * np.sum(equal))
        total += float(len(cases) * len(ctrl_vals))
    return conc / total if total > 0 else float("nan")


def ipcw_brier(S: np.ndarray, dur, evt, G: CensoringModel, horizons=IBS_HORIZONS) -> dict:
    dur = np.asarray(dur, dtype=int)
    evt = np.asarray(evt, dtype=int)
    n = len(dur)
    g_case = G.at(dur - 1)
    out = {}
    for t in horizons:
        s_t = S[:, min(t, S.shape[1] - 1)].astype(float)
        case = (dur <= t) & (evt == 1)
        ctrl = dur > t
        err = np.zeros(n)
        err[case] = s_t[case] ** 2 / g_case[case]
        err[ctrl] = (1 - s_t[ctrl]) ** 2 / G.at(t)
        out[t] = float(err.sum() / n)
    return out


def integrated_brier(bs_by_t: dict) -> float:
    ts = np.array(sorted(bs_by_t))
    vals = np.array([bs_by_t[t] for t in ts])
    return float(_trapezoid(vals, ts) / (ts[-1] - ts[0]))


def td_auc(S: np.ndarray, dur, evt, G: CensoringModel, horizons=AUC_HORIZONS) -> dict:
    dur = np.asarray(dur, dtype=int)
    evt = np.asarray(evt, dtype=int)
    out = {}
    for t in horizons:
        case = (dur <= t) & (evt == 1)
        ctrl = dur > t
        if case.sum() < 15 or ctrl.sum() < 15:
            out[f"auc_{t}d"] = None
            continue
        m = case | ctrl
        w = np.where(case, 1.0 / G.at(dur - 1), 1.0)[m]
        risk = 1 - S[m, min(t, S.shape[1] - 1)]
        out[f"auc_{t}d"] = round(float(roc_auc_score(case[m].astype(int), risk, sample_weight=w)), 4)
    return out


def calibration_table(prob: np.ndarray, label: np.ndarray, n_bins: int = 10) -> dict:
    prob = np.asarray(prob, dtype=float)
    label = np.asarray(label, dtype=int)
    edges = np.quantile(prob, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, prob, side="right") - 1, 0, n_bins - 1)
    rows, ece = [], 0.0
    for b in range(n_bins):
        m = idx == b
        if not m.any():
            continue
        p_mean, o_mean = float(prob[m].mean()), float(label[m].mean())
        ece += m.mean() * abs(p_mean - o_mean)
        rows.append({"bin": b + 1, "predicted": round(p_mean, 4), "observed": round(o_mean, 4), "n": int(m.sum())})
    return {"ece": round(float(ece), 4), "brier": round(float(brier_score_loss(label, prob)), 4), "bins": rows}


def landmark_mask(df, n_before: int) -> np.ndarray:
    """Bookings still active at the start of day (lead - n_before), with lead >= n_before."""
    lead = df["lead_time"].to_numpy()
    dur = df["duration_days"].to_numpy()
    evt = df["event_any"].to_numpy()
    t0 = lead - n_before
    return (lead >= n_before) & ((evt == 0) | (dur >= t0))


def safe_auc(y, s):
    y = np.asarray(y)
    if y.min() == y.max():
        return None
    return round(float(roc_auc_score(y, s)), 4)


def evaluate_curves(S, C1, C2, test_df, G: CensoringModel) -> dict:
    """All whole-curve metrics for a model that outputs daily S/CIF matrices."""
    dur = test_df["duration_days"].to_numpy()
    evt = test_df["event_any"].to_numpy()
    etype = test_df["event_type"].to_numpy()
    lead = test_df["lead_time"].to_numpy().astype(int)
    rows = np.arange(len(lead))
    s_arr = S[rows, np.minimum(lead, S.shape[1] - 1)].astype(float)
    c1_arr = C1[rows, np.minimum(lead, C1.shape[1] - 1)].astype(float) if C1 is not None else 1 - s_arr
    c2_arr = C2[rows, np.minimum(lead, C2.shape[1] - 1)].astype(float) if C2 is not None else None

    bs = ipcw_brier(S, dur, evt, G)
    res = {
        "c_index_td": round(ctd_antolini(S, dur, evt), 4),
        "ibs": round(integrated_brier(bs), 4),
        "brier_30d": round(bs[30], 4),
        "arrival_auc": safe_auc(evt, 1 - s_arr),
        "cancel_auc": safe_auc((etype == 1).astype(int), c1_arr),
        "noshow_auc": safe_auc((etype == 2).astype(int), c2_arr) if c2_arr is not None else None,
        **td_auc(S, dur, evt, G),
    }
    cal = calibration_table(1 - s_arr, evt)
    res["arrival_ece"] = cal["ece"]
    res["arrival_brier"] = cal["brier"]
    return res, cal, 1 - s_arr
