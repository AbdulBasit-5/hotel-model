"""Stage 2 core: time-to-cancellation data reconstruction and the DC-CRH model.

DC-CRH = Dual-Clock Competing-Risk Hazard boosting.

What is new compared with the target paper (Duong & Phan 2026, TabNet + DeepHit):
  1. Competing risks: Cancellation (event 1) and No-Show (event 2) are modelled as two
     separate outcomes instead of one generic "event".
  2. Dual clock: every booking's life is cut into intervals on TWO time scales at once,
     days since booking (elapsed clock) AND days left before arrival (countdown clock).
     Cancellations spike on fixed countdown days (arrival day, 3 days before, ...) that a
     single elapsed clock blurs for long-lead bookings.
  3. On-the-books demand context: leakage-safe features that a hotel's PMS knows at the
     moment of booking (rooms already on the books for the same night, recent hotel-wide
     cancellation pressure).
  4. Dynamic (landmark) prediction: the same model answers "this booking is still alive
     N days before arrival - what is its remaining risk now?".
Everything here uses scikit-learn only, so serving needs no extra ML libraries.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

# --------------------------------------------------------------------------------------
# Feature definitions
# --------------------------------------------------------------------------------------

# Booking-time features only (no reservation_status*, no post-booking RISKY columns)
STAGE2_CAT_COLS = [
    "hotel",
    "arrival_date_month",
    "meal",
    "country",
    "market_segment",
    "distribution_channel",
    "reserved_room_type",
    "deposit_type",
    "customer_type",
    "agent",
    "company",
]

STAGE2_NUM_COLS = [
    "lead_time",
    "arrival_date_week_number",
    "arrival_date_day_of_month",
    "stays_in_weekend_nights",
    "stays_in_week_nights",
    "adults",
    "children",
    "babies",
    "is_repeated_guest",
    "previous_cancellations",
    "previous_bookings_not_canceled",
    "adr",
    "required_car_parking_spaces",
    "total_of_special_requests",
]

# Novelty 3: on-the-books demand context (known at booking time)
OTB_COLS = [
    "otb_same_night",          # active bookings already held for the same hotel + arrival date
    "recent_cancel_rate_30d",  # hotel cancellations / new bookings in the 30 days before booking
    "recent_bookings_30d",     # hotel booking volume in the 30 days before booking
]

# Interval (time-varying) features added by the person-period expansion
INTERVAL_COLS = [
    "t_start",            # days since booking at interval start
    "t_width",            # interval length in days
    "dta_start",          # days to arrival at interval start (countdown clock)
    "dta_end",            # days to arrival at interval end
    "is_arrival_day",     # interval is the arrival day itself
    "elapsed_frac",       # share of the booking window already elapsed
]

ELAPSED_EDGES = [1, 4, 8, 15, 31, 61, 91, 181, 366]   # new interval starts on the elapsed clock
COUNTDOWN_EDGES = [90, 60, 30, 14, 7, 3, 1, 0]        # new interval starts N days before arrival

FEATURE_DISPLAY_NAMES = {
    "deposit_type": "Deposit Policy",
    "lead_time": "Booking Lead Time",
    "previous_cancellations": "Prior Cancellations",
    "previous_bookings_not_canceled": "Prior Completed Stays",
    "total_of_special_requests": "Special Requests",
    "required_car_parking_spaces": "Car Parking Request",
    "market_segment": "Market Segment",
    "distribution_channel": "Distribution Channel",
    "customer_type": "Customer Type",
    "adr": "Average Daily Rate (ADR)",
    "country": "Guest Country",
    "hotel": "Hotel Property",
    "is_repeated_guest": "Repeated Guest Status",
    "reserved_room_type": "Reserved Room Type",
    "meal": "Meal Plan",
    "agent": "Travel Agent ID",
    "company": "Corporate Company ID",
    "stays_in_week_nights": "Weeknight Stay Length",
    "stays_in_weekend_nights": "Weekend Stay Length",
    "adults": "Adult Guests",
    "children": "Children",
    "babies": "Babies",
    "arrival_date_month": "Arrival Month",
    "arrival_date_week_number": "Arrival Week",
    "arrival_date_day_of_month": "Arrival Day",
    "otb_same_night": "Rooms Already On The Books",
    "recent_cancel_rate_30d": "Hotel Cancellation Pressure (30d)",
    "recent_bookings_30d": "Hotel Booking Volume (30d)",
}

MONTH_TO_NUM = {
    m: i
    for i, m in enumerate(
        ["January", "February", "March", "April", "May", "June", "July",
         "August", "September", "October", "November", "December"],
        1,
    )
}


# --------------------------------------------------------------------------------------
# Data reconstruction
# --------------------------------------------------------------------------------------

def reconstruct_survival_dataset(csv_path: str, deduplicate: bool = True) -> pd.DataFrame:
    """Rebuild booking timelines and competing events from hotel_bookings.csv.

    Event coding: 0 = Check-Out (censored at arrival), 1 = Canceled, 2 = No-Show.
    duration_days = days from booking to the event (or to arrival for Check-Out).
    reservation_status / reservation_status_date are used ONLY to build the label.
    """
    df = pd.read_csv(csv_path)
    df = df[~df.duplicated()].copy() if deduplicate else df.copy()
    df = df.reset_index(drop=True)

    df["arrival_date"] = pd.to_datetime(
        dict(
            year=df["arrival_date_year"],
            month=df["arrival_date_month"].map(MONTH_TO_NUM),
            day=df["arrival_date_day_of_month"],
        )
    )
    df["res_status_date"] = pd.to_datetime(df["reservation_status_date"])
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")

    raw_days = (df["res_status_date"] - df["booking_date"]).dt.days.to_numpy()
    lead_arr = df["lead_time"].astype(int).to_numpy()
    status = df["reservation_status"].to_numpy()

    event_type = np.zeros(len(df), dtype=int)
    event_type[status == "Canceled"] = 1
    event_type[status == "No-Show"] = 2

    is_event = event_type > 0
    df.attrs["clipped_below_zero"] = int(np.sum(is_event & (raw_days < 0)))
    df.attrs["clipped_above_lead"] = int(np.sum(is_event & (raw_days > lead_arr)))

    duration = np.where(event_type == 0, lead_arr, np.clip(raw_days, 0, lead_arr))
    df["event_type"] = event_type
    df["event_any"] = is_event.astype(int)
    df["duration_days"] = duration.astype(int)
    df["days_before_arrival"] = (lead_arr - duration).astype(int)

    for col in ["agent", "company"]:
        df[col] = df[col].fillna(-1).astype(int).astype(str)
    for col in STAGE2_CAT_COLS:
        if col in df.columns:
            df[col] = df[col].fillna("Missing").astype(str)
    df["children"] = df["children"].fillna(0)

    add_on_the_books_features(df)
    return df


def add_on_the_books_features(df: pd.DataFrame) -> pd.DataFrame:
    """Novelty 3: leakage-safe demand-context features, computed in place.

    Each value only uses OTHER bookings' booking dates and cancellation dates that lie
    strictly before this booking's own booking date, i.e. information a property
    management system already holds when the booking arrives.
    """
    book_day = (df["booking_date"] - pd.Timestamp("2000-01-01")).dt.days.to_numpy()
    cancel_day = np.where(
        df["event_type"].to_numpy() == 1,
        book_day + df["duration_days"].to_numpy(),
        np.iinfo(np.int32).max,
    )

    otb = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby(["hotel", "arrival_date"]).indices.items():
        bd = book_day[idx]
        booked_before = np.searchsorted(np.sort(bd), bd, side="left")
        cancelled_before = np.searchsorted(np.sort(cancel_day[idx]), bd, side="left")
        otb[idx] = booked_before - cancelled_before
    df["otb_same_night"] = np.maximum(otb, 0)

    rate = np.zeros(len(df), dtype=float)
    vol = np.zeros(len(df), dtype=float)
    for _, idx in df.groupby("hotel").indices.items():
        bd = book_day[idx]
        bd_sorted = np.sort(bd)
        cd_sorted = np.sort(cancel_day[idx])
        n_book = np.searchsorted(bd_sorted, bd, side="left") - np.searchsorted(bd_sorted, bd - 30, side="left")
        n_canc = np.searchsorted(cd_sorted, bd, side="left") - np.searchsorted(cd_sorted, bd - 30, side="left")
        vol[idx] = n_book
        rate[idx] = n_canc / np.maximum(n_book, 1)
    df["recent_bookings_30d"] = vol
    df["recent_cancel_rate_30d"] = np.clip(rate, 0, 5)
    return df


# --------------------------------------------------------------------------------------
# Novelty 2: dual-clock person-period expansion
# --------------------------------------------------------------------------------------

def interval_starts(lead: np.ndarray, clock: str = "dual") -> np.ndarray:
    """Return an (n, K) array of interval start days per booking; invalid slots = -1.

    clock="elapsed": cuts only on days since booking (the conventional discrete-time model).
    clock="dual":    also cuts on days before arrival, and isolates the arrival day.
    """
    lead = np.asarray(lead, dtype=int)
    n = len(lead)
    cands = [np.zeros(n, dtype=int)]
    cands += [np.full(n, e, dtype=int) for e in ELAPSED_EDGES]
    if clock == "dual":
        cands += [lead - c for c in COUNTDOWN_EDGES]
    elif clock != "elapsed":
        raise ValueError(f"Unknown clock: {clock}")
    mat = np.stack(cands, axis=1)
    big = np.iinfo(np.int32).max
    valid = (mat >= 0) & (mat <= lead[:, None])
    mat = np.where(valid, mat, big)
    mat.sort(axis=1)
    dup = np.zeros_like(mat, dtype=bool)
    dup[:, 1:] = mat[:, 1:] == mat[:, :-1]
    mat = np.where(dup | (mat == big), -1, mat)
    # compact valid entries to the left
    order = np.argsort(mat == -1, axis=1, kind="stable")
    return np.take_along_axis(mat, order, axis=1)


def expand_person_period(
    df: pd.DataFrame,
    static_cols: list[str],
    clock: str = "dual",
    for_training: bool = True,
) -> pd.DataFrame:
    """Expand bookings into one row per (booking, time interval).

    Training rows stop at the interval holding the event; the target is 0 (survived the
    interval), 1 (cancelled in it) or 2 (no-show in it). Prediction rows cover the whole
    booking window up to and including the arrival day.
    """
    lead = df["lead_time"].astype(int).to_numpy()
    starts = interval_starts(lead, clock)
    n, k = starts.shape
    valid = starts >= 0
    nxt = np.full_like(starts, -1)
    nxt[:, :-1] = starts[:, 1:]
    ends = np.where(nxt >= 0, nxt - 1, lead[:, None])

    if for_training:
        dur = df["duration_days"].astype(int).to_numpy()
        evt = df["event_type"].astype(int).to_numpy()
        valid &= starts <= dur[:, None]

    b_idx, slot = np.nonzero(valid)
    s = starts[b_idx, slot]
    e = ends[b_idx, slot]
    lead_b = lead[b_idx]

    out = df[static_cols].iloc[b_idx].reset_index(drop=True)
    out["_booking_idx"] = b_idx
    out["t_start"] = s
    out["t_end"] = e
    out["t_width"] = e - s + 1
    out["dta_start"] = lead_b - s
    out["dta_end"] = lead_b - e
    out["is_arrival_day"] = ((s == lead_b) & (e == lead_b)).astype(int)
    out["elapsed_frac"] = s / np.maximum(lead_b, 1)
    if for_training:
        d = dur[b_idx]
        out["_target"] = np.where((d >= s) & (d <= e), evt[b_idx], 0)
    return out


def interval_label(start: int, end: int, lead: int) -> str:
    if start == end == lead:
        return "Arrival day"
    a, b = lead - start, lead - end
    if start == end:
        return f"Day {start} ({a} day{'s' if a != 1 else ''} before arrival)"
    return f"Day {start}-{end} ({a}-{b} days before arrival)"


# --------------------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------------------

class DCCRHModel:
    """Dual-Clock Competing-Risk Hazard boosting (scikit-learn HistGradientBoosting).

    One multiclass gradient-boosted classifier estimates, for every booking interval, the
    probability of [survive, cancel, no-show]. Products of these hazards give the
    survival curve and the two cumulative incidence functions (CIFs).
    """

    def __init__(self, cat_cols, num_cols, clock="dual", use_otb=True, recalibrate=True,
                 max_iter=300, learning_rate=0.08, max_leaf_nodes=31, random_state=42):
        self.cat_cols = list(cat_cols)
        self.num_cols = list(num_cols) + (list(OTB_COLS) if use_otb else [])
        self.clock = clock
        self.use_otb = use_otb
        self.recalibrate = recalibrate
        self.cal_ = None
        self.params = dict(max_iter=max_iter, learning_rate=learning_rate,
                           max_leaf_nodes=max_leaf_nodes, random_state=random_state)
        self.static_cols = self.cat_cols + self.num_cols
        self.feature_cols = self.static_cols + INTERVAL_COLS

    def _build(self):
        cat_pipe = Pipeline([
            ("imp", SimpleImputer(strategy="constant", fill_value="Missing")),
            ("enc", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan,
                                   encoded_missing_value=np.nan, max_categories=250)),
        ])
        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median"))])
        self.prep = ColumnTransformer(
            [("cat", cat_pipe, self.cat_cols), ("num", num_pipe, self.num_cols + INTERVAL_COLS)],
            remainder="drop",
        )
        n_cat = len(self.cat_cols)
        self.clf = HistGradientBoostingClassifier(
            categorical_features=list(range(n_cat)),
            early_stopping=False,
            l2_regularization=1.0,
            **self.params,
        )

    def fit(self, df: pd.DataFrame):
        """Fit the hazard model. With recalibrate=True (novelty 5, recency recalibration):
        1) fit on the oldest 85% of training arrivals, 2) learn a cloglog map
        log H_cal = a + b log H on the newest 15% (the outcome by arrival is fully observed),
        3) refit on all training data and keep (a, b). This corrects drift in the overall
        cancellation level between older and newer bookings without touching the ranking."""
        self.cal_ = None
        if self.recalibrate:
            ordered = df.sort_values("arrival_date") if "arrival_date" in df.columns else df
            k = int(len(ordered) * 0.85)
            early = ordered.iloc[:k].reset_index(drop=True)
            recent = ordered.iloc[k:].reset_index(drop=True)
            self._fit_core(early)
            s = np.clip(self.predict_arrival(recent)["survival"].to_numpy(), 1e-6, 1 - 1e-6)
            self.cal_ = _fit_cloglog(np.log(-np.log(s)), recent["event_any"].to_numpy())
            cal = self.cal_
            self.cal_ = None
            self._fit_core(df)
            self.cal_ = cal
            return self
        return self._fit_core(df)

    def _fit_core(self, df: pd.DataFrame):
        self._build()
        pp = expand_person_period(df, self.static_cols, self.clock, for_training=True)
        X = self.prep.fit_transform(pp[self.feature_cols])
        self.clf.fit(X, pp["_target"].to_numpy())
        self.n_train_rows_ = len(pp)
        # reference values for counterfactual attribution
        self.reference_ = {c: df[c].mode().iloc[0] for c in self.cat_cols}
        self.reference_.update({c: float(df[c].median()) for c in self.num_cols})
        return self

    # ---- prediction ---------------------------------------------------------------
    def predict_intervals(self, df: pd.DataFrame) -> pd.DataFrame:
        """Per-interval hazards plus survival before/after and cumulative CIFs."""
        pp = expand_person_period(df, self.static_cols, self.clock, for_training=False)
        probs = self.clf.predict_proba(self.prep.transform(pp[self.feature_cols]))
        p = np.zeros((len(pp), 3))
        p[:, self.clf.classes_.astype(int)] = probs
        p0 = np.clip(p[:, 0], 1e-9, 1.0)
        b = pp["_booking_idx"].to_numpy()
        first = np.r_[True, b[1:] != b[:-1]]
        s_after = np.exp(_group_cumsum(np.log(p0), first))
        s_before = np.where(first, 1.0, s_after / p0)
        if self.cal_ is not None:
            a, bb = self.cal_
            def _cal(s):
                h = -np.log(np.clip(s, 1e-12, 1.0))
                h = np.where(h < 1e-9, 0.0, h)  # keep S = 1 exactly at booking time
                return np.exp(-np.exp(a) * np.power(h, bb))
            s_before, s_after = _cal(s_before), _cal(s_after)
            p0 = np.clip(s_after / np.maximum(s_before, 1e-12), 0.0, 1.0)
            share = p[:, 1:] / np.maximum(p[:, 1:].sum(axis=1, keepdims=True), 1e-12)
            p = np.column_stack([p0, (1 - p0) * share[:, 0], (1 - p0) * share[:, 1]])
        res = pp[["_booking_idx", "t_start", "t_end", "dta_start", "dta_end", "is_arrival_day"]].copy()
        res["p_cancel"], res["p_noshow"] = p[:, 1], p[:, 2]
        res["s_before"], res["s_after"] = s_before, s_after
        inc1, inc2 = s_before * p[:, 1], s_before * p[:, 2]
        res["cif_cancel"] = _group_cumsum(inc1, first)
        res["cif_noshow"] = _group_cumsum(inc2, first)
        return res

    def predict_daily(self, df: pd.DataFrame, horizon: int | None = None):
        """Return S(t), CIF_cancel(t), CIF_noshow(t) on a daily grid t = 0..horizon.

        S(t) = P(booking still active at the end of day t). Hazard is spread evenly
        (constant daily rate) within an interval. After arrival the curve stays flat.
        """
        iv = self.predict_intervals(df)
        lead = df["lead_time"].astype(int).to_numpy()
        T = int(horizon if horizon is not None else lead.max())
        grid = np.arange(T + 1)
        n = len(df)
        S = np.ones((n, T + 1), dtype=np.float32)
        C1 = np.zeros((n, T + 1), dtype=np.float32)
        C2 = np.zeros((n, T + 1), dtype=np.float32)
        b = iv["_booking_idx"].to_numpy()
        s0, s1 = iv["t_start"].to_numpy(), iv["t_end"].to_numpy()
        sb, sa = iv["s_before"].to_numpy(), iv["s_after"].to_numpy()
        c1a, c2a = iv["cif_cancel"].to_numpy(), iv["cif_noshow"].to_numpy()
        c1b = c1a - sb * iv["p_cancel"].to_numpy()
        c2b = c2a - sb * iv["p_noshow"].to_numpy()
        width = s1 - s0 + 1
        for r in range(len(iv)):
            lo = s0[r]
            if lo > T:
                continue
            hi = min(s1[r], T)
            k = np.arange(1, hi - lo + 2) / width[r]
            ratio = sa[r] / max(sb[r], 1e-12)
            s_vals = sb[r] * ratio ** k
            frac = (sb[r] - s_vals) / max(sb[r] - sa[r], 1e-12)
            S[b[r], lo:hi + 1] = s_vals
            C1[b[r], lo:hi + 1] = c1b[r] + frac * (c1a[r] - c1b[r])
            C2[b[r], lo:hi + 1] = c2b[r] + frac * (c2a[r] - c2b[r])
        # flat after arrival
        for i in range(n):
            if lead[i] < T:
                S[i, lead[i] + 1:] = S[i, lead[i]]
                C1[i, lead[i] + 1:] = C1[i, lead[i]]
                C2[i, lead[i] + 1:] = C2[i, lead[i]]
        return grid, S, C1, C2

    def predict_arrival(self, df: pd.DataFrame) -> pd.DataFrame:
        """Totals at arrival: survival, CIF cancel, CIF no-show (one row per booking)."""
        iv = self.predict_intervals(df)
        last = iv.groupby("_booking_idx").tail(1).set_index("_booking_idx").sort_index()
        return pd.DataFrame({
            "survival": last["s_after"].to_numpy(),
            "cif_cancel": last["cif_cancel"].to_numpy(),
            "cif_noshow": last["cif_noshow"].to_numpy(),
        })

    def conditional_attrition(self, df: pd.DataFrame, days_before_arrival: np.ndarray) -> np.ndarray:
        """Novelty 4: P(cancel or no-show before arrival | still active N days before arrival)."""
        iv = self.predict_intervals(df)
        lead = df["lead_time"].astype(int).to_numpy()
        n_before = np.asarray(days_before_arrival, dtype=int)
        t0 = np.clip(lead - n_before, 0, lead)  # first day still at risk
        out = np.zeros(len(df))
        for bi, g in iv.groupby("_booking_idx"):
            s_end = g["s_after"].to_numpy()[-1]
            starts = g["t_start"].to_numpy()
            ends = g["t_end"].to_numpy()
            sb = g["s_before"].to_numpy()
            sa = g["s_after"].to_numpy()
            t = t0[bi]
            j = np.searchsorted(starts, t, side="right") - 1
            j = max(j, 0)
            w = ends[j] - starts[j] + 1
            k = (t - starts[j]) / w
            s_t0 = sb[j] * (sa[j] / max(sb[j], 1e-12)) ** k  # survival at start of day t
            out[bi] = 1.0 - s_end / max(s_t0, 1e-12)
        return np.clip(out, 0, 1)


def _fit_cloglog(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Fit P(event) = 1 - exp(-exp(a + b x)) by maximum likelihood (x = log cumulative hazard)."""
    from scipy.optimize import minimize

    def nll(p):
        h = np.exp(np.clip(p[0] + p[1] * x, -30, 30))
        pe = np.clip(1 - np.exp(-h), 1e-9, 1 - 1e-9)
        return -np.mean(y * np.log(pe) + (1 - y) * np.log(1 - pe))

    res = minimize(nll, [0.0, 1.0], method="L-BFGS-B", bounds=[(-5, 5), (0.2, 3.0)])
    return float(res.x[0]), float(res.x[1])


def _group_cumsum(x: np.ndarray, first: np.ndarray) -> np.ndarray:
    cum = np.cumsum(x)
    idx = np.maximum.accumulate(np.where(first, np.arange(len(x)), 0))
    base = np.where(idx > 0, cum[idx - 1], 0.0)
    return cum - base


# --------------------------------------------------------------------------------------
# Per-booking profile for the API / dashboard
# --------------------------------------------------------------------------------------

def compute_booking_profile(model: DCCRHModel, booking: pd.DataFrame, days_elapsed: int = 0) -> dict:
    """Survival curve, competing-risk CIFs, conditional risk and timing for ONE booking."""
    iv = model.predict_intervals(booking).reset_index(drop=True)
    lead = int(booking["lead_time"].iloc[0])
    t0 = int(np.clip(days_elapsed, 0, lead))

    starts, ends = iv["t_start"].to_numpy(), iv["t_end"].to_numpy()
    sb, sa = iv["s_before"].to_numpy(), iv["s_after"].to_numpy()
    c1, c2 = iv["cif_cancel"].to_numpy(), iv["cif_noshow"].to_numpy()
    pc, pn = iv["p_cancel"].to_numpy(), iv["p_noshow"].to_numpy()

    # survival and CIFs at the START of day t0 (before that day's hazard)
    j = max(int(np.searchsorted(starts, t0, side="right") - 1), 0)
    k = (t0 - starts[j]) / (ends[j] - starts[j] + 1)
    s_t0 = sb[j] * (sa[j] / max(sb[j], 1e-12)) ** k
    frac = (sb[j] - s_t0) / max(sb[j] - sa[j], 1e-12)
    c1_prev = c1[j] - sb[j] * pc[j]
    c2_prev = c2[j] - sb[j] * pn[j]
    c1_t0 = c1_prev + frac * (c1[j] - c1_prev)
    c2_t0 = c2_prev + frac * (c2[j] - c2_prev)
    s_t0 = max(s_t0, 1e-9)

    s_end, c1_end, c2_end = sa[-1], c1[-1], c2[-1]
    cond_attr = float(np.clip(1 - s_end / s_t0, 0, 1))
    cond_cancel = float(np.clip((c1_end - c1_t0) / s_t0, 0, 1))
    cond_noshow = float(np.clip((c2_end - c2_t0) / s_t0, 0, 1))

    curve = [{
        "day_from_booking": t0,
        "days_before_arrival": lead - t0,
        "conditional_survival": 1.0,
        "conditional_cancel_cif": 0.0,
        "conditional_noshow_cif": 0.0,
        "unconditional_survival": round(float(s_t0), 4),
    }]
    bins = []
    for i in range(len(iv)):
        width = ends[i] - starts[i] + 1
        bins.append({
            "label": interval_label(int(starts[i]), int(ends[i]), lead),
            "start_day": int(starts[i]),
            "end_day": int(ends[i]),
            "days_before_arrival_start": int(lead - starts[i]),
            "survival_prob": round(float(sa[i]), 4),
            "cancel_cif": round(float(c1[i]), 4),
            "noshow_cif": round(float(c2[i]), 4),
            "interval_cancel_hazard": round(float(pc[i]), 4),
            "interval_noshow_hazard": round(float(pn[i]), 4),
            "daily_cancel_hazard": round(float(pc[i] / width), 5),
        })
        if ends[i] >= t0 and (ends[i] > t0 or len(curve) == 1):
            curve.append({
                "day_from_booking": int(ends[i]),
                "days_before_arrival": int(lead - ends[i]),
                "conditional_survival": round(float(np.clip(sa[i] / s_t0, 0, 1)), 4),
                "conditional_cancel_cif": round(float(np.clip((c1[i] - c1_t0) / s_t0, 0, 1)), 4),
                "conditional_noshow_cif": round(float(np.clip((c2[i] - c2_t0) / s_t0, 0, 1)), 4),
                "unconditional_survival": round(float(sa[i]), 4),
            })

    # timing of a cancellation, conditional on it happening after t0
    days = np.array([p["day_from_booking"] for p in curve], dtype=float)
    cc = np.array([p["conditional_cancel_cif"] for p in curve], dtype=float)
    expected = median = q25 = q75 = None
    if cond_cancel > 1e-4 and len(curve) >= 2 and cc[-1] > 0:
        cn = cc / cc[-1]
        # within-interval mass placed at the interval midpoint
        mids = 0.5 * (days[:-1] + days[1:])
        mass = np.diff(cn)
        expected = int(round(float(np.sum(mass * mids))))
        q25 = int(round(float(np.interp(0.25, cn, days))))
        median = int(round(float(np.interp(0.50, cn, days))))
        q75 = int(round(float(np.interp(0.75, cn, days))))

    remaining = [b for b in bins if b["end_day"] >= t0]
    peak = max(remaining, key=lambda b: b["daily_cancel_hazard"]) if remaining else None
    peak_window = None
    if peak:
        peak_window = {
            "label": peak["label"],
            "start_day": max(t0, peak["start_day"]),
            "end_day": peak["end_day"],
            "daily_hazard_pct": round(peak["daily_cancel_hazard"] * 100, 2),
        }

    if cond_attr >= 0.60:
        tier = "HIGH"
        target = q25 if q25 is not None else t0
        action_tpl = ("High attrition trajectory ({p}% remaining risk). Trigger deposit lock / automated "
                      "re-confirmation around Day {d} ({o} days before check-in), ahead of the peak-risk window.")
    elif cond_attr >= 0.30:
        tier = "MEDIUM"
        target = median if median is not None else max(t0, lead // 2)
        action_tpl = ("Moderate attrition risk ({p}% remaining). Schedule a pre-arrival engagement touchpoint "
                      "by Day {d} ({o} days before arrival).")
    else:
        tier = "LOW"
        target = max(t0, lead - 2)
        action_tpl = ("High retention trajectory ({s}% survival to check-in). A standard reminder {o} days "
                      "before arrival is enough.")
    iday = int(max(t0, min(lead, target)))
    days_out = lead - iday
    action = action_tpl.format(p=round(cond_attr * 100, 1), d=iday, o=days_out,
                               s=round((1 - cond_attr) * 100, 1))

    return {
        "lead_time": lead,
        "days_elapsed": t0,
        "days_remaining": lead - t0,
        "risk_tier": tier,
        "survival_to_arrival": round(1 - cond_attr, 4),
        "total_attrition_probability": round(cond_attr, 4),
        "early_cancel_probability": round(cond_cancel, 4),
        "noshow_probability": round(cond_noshow, 4),
        "unconditional_cancel_probability": round(float(c1_end), 4),
        "unconditional_noshow_probability": round(float(c2_end), 4),
        "expected_cancel_day_from_booking": expected,
        "median_cancel_day_from_booking": median,
        "cancel_iqr_days_from_booking": [q25, q75] if q25 is not None else None,
        "expected_days_before_arrival": lead - expected if expected is not None else None,
        "median_days_before_arrival": lead - median if median is not None else None,
        "peak_hazard_window": peak_window,
        "optimal_intervention_day": iday,
        "optimal_intervention_days_before_arrival": days_out,
        "intervention_recommendation": action,
        "curve": curve,
        "bins": bins,
    }


def counterfactual_attributions(model: DCCRHModel, booking: pd.DataFrame, days_elapsed: int = 0,
                                top_k: int = 6) -> list[dict]:
    """Model-agnostic attribution: how much the remaining attrition risk changes when one
    feature is reset to its typical (training median / mode) value. Not SHAP values."""
    base = compute_booking_profile(model, booking, days_elapsed)["total_attrition_probability"]
    variants, names = [], []
    for col in model.static_cols:
        if col in ("lead_time",):
            continue  # changing lead_time changes the timeline itself
        ref = model.reference_.get(col)
        cur = booking[col].iloc[0]
        if ref is None or str(ref) == str(cur):
            continue
        alt = booking.copy()
        alt[col] = ref
        variants.append(alt)
        names.append((col, cur, ref))
    if not variants:
        return []
    batch = pd.concat(variants, ignore_index=True)
    lead = booking["lead_time"].iloc[0]
    cond = model.conditional_attrition(batch, np.full(len(batch), lead - min(days_elapsed, lead)))
    out = []
    for (col, cur, ref), alt_risk in zip(names, cond):
        delta = base - float(alt_risk)  # >0 means this feature value raises risk
        label = FEATURE_DISPLAY_NAMES.get(col, col.replace("_", " ").title())
        out.append({
            "feature": col,
            "label": f"{label}: {cur}",
            "delta_probability": round(delta, 4),
            "direction": "risk" if delta > 0.005 else ("safe" if delta < -0.005 else "neutral"),
            "impact": f"{'+' if delta >= 0 else ''}{delta * 100:.1f} pts",
            "detail": (f"Compared with a typical value ({ref}), this raises remaining attrition risk by {delta * 100:.1f} points."
                       if delta >= 0 else
                       f"Compared with a typical value ({ref}), this lowers remaining attrition risk by {abs(delta) * 100:.1f} points."),
        })
    out.sort(key=lambda r: abs(r["delta_probability"]), reverse=True)
    return out[:top_k]
