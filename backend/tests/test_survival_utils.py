"""Unit tests for the Stage 2 DC-CRH model and survival metrics (fast, synthetic data)."""

import numpy as np
import pandas as pd
import pytest

from backend.survival_metrics import (
    CensoringModel,
    calibration_table,
    ctd_antolini,
    ipcw_brier,
    kaplan_meier,
    landmark_mask,
)
from backend.survival_utils import (
    OTB_COLS,
    STAGE2_CAT_COLS,
    STAGE2_NUM_COLS,
    DCCRHModel,
    add_on_the_books_features,
    compute_booking_profile,
    counterfactual_attributions,
    expand_person_period,
    interval_starts,
)


def synthetic_bookings(n=600, seed=0):
    rng = np.random.default_rng(seed)
    lead = rng.integers(0, 200, n)
    deposit = rng.choice(["No Deposit", "Non Refund"], n, p=[0.8, 0.2])
    p_cancel = np.where(deposit == "Non Refund", 0.7, 0.25)
    u = rng.random(n)
    event = np.where(u < p_cancel, 1, np.where(u < p_cancel + 0.02, 2, 0))
    dur = np.where(event == 1, (rng.random(n) * (lead + 1)).astype(int), lead)
    arrival = pd.Timestamp("2016-01-01") + pd.to_timedelta(rng.integers(0, 365, n), unit="D")
    df = pd.DataFrame({
        "hotel": rng.choice(["City Hotel", "Resort Hotel"], n),
        "arrival_date_month": arrival.month_name(),
        "meal": "BB", "country": rng.choice(["PRT", "GBR", "FRA"], n),
        "market_segment": rng.choice(["Online TA", "Direct"], n),
        "distribution_channel": "TA/TO", "reserved_room_type": "A",
        "deposit_type": deposit, "customer_type": "Transient", "agent": "9", "company": "-1",
        "lead_time": lead, "arrival_date_week_number": arrival.isocalendar().week.to_numpy(),
        "arrival_date_day_of_month": arrival.day, "stays_in_weekend_nights": 1, "stays_in_week_nights": 2,
        "adults": 2, "children": 0, "babies": 0, "is_repeated_guest": 0, "previous_cancellations": 0,
        "previous_bookings_not_canceled": 0, "adr": rng.normal(100, 20, n).round(2),
        "required_car_parking_spaces": 0, "total_of_special_requests": rng.integers(0, 3, n),
        "event_type": event, "event_any": (event > 0).astype(int), "duration_days": dur,
        "arrival_date": arrival,
    })
    df["days_before_arrival"] = df["lead_time"] - df["duration_days"]
    df["booking_date"] = df["arrival_date"] - pd.to_timedelta(df["lead_time"], unit="D")
    add_on_the_books_features(df)
    return df


@pytest.fixture(scope="module")
def data():
    return synthetic_bookings()


@pytest.fixture(scope="module")
def model(data):
    return DCCRHModel(STAGE2_CAT_COLS, STAGE2_NUM_COLS, max_iter=25).fit(data)


def test_interval_starts_dual_clock_isolates_arrival_day():
    starts = interval_starts(np.array([0, 10, 120]), "dual")
    for lead, row in zip([0, 10, 120], starts):
        valid = row[row >= 0]
        assert valid[0] == 0
        assert np.all(np.diff(valid) > 0)            # strictly increasing, no duplicates
        assert valid[-1] == lead                     # arrival day is its own interval
    row = starts[2][starts[2] >= 0]
    assert 120 - 7 in row and 120 - 3 in row         # countdown cut points present


def test_interval_starts_elapsed_clock_has_no_countdown_cuts():
    row = interval_starts(np.array([120]), "elapsed")[0]
    assert set(row[row >= 0]) == {0, 1, 4, 8, 15, 31, 61, 91}


def test_person_period_targets(data):
    pp = expand_person_period(data, STAGE2_CAT_COLS + STAGE2_NUM_COLS, "dual", for_training=True)
    per = pp.groupby("_booking_idx")["_target"]
    assert (per.apply(lambda s: (s > 0).sum()) <= 1).all()     # at most one event row per booking
    events = pp[pp["_target"] > 0]
    bidx = events["_booking_idx"].to_numpy()
    d = data["duration_days"].to_numpy()[bidx]
    assert np.all((events["t_start"].to_numpy() <= d) & (d <= events["t_end"].to_numpy()))
    assert np.array_equal(events["_target"].to_numpy(), data["event_type"].to_numpy()[bidx])
    # every booking with an event contributes exactly one positive row
    assert len(events) == int(data["event_any"].sum())


def test_otb_features_are_non_negative(data):
    for c in OTB_COLS:
        assert (data[c] >= 0).all()


def test_predicted_curves_are_valid(model, data):
    sample = data.head(40).reset_index(drop=True)
    _, S, C1, C2 = model.predict_daily(sample, horizon=210)
    assert np.all(np.diff(S, axis=1) <= 1e-6)                 # survival never increases
    assert np.all(S >= 0) and np.all(S <= 1)
    assert np.allclose(S + C1 + C2, 1.0, atol=1e-4)           # mass is conserved
    arr = model.predict_arrival(sample)
    assert np.allclose(arr.sum(axis=1), 1.0, atol=1e-4)


def test_recalibration_parameters_learned(model):
    assert model.cal_ is not None
    a, b = model.cal_
    assert 0.2 <= b <= 3.0


def test_profile_conditional_logic(model, data):
    booking = data[data["lead_time"] > 30].head(1).reset_index(drop=True)
    lead = int(booking["lead_time"].iloc[0])
    p0 = compute_booking_profile(model, booking, 0)
    p_mid = compute_booking_profile(model, booking, lead // 2)
    p_end = compute_booking_profile(model, booking, lead)
    for p in (p0, p_mid, p_end):
        assert 0 <= p["total_attrition_probability"] <= 1
        assert p["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
        assert abs(p["early_cancel_probability"] + p["noshow_probability"] - p["total_attrition_probability"]) < 1e-3
    assert p_end["days_remaining"] == 0
    assert p_end["early_cancel_probability"] <= p0["early_cancel_probability"] + 1e-6
    assert p0["curve"][0]["conditional_survival"] == 1.0


def test_conditional_attrition_matches_profile(model, data):
    booking = data[data["lead_time"] > 30].head(1).reset_index(drop=True)
    lead = int(booking["lead_time"].iloc[0])
    p = compute_booking_profile(model, booking, lead - 14)
    c = model.conditional_attrition(booking, np.array([14]))[0]
    assert abs(p["total_attrition_probability"] - c) < 1e-3


def test_counterfactual_attributions(model, data):
    booking = data[data["deposit_type"] == "Non Refund"].head(1).reset_index(drop=True)
    factors = counterfactual_attributions(model, booking)
    assert isinstance(factors, list)
    for f in factors:
        assert {"feature", "label", "delta_probability", "direction"} <= set(f)


# ---- metrics --------------------------------------------------------------------------

def test_kaplan_meier_no_censoring_matches_empirical():
    dur = np.array([1, 2, 2, 3, 5])
    evt = np.ones(5, dtype=int)
    km = kaplan_meier(dur, evt, 5)
    assert km[0] == 1.0 and abs(km[2] - 0.4) < 1e-9 and km[5] == 0.0


def test_ctd_perfect_and_random():
    dur = np.array([1, 2, 3, 4])
    evt = np.array([1, 1, 1, 0])
    grid = np.arange(6)
    perfect = np.array([np.exp(-grid / s) for s in (0.5, 1, 2, 50)])
    assert ctd_antolini(perfect, dur, evt) == 1.0
    flat = np.ones((4, 6)) * 0.5
    assert ctd_antolini(flat, dur, evt) == 0.5


def test_brier_divides_by_all_rows():
    dur = np.array([10, 10, 10, 10])
    evt = np.zeros(4, dtype=int)
    G = CensoringModel(dur, evt, 20)
    S = np.ones((4, 21))
    assert ipcw_brier(S, dur, evt, G, horizons=[5])[5] == 0.0
    S_bad = np.zeros((4, 21))
    assert abs(ipcw_brier(S_bad, dur, evt, G, horizons=[5])[5] - 1.0) < 1e-9


def test_calibration_table_perfect():
    p = np.repeat([0.1, 0.9], 50)
    y = np.r_[np.r_[np.ones(5), np.zeros(45)], np.r_[np.ones(45), np.zeros(5)]].astype(int)
    assert calibration_table(p, y, n_bins=2)["ece"] < 1e-9


def test_landmark_mask(data):
    m = landmark_mask(data, 7)
    sub = data[m]
    assert (sub["lead_time"] >= 7).all()
    t0 = sub["lead_time"] - 7
    assert ((sub["event_any"] == 0) | (sub["duration_days"] >= t0)).all()
