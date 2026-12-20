"""Export trained scikit-learn pipelines to compact JSON artifacts for the pure-PHP backend.

Reads:
  - backend/model_pipeline.joblib   -> backend/data/stage1_model.json
  - backend/survival_pipeline.joblib -> backend/data/stage2_model.json

And verifies numerical parity between scikit-learn and the exported JSON tree walker.
"""

from __future__ import annotations

import json
import math
import os
import sys
import joblib
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from backend.survival_utils import (  # noqa: E402
    COUNTDOWN_EDGES,
    ELAPSED_EDGES,
    INTERVAL_COLS,
    OTB_COLS,
    compute_booking_profile,
    counterfactual_attributions,
)

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BACKEND_DIR, "data")


def _export_tree(tree_predictor):
    """Convert a sklearn TreePredictor to a compact JSON-serializable structure.

    Each node is encoded as:
      - Leaf:             [float(value)]
      - Numeric split:    [int(feature_idx), float(num_threshold), int(missing_go_to_left), int(left), int(right)]
      - Categorical split:[int(feature_idx), int(bitset_idx), int(missing_go_to_left), int(left), int(right), 1]
    """
    nodes = tree_predictor.nodes
    out_nodes = []
    for n in nodes:
        if int(n["is_leaf"]) == 1:
            out_nodes.append([float(n["value"])])
        elif int(n["is_categorical"]) == 1:
            out_nodes.append([
                int(n["feature_idx"]),
                int(n["bitset_idx"]),
                int(n["missing_go_to_left"]),
                int(n["left"]),
                int(n["right"]),
                1,
            ])
        else:
            out_nodes.append([
                int(n["feature_idx"]),
                float(n["num_threshold"]),
                int(n["missing_go_to_left"]),
                int(n["left"]),
                int(n["right"]),
            ])

    bitsets = []
    if len(tree_predictor.raw_left_cat_bitsets) > 0:
        bitsets = [[int(w) for w in row] for row in tree_predictor.raw_left_cat_bitsets]

    return {"n": out_nodes, "b": bitsets} if bitsets else {"n": out_nodes}


def _export_encoder_map(encoder, col_idx: int) -> dict[str, int]:
    """Flatten OrdinalEncoder (+ optional infrequent mapping) to a direct string -> int map."""
    cats = encoder.categories_[col_idx]
    infreq_map = None
    if getattr(encoder, "_infrequent_enabled", False):
        maps = getattr(encoder, "_default_to_infrequent_mappings", None)
        if maps is not None and maps[col_idx] is not None:
            infreq_map = maps[col_idx]
    result = {}
    for raw_code, cat_val in enumerate(cats):
        code = int(infreq_map[raw_code]) if infreq_map is not None else int(raw_code)
        result[str(cat_val)] = code
    return result


def export_stage1():
    path = os.path.join(BACKEND_DIR, "model_pipeline.joblib")
    out_path = os.path.join(DATA_DIR, "stage1_model.json")
    pipe = joblib.load(path)
    pre = pipe.named_steps["preprocessor"]
    clf = pipe.named_steps["classifier"]

    cat_pipe = pre.named_transformers_["cat"]
    num_pipe = pre.named_transformers_["num"]
    cat_cols = list(pre.transformers_[0][2])
    num_cols = list(pre.transformers_[1][2])
    cat_imp_fill = str(cat_pipe.named_steps["imputer"].fill_value)
    cat_enc = cat_pipe.named_steps["encoder"]
    cat_maps = {col: _export_encoder_map(cat_enc, i) for i, col in enumerate(cat_cols)}
    cat_unknown = float(cat_enc.unknown_value) if not (
        isinstance(cat_enc.unknown_value, float) and math.isnan(cat_enc.unknown_value)
    ) else None
    num_medians = [float(x) for x in num_pipe.named_steps["imputer"].statistics_]

    trees = [[_export_tree(t) for t in it] for it in clf._predictors]
    baseline = [float(x) for x in np.asarray(clf._baseline_prediction).ravel()]

    artifact = {
        "model_type": "HistGradientBoostingClassifier",
        "link": "logit",
        "classes": [int(c) for c in clf.classes_],
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "cat_fill_value": cat_imp_fill,
        "cat_unknown_value": cat_unknown,
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "baseline": baseline,
        "trees": trees,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported Stage 1 -> {out_path} ({size_kb:.1f} KB)")
    return pipe, artifact


def export_stage2():
    path = os.path.join(BACKEND_DIR, "survival_pipeline.joblib")
    out_path = os.path.join(DATA_DIR, "stage2_model.json")
    bundle = joblib.load(path)
    model = bundle["model"]
    pre = model.prep
    clf = model.clf

    cat_pipe = pre.named_transformers_["cat"]
    num_pipe = pre.named_transformers_["num"]
    cat_cols = list(model.cat_cols)
    num_cols = list(model.num_cols)
    cat_imp_fill = str(cat_pipe.named_steps["imp"].fill_value)
    cat_enc = cat_pipe.named_steps["enc"]
    cat_maps = {col: _export_encoder_map(cat_enc, i) for i, col in enumerate(cat_cols)}
    cat_unknown = float(cat_enc.unknown_value) if not (
        isinstance(cat_enc.unknown_value, float) and math.isnan(cat_enc.unknown_value)
    ) else None
    num_medians = [float(x) for x in num_pipe.named_steps["imp"].statistics_]

    trees = [[_export_tree(t) for t in it] for it in clf._predictors]
    baseline = [float(x) for x in np.asarray(clf._baseline_prediction).ravel()]

    reference = {}
    for k, v in model.reference_.items():
        reference[k] = float(v) if isinstance(v, (int, float, np.number)) else str(v)

    artifact = {
        "model_type": "DCCRHModel",
        "model_name": bundle.get("model_name", "DC-CRH"),
        "link": "multinomial_logit",
        "clock": model.clock,
        "use_otb": bool(model.use_otb),
        "classes": [int(c) for c in clf.classes_],
        "cat_cols": cat_cols,
        "num_cols": num_cols,
        "otb_cols": list(OTB_COLS),
        "interval_cols": list(INTERVAL_COLS),
        "elapsed_edges": [int(x) for x in ELAPSED_EDGES],
        "countdown_edges": [int(x) for x in COUNTDOWN_EDGES],
        "cat_fill_value": cat_imp_fill,
        "cat_unknown_value": cat_unknown,
        "cat_maps": cat_maps,
        "num_medians": num_medians,
        "baseline": baseline,
        "cal": [float(model.cal_[0]), float(model.cal_[1])] if model.cal_ is not None else None,
        "reference": reference,
        "otb_defaults": bundle.get("otb_defaults", {}),
        "trees": trees,
    }

    os.makedirs(DATA_DIR, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifact, f, separators=(",", ":"))
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Exported Stage 2 -> {out_path} ({size_kb:.1f} KB)")
    return bundle, artifact


def _walk_tree(tree: dict, x: list[float | None]) -> float:
    nodes = tree["n"]
    bitsets = tree.get("b")
    idx = 0
    while True:
        node = nodes[idx]
        if len(node) == 1:
            return node[0]
        fidx = node[0]
        val = x[fidx]
        if val is None or (isinstance(val, float) and math.isnan(val)):
            idx = node[3] if node[2] == 1 else node[4]
        elif len(node) == 6:
            # Categorical bitset split
            cat_code = int(val)
            if cat_code < 0 or cat_code >= 256:
                idx = node[4]
            else:
                word = bitsets[node[1]][cat_code >> 5]
                in_left = ((word >> (cat_code & 31)) & 1) != 0
                idx = node[3] if in_left else node[4]
        else:
            idx = node[3] if val <= node[1] else node[4]


def _encode_row(art: dict, row: dict) -> list[float | None]:
    vec: list[float | None] = []
    fill = art["cat_fill_value"]
    unk = art["cat_unknown_value"]
    for col in art["cat_cols"]:
        raw = row.get(col)
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            key = fill
        else:
            key = str(raw)
        if key in art["cat_maps"][col]:
            vec.append(float(art["cat_maps"][col][key]))
        else:
            vec.append(unk)
    num_order = art["num_cols"] + art.get("interval_cols", [])
    for i, col in enumerate(num_order):
        raw = row.get(col)
        if raw is None or (isinstance(raw, float) and math.isnan(raw)):
            vec.append(art["num_medians"][i])
        else:
            vec.append(float(raw))
    return vec


def _predict_stage1_json(art: dict, row: dict) -> float:
    x = _encode_row(art, row)
    raw = art["baseline"][0]
    for it in art["trees"]:
        raw += _walk_tree(it[0], x)
    return 1.0 / (1.0 + math.exp(-raw))


def _predict_stage2_raw_probs(art: dict, row: dict) -> list[float]:
    x = _encode_row(art, row)
    scores = list(art["baseline"])
    for it in art["trees"]:
        for c_idx, tree in enumerate(it):
            scores[c_idx] += _walk_tree(tree, x)
    m = max(scores)
    exps = [math.exp(s - m) for s in scores]
    total = sum(exps)
    return [e / total for e in exps]


def verify(s1_pipe, s1_art, s2_bundle, s2_art):
    test_rows = [
        {
            "hotel": "City Hotel", "lead_time": 90, "arrival_date_month": "July",
            "arrival_date_week_number": 27, "arrival_date_day_of_month": 5,
            "stays_in_weekend_nights": 2, "stays_in_week_nights": 3,
            "adults": 2, "children": 0, "babies": 0, "meal": "BB", "country": "PRT",
            "market_segment": "Online TA", "distribution_channel": "TA/TO",
            "is_repeated_guest": 0, "previous_cancellations": 0,
            "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
            "assigned_room_type": "A", "booking_changes": 0, "deposit_type": "No Deposit",
            "agent": "9", "company": "-1", "days_in_waiting_list": 0,
            "customer_type": "Transient", "adr": 105.0,
            "required_car_parking_spaces": 0, "total_of_special_requests": 1,
        },
        {
            "hotel": "Resort Hotel", "lead_time": 0, "arrival_date_month": "December",
            "arrival_date_week_number": 50, "arrival_date_day_of_month": 15,
            "stays_in_weekend_nights": 0, "stays_in_week_nights": 1,
            "adults": 1, "children": 0, "babies": 0, "meal": "HB", "country": "ZZZ_UNKNOWN",
            "market_segment": "Direct", "distribution_channel": "Direct",
            "is_repeated_guest": 1, "previous_cancellations": 0,
            "previous_bookings_not_canceled": 2, "reserved_room_type": "D",
            "assigned_room_type": "D", "booking_changes": 1, "deposit_type": "No Deposit",
            "agent": "99999", "company": "10", "days_in_waiting_list": 0,
            "customer_type": "Transient", "adr": 180.5,
            "required_car_parking_spaces": 1, "total_of_special_requests": 2,
        },
        {
            "hotel": "City Hotel", "lead_time": 240, "arrival_date_month": "August",
            "arrival_date_week_number": 33, "arrival_date_day_of_month": 12,
            "stays_in_weekend_nights": 2, "stays_in_week_nights": 5,
            "adults": 2, "children": 1, "babies": 0, "meal": "SC", "country": "GBR",
            "market_segment": "Groups", "distribution_channel": "TA/TO",
            "is_repeated_guest": 0, "previous_cancellations": 1,
            "previous_bookings_not_canceled": 0, "reserved_room_type": "A",
            "assigned_room_type": "B", "booking_changes": 0, "deposit_type": "Non Refund",
            "agent": "106", "company": "-1", "days_in_waiting_list": 5,
            "customer_type": "Transient-Party", "adr": 92.3,
            "required_car_parking_spaces": 0, "total_of_special_requests": 0,
        },
    ]

    max_s1_err = 0.0
    for i, r in enumerate(test_rows):
        sk = float(s1_pipe.predict_proba(pd.DataFrame([r]))[0, 1])
        js = _predict_stage1_json(s1_art, r)
        err = abs(sk - js)
        max_s1_err = max(max_s1_err, err)
        print(f"Stage 1 row {i}: sklearn={sk:.10f}, json={js:.10f}, err={err:.2e}")
    assert max_s1_err < 1e-10, f"Stage 1 parity failed: {max_s1_err}"

    model = s2_bundle["model"]
    max_s2_err = 0.0
    from backend.survival_utils import expand_person_period
    for i, r in enumerate(test_rows):
        hotel = r["hotel"]
        otb = s2_bundle["otb_defaults"].get(hotel, {})
        row2 = {c: r[c] for c in model.cat_cols + [c for c in model.num_cols if c not in OTB_COLS]}
        for c in OTB_COLS:
            row2[c] = otb.get(c, 0.0)
        df = pd.DataFrame([row2])
        pp = expand_person_period(df, model.static_cols, model.clock, for_training=False)
        sk_probs = model.clf.predict_proba(model.prep.transform(pp[model.feature_cols]))
        for j in range(len(pp)):
            pp_row = pp.iloc[j].to_dict()
            js_probs = _predict_stage2_raw_probs(s2_art, pp_row)
            for c in range(3):
                err = abs(float(sk_probs[j, c]) - js_probs[c])
                max_s2_err = max(max_s2_err, err)
        print(f"Stage 2 row {i}: {len(pp)} intervals checked")
    print(f"Stage 2 max prob error: {max_s2_err:.2e}")
    assert max_s2_err < 1e-10, f"Stage 2 parity failed: {max_s2_err}"

    # Print sample Stage 2 full profile + counterfactuals for PHP sanity check reference
    sample = dict(test_rows[0])
    sample.update(s2_bundle["otb_defaults"]["City Hotel"])
    df_s = pd.DataFrame([{c: sample[c] for c in model.static_cols}])
    prof = compute_booking_profile(model, df_s, days_elapsed=0)
    print(f"Sample S2 profile: tier={prof['risk_tier']}, attr={prof['total_attrition_probability']}, "
          f"cancel={prof['early_cancel_probability']}, noshow={prof['noshow_probability']}, "
          f"median={prof['median_cancel_day_from_booking']}, iday={prof['optimal_intervention_day']}")
    print("All parity checks PASSED.")


if __name__ == "__main__":
    s1_pipe, s1_art = export_stage1()
    s2_bundle, s2_art = export_stage2()
    verify(s1_pipe, s1_art, s2_bundle, s2_art)
