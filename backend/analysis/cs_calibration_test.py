"""
CS Calibration Comparison — tests three approaches:
  1. Current: CalibratedClassifierCV(isotonic, cv=3)
  2. Platt:   CalibratedClassifierCV(sigmoid, cv=3)
  3. Ensemble: sigmoid + shrinkage toward rolling cs_rate

Runs the full walk-forward loop, swapping only the CS model.
Reports overall xP RMSE, CS-specific Brier score, and calibration by bin.

Usage:
    cd backend
    venv/Scripts/python -m analysis.cs_calibration_test
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import Ridge
from sqlalchemy.orm import Session

from app.db import engine
from app.models import Player

from analysis.component_models import (
    build_feature_rows, _extract_X, _blend_xp,
    MINUTES_FEATURES, GOALS_FEATURES, ASSISTS_FEATURES,
    CS_FEATURES, GC_FEATURES, SAVES_FEATURES, BONUS_FEATURES,
)
from analysis.scoring_rules import compute_expected_points


def _train_non_cs_models(train):
    """Train all component models except CS (shared across variants)."""
    models = {}

    X = _extract_X(train, MINUTES_FEATURES)
    y = np.array([r["actual_minutes"] for r in train])
    m = GradientBoostingRegressor(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
    m.fit(X, y)
    models["minutes"] = m

    X = _extract_X(train, GOALS_FEATURES)
    y = np.array([r["actual_goals"] for r in train])
    m = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42)
    m.fit(X, y)
    models["goals"] = m

    X = _extract_X(train, ASSISTS_FEATURES)
    y = np.array([r["actual_assists"] for r in train])
    m = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42)
    m.fit(X, y)
    models["assists"] = m

    X = _extract_X(train, GC_FEATURES)
    y = np.array([r["actual_gc"] for r in train])
    m = Ridge(alpha=1.0)
    m.fit(X, y)
    models["gc"] = m

    gk_train = [r for r in train if r["element_type"] == 1]
    if gk_train:
        X = _extract_X(gk_train, SAVES_FEATURES)
        y = np.array([r["actual_saves"] for r in gk_train])
        m = Ridge(alpha=1.0)
        m.fit(X, y)
        models["saves"] = m

    X = _extract_X(train, BONUS_FEATURES)
    y = np.array([r["actual_bonus"] for r in train])
    m = GradientBoostingRegressor(n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42)
    m.fit(X, y)
    models["bonus"] = m

    return models


def _predict_xp(models, test, cs_pred):
    """Predict xP for test rows using shared models + a given cs_pred array."""
    mins_pred = np.clip(models["minutes"].predict(_extract_X(test, MINUTES_FEATURES)), 0, 90)
    goals_pred = np.clip(models["goals"].predict(_extract_X(test, GOALS_FEATURES)), 0, None)
    assists_pred = np.clip(models["assists"].predict(_extract_X(test, ASSISTS_FEATURES)), 0, None)
    gc_pred = np.clip(models["gc"].predict(_extract_X(test, GC_FEATURES)), 0, None)
    bonus_pred = np.clip(models["bonus"].predict(_extract_X(test, BONUS_FEATURES)), 0, 3)

    saves_pred = np.zeros(len(test))
    if "saves" in models:
        gk_indices = [i for i, r in enumerate(test) if r["element_type"] == 1]
        if gk_indices:
            gk_test = [test[i] for i in gk_indices]
            gk_saves = np.clip(models["saves"].predict(_extract_X(gk_test, SAVES_FEATURES)), 0, None)
            for j, idx in enumerate(gk_indices):
                saves_pred[idx] = gk_saves[j]

    results = []
    for i, r in enumerate(test):
        xp = compute_expected_points(
            element_type=r["element_type"],
            expected_minutes=float(mins_pred[i]),
            expected_goals=float(goals_pred[i]),
            expected_assists=float(assists_pred[i]),
            expected_cs_prob=float(cs_pred[i]),
            expected_goals_conceded=float(gc_pred[i]),
            expected_saves=float(saves_pred[i]),
            expected_bonus=float(bonus_pred[i]),
            expected_yellow=r["yc_per_app"],
            expected_red=r["rc_per_app"],
            expected_own_goals=r["og_per_app"],
            expected_pen_save=r["pen_save_per_app"],
            expected_pen_miss=r["pen_miss_per_app"],
            expected_defcon_prob=r["defcon_rate"],
        )
        blended = _blend_xp(xp["total_xp"], r["pts_per_app"])
        results.append({
            "player_id": r["player_id"],
            "event": r["event"],
            "element_type": r["element_type"],
            "predicted_points": blended,
            "actual_points": r["actual_points"],
            "cs_prob": float(cs_pred[i]),
            "actual_cs": r["actual_cs"],
            "cs_rate": r["cs_rate"],
        })
    return results


def run_comparison(rows):
    events = sorted(set(r["event"] for r in rows))
    if len(events) < 3:
        return {}

    # Collect predictions per variant
    all_preds = {"isotonic": [], "sigmoid": [], "ensemble": []}

    for gw in events[2:]:
        train = [r for r in rows if r["event"] < gw]
        test = [r for r in rows if r["event"] == gw]
        if not train or not test:
            continue

        # Shared non-CS models (train once per GW)
        models = _train_non_cs_models(train)

        X_train = _extract_X(train, CS_FEATURES)
        y_train = np.array([r["actual_cs"] for r in train])
        X_test = _extract_X(test, CS_FEATURES)

        base_params = dict(n_estimators=120, max_depth=3, learning_rate=0.08, random_state=42)

        # --- Variant 1: Isotonic (current) ---
        base1 = GradientBoostingClassifier(**base_params)
        m1 = CalibratedClassifierCV(base1, cv=3, method="isotonic")
        m1.fit(X_train, y_train)
        proba1 = m1.predict_proba(X_test)
        idx1 = list(m1.classes_).index(1) if 1 in m1.classes_ else -1
        cs1 = proba1[:, idx1] if idx1 >= 0 else np.zeros(len(test))
        all_preds["isotonic"].extend(_predict_xp(models, test, cs1))

        # --- Variant 2: Sigmoid (Platt scaling) ---
        base2 = GradientBoostingClassifier(**base_params)
        m2 = CalibratedClassifierCV(base2, cv=3, method="sigmoid")
        m2.fit(X_train, y_train)
        proba2 = m2.predict_proba(X_test)
        idx2 = list(m2.classes_).index(1) if 1 in m2.classes_ else -1
        cs2 = proba2[:, idx2] if idx2 >= 0 else np.zeros(len(test))
        all_preds["sigmoid"].extend(_predict_xp(models, test, cs2))

        # --- Variant 3: Ensemble (sigmoid + shrinkage to rolling cs_rate) ---
        # Shrink model probability toward the player's empirical CS rate
        # Weight: 0.7 model, 0.3 baseline — model dominates but baseline anchors extremes
        cs_baseline = np.array([r["cs_rate"] for r in test])
        cs3 = 0.7 * cs2 + 0.3 * cs_baseline
        all_preds["ensemble"].extend(_predict_xp(models, test, cs3))

        print(f"  GW {gw}: {len(test)} players")

    return all_preds


def print_comparison(all_preds):
    print(f"\n{'='*72}")
    print("CS CALIBRATION COMPARISON")
    print(f"{'='*72}")

    for name, preds in all_preds.items():
        actuals_xp = np.array([p["actual_points"] for p in preds])
        predicted_xp = np.array([p["predicted_points"] for p in preds])
        rmse = np.sqrt(np.mean((actuals_xp - predicted_xp) ** 2))
        mae = np.mean(np.abs(actuals_xp - predicted_xp))

        # CS-specific Brier score
        cs_probs = np.array([p["cs_prob"] for p in preds])
        cs_actuals = np.array([p["actual_cs"] for p in preds])
        brier = np.mean((cs_probs - cs_actuals) ** 2)

        improvement = ((3.670 - rmse) / 3.670) * 100

        print(f"\n--- {name.upper()} ---")
        print(f"  xP RMSE:    {rmse:.4f}  ({improvement:+.1f}% vs baseline)")
        print(f"  xP MAE:     {mae:.4f}")
        print(f"  CS Brier:   {brier:.4f}")

        # Calibration by predicted-probability bin
        bins = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.3), (0.3, 0.4), (0.4, 0.5),
                (0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)]
        print(f"  {'Bin':<12} {'Count':>6} {'Pred Mean':>10} {'Actual Rate':>12} {'Gap':>8}")
        for lo, hi in bins:
            mask = (cs_probs >= lo) & (cs_probs < hi)
            if not any(mask):
                continue
            pred_mean = cs_probs[mask].mean()
            actual_rate = cs_actuals[mask].mean()
            gap = pred_mean - actual_rate
            count = mask.sum()
            print(f"  [{lo:.1f}, {hi:.1f})  {count:>6} {pred_mean:>10.3f} {actual_rate:>12.3f} {gap:>+8.3f}")

        # xP by return bucket
        buckets = {
            "zeros (0)": lambda a: a == 0,
            "blanks (1-2)": lambda a: 1 <= a <= 2,
            "tickers (3-4)": lambda a: 3 <= a <= 4,
            "haulers (5+)": lambda a: a >= 5,
        }
        baseline_rmses = {"zeros (0)": 4.591, "blanks (1-2)": 2.916, "tickers (3-4)": 2.196, "haulers (5+)": 4.984}
        print(f"  {'Bucket':<20} {'Count':>6} {'RMSE':>8}  {'Base':>8}")
        for label, cond in buckets.items():
            mask = np.array([cond(a) for a in actuals_xp])
            if not any(mask):
                continue
            b_rmse = np.sqrt(np.mean((actuals_xp[mask] - predicted_xp[mask]) ** 2))
            print(f"  {label:<20} {mask.sum():>6} {b_rmse:>8.3f}  {baseline_rmses.get(label, 0):>8.3f}")

        # Position breakdown
        pos_names = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
        print(f"  {'Position':<12} {'Count':>6} {'RMSE':>8}")
        for etype, pos_label in pos_names.items():
            mask = np.array([p["element_type"] == etype for p in preds])
            if not any(mask):
                continue
            p_rmse = np.sqrt(np.mean((actuals_xp[mask] - predicted_xp[mask]) ** 2))
            print(f"  {pos_label:<12} {mask.sum():>6} {p_rmse:>8.3f}")


if __name__ == "__main__":
    db = Session(bind=engine)
    print("Building features...")
    rows = build_feature_rows(db)
    print(f"Feature rows: {len(rows)}")

    print("\nRunning walk-forward comparison (3 CS variants)...")
    all_preds = run_comparison(rows)

    print_comparison(all_preds)
    db.close()
