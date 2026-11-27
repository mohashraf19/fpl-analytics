"""
Minutes prediction model — two-stage: classification (start/sub/out) + regression.

Stage 1: GBC classifies each player-fixture as start (60+), sub (1-59), or out (0).
Stage 2: GBR predicts minutes conditional on the class.
Expected minutes = P(start)*E[mins|start] + P(sub)*E[mins|sub].

Features include congestion (all competitions), rotation pressure, and availability.

Walk-forward — for GW N, features use only data from GWs < N.

Usage:
    cd backend
    venv/Scripts/python -m analysis.minutes_model
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from datetime import timezone
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sqlalchemy.orm import Session

from app.db import engine
from app.models import PlayerFixture, Player, Event, Fixture, NonPLFixture

ROLLING_WINDOW = 5


def _build_all_kickoffs_for_minutes(db: Session) -> dict[int, list]:
    """Per-team chronological kickoffs (PL + European + cups)."""
    kickoffs: dict[int, list] = {}
    for f in db.query(Fixture).all():
        if f.kickoff_time is None:
            continue
        kickoffs.setdefault(f.team_h, []).append(f.kickoff_time)
        kickoffs.setdefault(f.team_a, []).append(f.kickoff_time)
    try:
        for npf in db.query(NonPLFixture).all():
            if npf.kickoff_time is not None:
                kickoffs.setdefault(npf.team_id, []).append(npf.kickoff_time)
    except Exception:
        pass
    for tid in kickoffs:
        kickoffs[tid].sort()
    return kickoffs


def _congestion_features(team_kickoffs: list, fixture_kickoff) -> dict:
    """Days since last match and matches in last 14 days, walk-forward safe."""
    if fixture_kickoff is None or not team_kickoffs:
        return {"days_since_last": 7.0, "matches_14d": 2.0, "is_midweek": 0.0}

    if hasattr(fixture_kickoff, 'tzinfo') and fixture_kickoff.tzinfo is None:
        fixture_kickoff = fixture_kickoff.replace(tzinfo=timezone.utc)

    prior = []
    for ko in team_kickoffs:
        ko_aware = ko.replace(tzinfo=timezone.utc) if hasattr(ko, 'tzinfo') and ko.tzinfo is None else ko
        if ko_aware < fixture_kickoff:
            prior.append(ko_aware)

    if not prior:
        return {"days_since_last": 7.0, "matches_14d": 2.0, "is_midweek": 0.0}

    days_since = (fixture_kickoff - max(prior)).total_seconds() / 86400.0
    cutoff_14d = fixture_kickoff - __import__('datetime').timedelta(days=14)
    matches_14d = sum(1 for ko in prior if ko >= cutoff_14d)
    is_midweek = 1.0 if fixture_kickoff.weekday() < 5 else 0.0  # Mon-Fri

    return {
        "days_since_last": min(days_since, 21.0),
        "matches_14d": float(matches_14d),
        "is_midweek": is_midweek,
    }


def _rotation_features(
    player: object,
    team_players: list,
    player_appearances: dict[int, list],
    current_event: int,
) -> dict:
    """How much competition this player faces at their position."""
    pos = player.element_type
    competitors = [p for p in team_players if p.element_type == pos and p.id != player.id]

    if not competitors:
        return {"pos_competitors": 0.0, "competitor_avg_mins": 0.0, "mins_share": 1.0}

    competitor_mins = []
    player_recent_mins = 0.0
    player_count = 0

    for comp in competitors:
        comp_apps = player_appearances.get(comp.id, [])
        recent = [a for a in comp_apps if a.event < current_event][-ROLLING_WINDOW:]
        if recent:
            competitor_mins.append(np.mean([a.minutes for a in recent]))

    own_apps = player_appearances.get(player.id, [])
    own_recent = [a for a in own_apps if a.event < current_event][-ROLLING_WINDOW:]
    if own_recent:
        player_recent_mins = np.mean([a.minutes for a in own_recent])

    total_mins = player_recent_mins + sum(competitor_mins)
    mins_share = player_recent_mins / max(total_mins, 1.0)

    return {
        "pos_competitors": float(len(competitors)),
        "competitor_avg_mins": np.mean(competitor_mins) if competitor_mins else 0.0,
        "mins_share": mins_share,
    }


def build_features(db: Session) -> list[dict]:
    """Build per-player-per-fixture feature rows with walk-forward features."""
    all_pf = (
        db.query(PlayerFixture)
        .order_by(PlayerFixture.player_id, PlayerFixture.event)
        .all()
    )
    players = {p.id: p for p in db.query(Player).all()}
    fixtures = {f.id: f for f in db.query(Fixture).all()}
    all_kickoffs = _build_all_kickoffs_for_minutes(db)

    max_finished_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_finished_gw:
        return []
    max_gw = max_finished_gw[0]

    by_player: dict[int, list] = {}
    for row in all_pf:
        by_player.setdefault(row.player_id, []).append(row)

    # Group players by team for rotation features
    team_players: dict[int, list] = {}
    for p in players.values():
        team_players.setdefault(p.team, []).append(p)

    rows = []
    for pid, appearances in by_player.items():
        appearances.sort(key=lambda a: a.event)
        player = players.get(pid)
        if not player:
            continue

        for i, app in enumerate(appearances):
            if app.event < 2 or app.event > max_gw:
                continue

            prior = [a for a in appearances[:i] if a.event < app.event]
            if not prior:
                continue

            recent = prior[-ROLLING_WINDOW:]

            avg_minutes = np.mean([a.minutes for a in recent])
            start_rate = np.mean([1.0 if a.starts > 0 else 0.0 for a in recent])
            avg_points = np.mean([a.total_points for a in recent])
            played_rate = np.mean([1.0 if a.minutes > 0 else 0.0 for a in recent])

            # Minutes trend
            if len(recent) >= 3:
                recent_2 = np.mean([a.minutes for a in recent[-2:]])
                earlier = np.mean([a.minutes for a in recent[:-2]])
                minutes_trend = recent_2 - earlier
            else:
                minutes_trend = 0.0

            # Recent sub rate (came on but didn't start)
            sub_rate = np.mean([
                1.0 if a.minutes > 0 and a.starts == 0 else 0.0
                for a in recent
            ])

            # Consistency: std of minutes in window
            mins_std = float(np.std([a.minutes for a in recent])) if len(recent) > 1 else 0.0

            # Availability
            cop = player.chance_of_playing_next_round
            cop_feature = float(cop) if cop is not None else 100.0
            status_map = {"a": 1.0, "d": 0.5, "n": 0.25, "i": 0.0, "s": 0.0, "u": 0.0}
            status_feature = status_map.get(player.status, 0.5)

            n_prior = len(prior)

            # Congestion features
            fixture = fixtures.get(app.fixture_id)
            team_id = fixture.team_h if app.was_home else fixture.team_a if fixture else player.team
            team_kos = all_kickoffs.get(team_id, [])
            congestion = _congestion_features(team_kos, fixture.kickoff_time if fixture else None)

            # Rotation features
            rotation = _rotation_features(
                player,
                team_players.get(player.team, []),
                by_player,
                app.event,
            )

            # Classification target: 0=out, 1=sub, 2=start
            if app.minutes == 0:
                minutes_class = 0
            elif app.starts > 0:
                minutes_class = 2
            else:
                minutes_class = 1

            rows.append({
                "player_id": pid,
                "event": app.event,
                "fixture_id": app.fixture_id,
                # Core rolling features
                "avg_minutes": avg_minutes,
                "start_rate": start_rate,
                "played_rate": played_rate,
                "avg_points": avg_points,
                "minutes_trend": minutes_trend,
                "sub_rate": sub_rate,
                "mins_std": mins_std,
                # Availability
                "cop": cop_feature,
                "status": status_feature,
                "n_prior": min(n_prior, ROLLING_WINDOW),
                "element_type": player.element_type,
                # Congestion
                "days_since_last": congestion["days_since_last"],
                "matches_14d": congestion["matches_14d"],
                "is_midweek": congestion["is_midweek"],
                # Rotation
                "pos_competitors": rotation["pos_competitors"],
                "competitor_avg_mins": rotation["competitor_avg_mins"],
                "mins_share": rotation["mins_share"],
                # Targets
                "actual_minutes": app.minutes,
                "minutes_class": minutes_class,
            })

    return rows


FEATURE_COLS = [
    "avg_minutes", "start_rate", "played_rate", "avg_points",
    "minutes_trend", "sub_rate", "mins_std",
    "cop", "status", "n_prior", "element_type",
    "days_since_last", "matches_14d", "is_midweek",
    "pos_competitors", "competitor_avg_mins", "mins_share",
]


def walk_forward_evaluate(rows: list[dict]) -> list[dict]:
    """Two-stage walk-forward: classify start/sub/out, then predict minutes."""
    events = sorted(set(r["event"] for r in rows))
    if len(events) < 3:
        print("Not enough gameweeks for walk-forward.")
        return []

    predictions = []

    for gw in events[2:]:
        train = [r for r in rows if r["event"] < gw]
        test = [r for r in rows if r["event"] == gw]
        if not train or not test:
            continue

        X_train = np.array([[r[f] for f in FEATURE_COLS] for r in train])
        y_train_class = np.array([r["minutes_class"] for r in train])
        y_train_mins = np.array([r["actual_minutes"] for r in train])
        X_test = np.array([[r[f] for f in FEATURE_COLS] for r in test])

        # Stage 1: classify start/sub/out
        clf = GradientBoostingClassifier(
            n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42,
        )
        clf.fit(X_train, y_train_class)
        class_probs = clf.predict_proba(X_test)
        class_labels = list(clf.classes_)

        # Stage 2: regress minutes for starters and subs separately
        start_mask = y_train_class == 2
        sub_mask = y_train_class == 1

        if np.sum(start_mask) >= 10:
            reg_start = GradientBoostingRegressor(
                n_estimators=80, max_depth=3, learning_rate=0.1, random_state=42,
            )
            reg_start.fit(X_train[start_mask], y_train_mins[start_mask])
            start_mins_pred = np.clip(reg_start.predict(X_test), 45, 90)
        else:
            start_mins_pred = np.full(len(X_test), 80.0)

        if np.sum(sub_mask) >= 10:
            reg_sub = GradientBoostingRegressor(
                n_estimators=60, max_depth=3, learning_rate=0.1, random_state=42,
            )
            reg_sub.fit(X_train[sub_mask], y_train_mins[sub_mask])
            sub_mins_pred = np.clip(reg_sub.predict(X_test), 1, 45)
        else:
            sub_mins_pred = np.full(len(X_test), 20.0)

        # Compose: E[mins] = P(start)*E[mins|start] + P(sub)*E[mins|sub]
        for j, r in enumerate(test):
            probs = class_probs[j]
            p_out = probs[class_labels.index(0)] if 0 in class_labels else 0.0
            p_sub = probs[class_labels.index(1)] if 1 in class_labels else 0.0
            p_start = probs[class_labels.index(2)] if 2 in class_labels else 0.0

            expected_mins = p_start * start_mins_pred[j] + p_sub * sub_mins_pred[j]
            expected_mins = np.clip(expected_mins, 0, 90)

            predictions.append({
                "player_id": r["player_id"],
                "event": r["event"],
                "predicted_minutes": round(float(expected_mins), 1),
                "actual_minutes": r["actual_minutes"],
                "p_start": round(float(p_start), 3),
                "p_sub": round(float(p_sub), 3),
                "p_out": round(float(p_out), 3),
            })

    return predictions


def compute_baseline(rows: list[dict]) -> list[dict]:
    """Naive baseline: predict avg_minutes from rolling window."""
    events = sorted(set(r["event"] for r in rows))
    baseline = []
    for gw in events[2:]:
        test = [r for r in rows if r["event"] == gw]
        for r in test:
            baseline.append({
                "player_id": r["player_id"],
                "event": r["event"],
                "predicted_minutes": round(r["avg_minutes"], 1),
                "actual_minutes": r["actual_minutes"],
            })
    return baseline


def print_report(predictions: list[dict], baseline_preds: list[dict], db: Session) -> None:
    if not predictions:
        print("No predictions.")
        return

    players = {p.id: p for p in db.query(Player).all()}

    actuals = np.array([p["actual_minutes"] for p in predictions])
    preds = np.array([p["predicted_minutes"] for p in predictions])
    b_preds = np.array([p["predicted_minutes"] for p in baseline_preds])
    n = len(predictions)

    rmse = np.sqrt(np.mean((actuals - preds) ** 2))
    mae = np.mean(np.abs(actuals - preds))
    b_rmse = np.sqrt(np.mean((actuals - b_preds) ** 2))
    b_mae = np.mean(np.abs(actuals - b_preds))

    print(f"\n{'='*60}")
    print(f"MINUTES MODEL — Two-stage (classify + regress), walk-forward")
    print(f"{'='*60}")
    print(f"Predictions:    {n}")
    print(f"RMSE:           {rmse:.3f}   (baseline: {b_rmse:.3f})")
    print(f"MAE:            {mae:.3f}   (baseline: {b_mae:.3f})")
    impr = (1 - rmse / b_rmse) * 100
    print(f"Improvement:    {impr:+.1f}%")

    # By minutes bucket
    buckets = {
        "0 mins (absent)": lambda a: a == 0,
        "1-59 (sub)": lambda a: 1 <= a <= 59,
        "60-90 (start)": lambda a: 60 <= a <= 90,
    }
    print(f"\n{'Bucket':<20} {'Count':>6} {'RMSE':>8} {'MAE':>8} {'Base RMSE':>10}")
    print("-" * 56)
    for label, cond in buckets.items():
        mask = np.array([cond(a) for a in actuals])
        if not any(mask):
            continue
        b_act = actuals[mask]
        b_pred = preds[mask]
        bb_pred = b_preds[mask]
        br = np.sqrt(np.mean((b_act - b_pred) ** 2))
        bm = np.mean(np.abs(b_act - b_pred))
        bbr = np.sqrt(np.mean((b_act - bb_pred) ** 2))
        print(f"{label:<20} {sum(mask):>6} {br:>8.3f} {bm:>8.3f} {bbr:>10.3f}")

    # By position
    pos_names = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    print(f"\n{'Position':<20} {'Count':>6} {'RMSE':>8} {'MAE':>8} {'Base RMSE':>10}")
    print("-" * 56)
    for etype, pos_label in pos_names.items():
        idx = np.array([
            players.get(p["player_id"]) is not None and players[p["player_id"]].element_type == etype
            for p in predictions
        ])
        if not any(idx):
            continue
        pr = np.sqrt(np.mean((actuals[idx] - preds[idx]) ** 2))
        pm = np.mean(np.abs(actuals[idx] - preds[idx]))
        bbr = np.sqrt(np.mean((actuals[idx] - b_preds[idx]) ** 2))
        print(f"{pos_label:<20} {sum(idx):>6} {pr:>8.3f} {pm:>8.3f} {bbr:>10.3f}")

    # Classification accuracy (from p_start)
    if "p_start" in predictions[0]:
        correct = 0
        total = len(predictions)
        for p in predictions:
            pred_class = 2 if p["p_start"] >= 0.5 else (1 if p["p_sub"] >= 0.3 else 0)
            actual_class = 2 if p["actual_minutes"] >= 60 else (1 if p["actual_minutes"] > 0 else 0)
            if pred_class == actual_class:
                correct += 1
        print(f"\nClassification accuracy: {correct}/{total} = {correct/total:.1%}")

    # Feature importance (retrain on all data)
    print(f"\nFeatures ({len(FEATURE_COLS)}): {', '.join(FEATURE_COLS)}")
    print()


if __name__ == "__main__":
    db = Session(bind=engine)
    print("Building features...")
    rows = build_features(db)
    print(f"Feature rows: {len(rows)}")

    print("Running walk-forward evaluation...")
    model_preds = walk_forward_evaluate(rows)
    baseline_preds = compute_baseline(rows)

    print_report(model_preds, baseline_preds, db)
    db.close()
