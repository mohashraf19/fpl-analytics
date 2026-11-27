"""
Baseline model: mean points over last 5 qualifying appearances (60+ mins).
Walk-forward — predictions for GW N use only data from GWs < N.

Usage:
    cd backend
    venv/Scripts/python -m analysis.baseline
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from sqlalchemy.orm import Session
from app.db import engine
from app.models import PlayerFixture, Player, Event

MIN_MINUTES = 60
LOOKBACK = 5


def build_predictions(db: Session) -> list[dict]:
    qualifying = (
        db.query(PlayerFixture)
        .filter(PlayerFixture.minutes >= MIN_MINUTES)
        .order_by(PlayerFixture.event, PlayerFixture.player_id)
        .all()
    )

    max_finished_gw = (
        db.query(Event.id)
        .filter(Event.finished == True, Event.data_checked == True)
        .order_by(Event.id.desc())
        .first()
    )
    if not max_finished_gw:
        print("No finished gameweeks found.")
        return []
    max_gw = max_finished_gw[0]

    by_player: dict[int, list] = {}
    for row in qualifying:
        by_player.setdefault(row.player_id, []).append(row)

    predictions = []

    for gw in range(2, max_gw + 1):
        for pid, appearances in by_player.items():
            current_gw_apps = [a for a in appearances if a.event == gw]
            if not current_gw_apps:
                continue

            prior = sorted(
                [a for a in appearances if a.event < gw],
                key=lambda a: a.event,
                reverse=True,
            )[:LOOKBACK]

            if not prior:
                continue

            predicted = sum(a.total_points for a in prior) / len(prior)
            actual = sum(a.total_points for a in current_gw_apps)

            predictions.append({
                "player_id": pid,
                "event": gw,
                "predicted_points": round(predicted, 2),
                "actual_points": actual,
                "appearances_used": len(prior),
            })

    return predictions


def print_report(predictions: list[dict], db: Session) -> None:
    if not predictions:
        print("No predictions generated.")
        return

    players = {p.id: p for p in db.query(Player).all()}

    actuals = [p["actual_points"] for p in predictions]
    preds = [p["predicted_points"] for p in predictions]
    n = len(predictions)

    rmse = (sum((a - p) ** 2 for a, p in zip(actuals, preds)) / n) ** 0.5
    mae = sum(abs(a - p) for a, p in zip(actuals, preds)) / n

    print(f"\n{'='*60}")
    print(f"BASELINE MODEL — Last {LOOKBACK} appearances ({MIN_MINUTES}+ mins)")
    print(f"{'='*60}")
    print(f"Predictions: {n}")
    print(f"RMSE:        {rmse:.3f}")
    print(f"MAE:         {mae:.3f}")

    # --- By return bucket ---
    buckets = {
        "zeros (0)": lambda a: a == 0,
        "blanks (1-2)": lambda a: 1 <= a <= 2,
        "tickers (3-4)": lambda a: 3 <= a <= 4,
        "haulers (5+)": lambda a: a >= 5,
    }
    print(f"\n{'Bucket':<20} {'Count':>6} {'RMSE':>8} {'MAE':>8}")
    print("-" * 44)
    for label, cond in buckets.items():
        rows = [(a, p) for a, p in zip(actuals, preds) if cond(a)]
        if not rows:
            print(f"{label:<20} {'0':>6}")
            continue
        b_rmse = (sum((a - p) ** 2 for a, p in rows) / len(rows)) ** 0.5
        b_mae = sum(abs(a - p) for a, p in rows) / len(rows)
        print(f"{label:<20} {len(rows):>6} {b_rmse:>8.3f} {b_mae:>8.3f}")

    # --- By position ---
    pos_names = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}
    print(f"\n{'Position':<20} {'Count':>6} {'RMSE':>8} {'MAE':>8}")
    print("-" * 44)
    for etype, pos_label in pos_names.items():
        rows = [
            (p["actual_points"], p["predicted_points"])
            for p in predictions
            if players.get(p["player_id"]) and players[p["player_id"]].element_type == etype
        ]
        if not rows:
            continue
        p_rmse = (sum((a - pr) ** 2 for a, pr in rows) / len(rows)) ** 0.5
        p_mae = sum(abs(a - pr) for a, pr in rows) / len(rows)
        print(f"{pos_label:<20} {len(rows):>6} {p_rmse:>8.3f} {p_mae:>8.3f}")

    # --- By appearances used ---
    print(f"\n{'Apps used':<20} {'Count':>6} {'RMSE':>8} {'MAE':>8}")
    print("-" * 44)
    for k in range(1, LOOKBACK + 1):
        rows = [
            (p["actual_points"], p["predicted_points"])
            for p in predictions
            if p["appearances_used"] == k
        ]
        if not rows:
            continue
        a_rmse = (sum((a - pr) ** 2 for a, pr in rows) / len(rows)) ** 0.5
        a_mae = sum(abs(a - pr) for a, pr in rows) / len(rows)
        print(f"{k:<20} {len(rows):>6} {a_rmse:>8.3f} {a_mae:>8.3f}")

    print()


if __name__ == "__main__":
    db = Session(bind=engine)
    predictions = build_predictions(db)
    print_report(predictions, db)
    db.close()
