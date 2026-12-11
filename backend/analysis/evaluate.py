"""
Shared evaluation harness. The ONE place model and baseline are compared.

Why this exists: baseline.py filtered to `minutes >= 60` while
component_models.build_feature_rows applied no filter, so the two were scored
over different populations — roughly half the model's rows are zero-minute and
trivially predictable. Any headline "% better than baseline" drawn from those
two numbers was a population artifact, not a model result.

Rules enforced here:
  1. Baseline and model are scored on the SAME rows, always.
  2. Baseline is recomputed from data, never read from a pasted constant.
  3. Every number is reported per population, because the population is the
     thing that was silently differing.
  4. Walk-forward only — the baseline for a row at GW N uses GWs < N.

Usage:
    cd backend
    venv/Scripts/python -m analysis.evaluate
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sqlalchemy.orm import Session

from app.db import engine
from app.models import PlayerFixture, Player

BASELINE_MIN_MINUTES = 60
BASELINE_LOOKBACK = 5

# Population filters. Each maps a feature/prediction row -> bool.
POPULATIONS = {
    "all rows": lambda r: True,
    "played (1+ min)": lambda r: r["actual_minutes"] > 0,
    "started (60+ min)": lambda r: r["actual_minutes"] >= 60,
}

BUCKETS = {
    "zeros (0)": lambda a: a == 0,
    "blanks (1-2)": lambda a: 1 <= a <= 2,
    "tickers (3-4)": lambda a: 3 <= a <= 4,
    "haulers (5+)": lambda a: a >= 5,
}

POS_NAMES = {1: "GK", 2: "DEF", 3: "MID", 4: "FWD"}


def build_baseline_lookup(
    db: Session,
    min_minutes: int = BASELINE_MIN_MINUTES,
    lookback: int = BASELINE_LOOKBACK,
) -> dict[tuple[int, int], float]:
    """Last-N-appearance mean points, walk-forward, keyed (player_id, event).

    Matches CLAUDE.md's baseline definition: mean points over the last 5
    qualifying (60+ min) appearances. Only appearances at events strictly
    before the target event count, which mirrors how build_feature_rows
    selects `prior`, so a DGW's two fixtures share one baseline value.
    """
    qualifying = (
        db.query(
            PlayerFixture.player_id,
            PlayerFixture.event,
            PlayerFixture.total_points,
        )
        .filter(PlayerFixture.minutes >= min_minutes)
        .order_by(PlayerFixture.player_id, PlayerFixture.event)
        .all()
    )

    by_player: dict[int, list[tuple[int, int]]] = {}
    for pid, event, pts in qualifying:
        by_player.setdefault(pid, []).append((event, pts))

    lookup: dict[tuple[int, int], float] = {}
    all_events = (
        db.query(PlayerFixture.event).distinct().order_by(PlayerFixture.event).all()
    )
    event_ids = [e[0] for e in all_events]

    for pid, apps in by_player.items():
        for ev in event_ids:
            prior = [pts for (e, pts) in apps if e < ev]
            if not prior:
                continue
            window = prior[-lookback:]
            lookup[(pid, ev)] = sum(window) / len(window)

    return lookup


def _metrics(actuals: np.ndarray, preds: np.ndarray) -> dict:
    if len(actuals) == 0:
        return {"n": 0, "rmse": float("nan"), "mae": float("nan")}
    return {
        "n": int(len(actuals)),
        "rmse": float(np.sqrt(np.mean((actuals - preds) ** 2))),
        "mae": float(np.mean(np.abs(actuals - preds))),
    }


HAUL_CUTOFF = 5


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Rank correlation without a scipy dependency."""
    if len(a) < 2:
        return float("nan")

    def rank(x):
        order = np.argsort(x)
        r = np.empty(len(x), dtype=float)
        r[order] = np.arange(len(x), dtype=float)
        # average ties
        _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        sums = np.zeros(len(counts))
        np.add.at(sums, inv, r)
        return (sums / counts)[inv]

    ra, rb = rank(a), rank(b)
    sa, sb = ra.std(), rb.std()
    if sa == 0 or sb == 0:
        return float("nan")
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb))


def ranking_metrics(rows: list[dict], score_key: str) -> dict:
    """How well does `score_key` IDENTIFY good returns?

    Bucket-conditional RMSE cannot answer this. A predictor of the true
    conditional mean minimises RMSE by construction, and then scores badly on
    any bucket selected by outcome — conditioning on `actual >= 5` guarantees
    large residuals for a well-calibrated mean. A noisier predictor looks better
    there purely for being noisier, which is why the last-5 baseline "wins"
    haulers and why HAUL_UPLIFT_SCALE appeared to help.

    Identification is a ranking question, so measure it as one: rank
    correlation, and hit rate in the top-N where captaincy and transfers are
    actually decided.
    """
    if not rows:
        return {}

    by_gw: dict[int, list[dict]] = {}
    for r in rows:
        by_gw.setdefault(r["event"], []).append(r)

    actuals = np.array([r["actual_points"] for r in rows], dtype=float)
    scores = np.array([r[score_key] for r in rows], dtype=float)
    hauled = actuals >= HAUL_CUTOFF
    base_rate = float(hauled.mean())

    out = {
        "spearman": _spearman(scores, actuals),
        "haul_base_rate": base_rate,
        "precision_at": {},
        "mean_actual_at": {},
    }

    # Top-N per gameweek, averaged across gameweeks — mirrors how the tool is
    # used (each week you pick from that week's board, not a season-wide pool).
    for n in (1, 5, 10, 20, 50):
        hit_rates, mean_actuals = [], []
        for ev, ev_rows in by_gw.items():
            if len(ev_rows) < n:
                continue
            ranked = sorted(ev_rows, key=lambda r: -r[score_key])[:n]
            top_actuals = np.array([r["actual_points"] for r in ranked], dtype=float)
            hit_rates.append(float((top_actuals >= HAUL_CUTOFF).mean()))
            mean_actuals.append(float(top_actuals.mean()))
        if hit_rates:
            out["precision_at"][n] = float(np.mean(hit_rates))
            out["mean_actual_at"][n] = float(np.mean(mean_actuals))

    return out


def calibration_curve(rows: list[dict], score_key: str, n_bins: int = 10) -> list[dict]:
    """Are predicted points trustworthy at face value?

    Bin by predicted xP, then report mean predicted vs mean actual per bin. A
    well-calibrated model sits on the diagonal. Systematic gaps tell you where
    xP lies — and whether the hauler problem is a ranking failure or a scale
    failure, which RMSE alone cannot distinguish.
    """
    if not rows:
        return []

    scores = np.array([r[score_key] for r in rows], dtype=float)
    actuals = np.array([r["actual_points"] for r in rows], dtype=float)

    edges = np.quantile(scores, np.linspace(0, 1, n_bins + 1))
    edges = np.unique(edges)
    if len(edges) < 2:
        return []

    curve = []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        mask = (scores >= lo) & (scores <= hi if i == len(edges) - 2 else scores < hi)
        if not mask.any():
            continue
        curve.append({
            "bin": i,
            "pred_lo": float(lo),
            "pred_hi": float(hi),
            "n": int(mask.sum()),
            "mean_pred": float(scores[mask].mean()),
            "mean_actual": float(actuals[mask].mean()),
            "haul_rate": float((actuals[mask] >= HAUL_CUTOFF).mean()),
        })
    return curve


def compare(
    predictions: list[dict],
    baseline_lookup: dict[tuple[int, int], float],
    db: Session,
) -> dict:
    """Score model and baseline on identical rows, segmented every way.

    Rows with no baseline value (player has no prior qualifying appearance)
    are dropped from BOTH sides, so the comparison stays like-for-like.
    """
    players = {p.id: p for p in db.query(Player).all()}

    paired = []
    dropped_no_baseline = 0
    for p in predictions:
        key = (p["player_id"], p["event"])
        if key not in baseline_lookup:
            dropped_no_baseline += 1
            continue
        paired.append({
            "player_id": p["player_id"],
            "event": p["event"],
            "fixture_id": p.get("fixture_id"),
            "element_type": p["element_type"],
            "actual_points": p["actual_points"],
            "actual_minutes": p.get("actual_minutes", 0),
            "model": p["predicted_points"],
            "baseline": baseline_lookup[key],
        })

    results = {
        "paired_rows": len(paired),
        "dropped_no_baseline": dropped_no_baseline,
        "populations": {},
    }

    for pop_name, pop_filter in POPULATIONS.items():
        rows = [r for r in paired if pop_filter(r)]
        if not rows:
            continue

        actuals = np.array([r["actual_points"] for r in rows], dtype=float)
        model = np.array([r["model"] for r in rows], dtype=float)
        base = np.array([r["baseline"] for r in rows], dtype=float)

        pop_result = {
            "overall": {
                "model": _metrics(actuals, model),
                "baseline": _metrics(actuals, base),
            },
            "buckets": {},
            "positions": {},
        }

        for label, cond in BUCKETS.items():
            mask = np.array([cond(a) for a in actuals])
            if not mask.any():
                continue
            pop_result["buckets"][label] = {
                "model": _metrics(actuals[mask], model[mask]),
                "baseline": _metrics(actuals[mask], base[mask]),
            }

        for etype, pos_label in POS_NAMES.items():
            mask = np.array([r["element_type"] == etype for r in rows])
            if not mask.any():
                continue
            pop_result["positions"][pos_label] = {
                "model": _metrics(actuals[mask], model[mask]),
                "baseline": _metrics(actuals[mask], base[mask]),
            }

        pop_result["ranking"] = {
            "model": ranking_metrics(rows, "model"),
            "baseline": ranking_metrics(rows, "baseline"),
        }
        pop_result["calibration"] = calibration_curve(rows, "model")

        results["populations"][pop_name] = pop_result

    return results


def _delta_str(model_rmse: float, base_rmse: float) -> str:
    if not np.isfinite(model_rmse) or not np.isfinite(base_rmse) or base_rmse == 0:
        return "    n/a"
    pct = (base_rmse - model_rmse) / base_rmse * 100
    return f"{pct:+6.1f}%"


def print_comparison(results: dict) -> None:
    print(f"\n{'='*74}")
    print("EVALUATION — model vs baseline, identical rows, walk-forward")
    print(f"{'='*74}")
    print(f"Paired rows:          {results['paired_rows']}")
    print(f"Dropped (no baseline): {results['dropped_no_baseline']}")

    for pop_name, pop in results["populations"].items():
        m = pop["overall"]["model"]
        b = pop["overall"]["baseline"]
        print(f"\n\n### Population: {pop_name}  (n={m['n']})")
        print(f"\n{'':<22} {'Model':>9} {'Baseline':>9} {'Delta':>9}")
        print("-" * 52)
        print(f"{'RMSE':<22} {m['rmse']:>9.3f} {b['rmse']:>9.3f} "
              f"{_delta_str(m['rmse'], b['rmse']):>9}")
        print(f"{'MAE':<22} {m['mae']:>9.3f} {b['mae']:>9.3f} "
              f"{_delta_str(m['mae'], b['mae']):>9}")

        if pop["buckets"]:
            print(f"\n{'By return bucket':<22} {'Count':>7} {'Model':>9} {'Baseline':>9} {'Delta':>9}")
            print("-" * 60)
            for label, seg in pop["buckets"].items():
                sm, sb = seg["model"], seg["baseline"]
                print(f"{label:<22} {sm['n']:>7} {sm['rmse']:>9.3f} {sb['rmse']:>9.3f} "
                      f"{_delta_str(sm['rmse'], sb['rmse']):>9}")

        if pop["positions"]:
            print(f"\n{'By position':<22} {'Count':>7} {'Model':>9} {'Baseline':>9} {'Delta':>9}")
            print("-" * 60)
            for label, seg in pop["positions"].items():
                sm, sb = seg["model"], seg["baseline"]
                print(f"{label:<22} {sm['n']:>7} {sm['rmse']:>9.3f} {sb['rmse']:>9.3f} "
                      f"{_delta_str(sm['rmse'], sb['rmse']):>9}")

        rank = pop.get("ranking", {})
        rm, rb = rank.get("model", {}), rank.get("baseline", {})
        if rm:
            print(f"\n  IDENTIFICATION — can it pick the returns? "
                  f"(haul base rate {rm['haul_base_rate']*100:.1f}%)")
            print(f"{'':<22} {'Model':>9} {'Baseline':>9}")
            print("-" * 42)
            print(f"{'Spearman rank corr':<22} {rm['spearman']:>9.3f} {rb['spearman']:>9.3f}")
            for n in sorted(rm.get("precision_at", {})):
                lbl = f"P(haul) in top-{n}"
                print(f"{lbl:<22} {rm['precision_at'][n]*100:>8.1f}% "
                      f"{rb['precision_at'].get(n, float('nan'))*100:>8.1f}%")
            for n in sorted(rm.get("mean_actual_at", {})):
                lbl = f"mean pts top-{n}"
                print(f"{lbl:<22} {rm['mean_actual_at'][n]:>9.2f} "
                      f"{rb['mean_actual_at'].get(n, float('nan')):>9.2f}")

        cal = pop.get("calibration", [])
        if cal:
            print(f"\n  CALIBRATION — is xP honest at face value?")
            print(f"{'xP range':<18} {'n':>6} {'pred':>8} {'actual':>8} {'gap':>8} {'haul%':>7}")
            print("-" * 60)
            for b in cal:
                gap = b["mean_actual"] - b["mean_pred"]
                rng = f"{b['pred_lo']:.1f}-{b['pred_hi']:.1f}"
                print(f"{rng:<18} {b['n']:>6} {b['mean_pred']:>8.2f} "
                      f"{b['mean_actual']:>8.2f} {gap:>+8.2f} {b['haul_rate']*100:>6.1f}%")

    print()


if __name__ == "__main__":
    from analysis.component_models import build_feature_rows, walk_forward_xp

    db = Session(bind=engine)

    print("Building features...")
    rows = build_feature_rows(db)
    print(f"Feature rows: {len(rows)}")

    print("Running walk-forward xP...")
    predictions = walk_forward_xp(rows)
    print(f"Predictions: {len(predictions)}")

    print("Building baseline (last-5, 60+ min, walk-forward)...")
    baseline_lookup = build_baseline_lookup(db)
    print(f"Baseline keys: {len(baseline_lookup)}")

    results = compare(predictions, baseline_lookup, db)
    print_comparison(results)

    db.close()
