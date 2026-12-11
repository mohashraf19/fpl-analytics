import sys, numpy as np
sys.path.insert(0, ".")
print("start", flush=True)
from app.db import engine
from sqlalchemy.orm import Session
import analysis.component_models as C
from analysis.component_models import build_feature_rows, walk_forward_xp, _get_historical_rows
from analysis.evaluate import build_baseline_lookup, compare

db = Session(bind=engine)
rows = build_feature_rows(db); print("rows:", len(rows), flush=True)
hist = _get_historical_rows(); print("hist:", len(hist), flush=True)
ag = {(r["player_id"], r["fixture_id"]): r.get("actual_goals", 0) for r in rows}
etype = {(r["player_id"], r["fixture_id"]): r["element_type"] for r in rows}

C._AB_HYBRID_GOALS = True
print("pooled walk-forward (emits full + hybrid)...", flush=True)
preds = walk_forward_xp(rows, historical_rows=hist)
print("preds:", len(preds), flush=True)
base = build_baseline_lookup(db)

def arm(tag, key):
    pp = [{**p, "predicted_points": p[key]} for p in preds]
    res = compare(pp, base, db)
    print(f"\n#### {tag} ####", flush=True)
    for pop, d in res["populations"].items():
        m, b = d["overall"]["model"], d["overall"]["baseline"]
        rk = d["ranking"]["model"]
        delta = (b["rmse"]-m["rmse"])/b["rmse"]*100
        print(f"  {pop:18} RMSE {m['rmse']:.3f} ({delta:+.1f}%) | Spear {rk.get('spearman',float('nan')):.3f} | top20 {rk.get('mean_actual_at',{}).get(20,float('nan')):.2f} top50 {rk.get('mean_actual_at',{}).get(50,float('nan')):.2f}", flush=True)

arm("FULL-POOLED", "predicted_points")
arm("HYBRID (goals/assists current-only)", "predicted_points_hybrid")
print("\n(unpooled v5 ref: all +18.1%/0.400, played +10.2%/0.233, started +2.6%/0.050; top20/top50 started 4.35/4.25)", flush=True)

def decile_cal(tag, gkey):
    att = [(p[gkey], ag.get((p["player_id"],p["fixture_id"]),0)) for p in preds
           if etype.get((p["player_id"],p["fixture_id"])) in (3,4)]
    att.sort(key=lambda t:-t[0]); n=len(att); top=att[:max(1,n//10)]
    print(f"  {tag:12} top-decile MID/FWD: pred_goals {np.mean([t[0] for t in top]):.3f} vs actual {np.mean([t[1] for t in top]):.3f} (n={len(top)})", flush=True)
print("\n#### goals top-decile calibration ####", flush=True)
decile_cal("full-pooled", "pred_goals")
decile_cal("hybrid", "pred_goals_hybrid")
db.close(); print("done", flush=True)
