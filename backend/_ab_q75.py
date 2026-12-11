import sys, os
sys.path.insert(0, ".")
from app.db import engine
from sqlalchemy.orm import Session
from analysis.component_models import build_feature_rows, walk_forward_xp
from analysis.evaluate import build_baseline_lookup, compare

db = Session(bind=engine)
print("building rows..."); rows = build_feature_rows(db); print("rows:", len(rows))
print("walk-forward (one pass, emits both variants)..."); preds = walk_forward_xp(rows)
print("preds:", len(preds))
base = build_baseline_lookup(db)

def hdr(tag, preds, key):
    pp = [{**p, "predicted_points": p[key]} for p in preds]
    res = compare(pp, base, db)
    print(f"\n######## {tag} ########")
    for pop, d in res["populations"].items():
        m, b = d["overall"]["model"], d["overall"]["baseline"]
        rk = d["ranking"]["model"]; rb = d["ranking"]["baseline"]
        delta = (b["rmse"]-m["rmse"])/b["rmse"]*100
        sp = rk.get("spearman", float('nan'))
        p20 = rk.get("mean_actual_at",{}).get(20, float('nan'))
        p50 = rk.get("mean_actual_at",{}).get(50, float('nan'))
        h1 = rk.get("precision_at",{}).get(1, float('nan'))
        print(f"  {pop:18} n={m['n']:5} RMSE {m['rmse']:.3f} vs base {b['rmse']:.3f} ({delta:+.1f}%) | Spear {sp:.3f} (base {rb.get('spearman',float('nan')):.3f}) | mean top20 {p20:.2f} top50 {p50:.2f} | P(haul)@1 {h1*100:.0f}%")

hdr("CURRENT (Q75 blend)", preds, "predicted_points")
hdr("NO Q75 (raw means)", preds, "predicted_points_noq75")
db.close()
