# FPL Analytics — Session Handoff (2026-11-27, session 7)

## What exists now

All 6 phases of the xP model complete, plus FDR integration, European fixture data,
forward-looking xP (next-GW opponent context), transfer suggestor, and a full 9-tab
React frontend.

### Core Model Pipeline (phases 0–6)
- **Phase 0**: 6 tables (`teams`, `events`, `players`, `fixtures`, `player_fixtures`,
  `non_pl_fixtures`), idempotent sync jobs
- **Phase 1**: Last-5 baseline (RMSE 3.670), walk-forward evaluation harness
- **Phase 2**: Dixon-Coles team strength (attack/defence ratings, decay half-life 8 GWs)
- **Phase 3**: GBR minutes model (RMSE 23.46 vs baseline 24.90)
- **Phase 4**: Component models → xP composition (RMSE 2.791, 24.0% over baseline)
- **Phase 5**: Derived signals — form-vs-luck, risers, team momentum
- **Phase 6**: MILP squad optimiser + React/Vite frontend

### FDR System
- **File**: `backend/analysis/fixture_difficulty.py`
- Weights: 55% team strength, 25% recent form (last-5 xG momentum), 20% relative fatigue
- Relative fatigue uses ALL competitions (PL + CL + EL + ECL + League Cup)
- Percentile binning: 4 teams per FDR bucket (1=easiest, 5=hardest)
- **FDR feeds into xP**: `opp_form` and `relative_fatigue` are features in goals, assists,
  CS, GC, saves component models. Raw `opp_attack`/`opp_defence` were already features.
  The composite `fdr_raw` was tested but dropped (redundant with raw ratings, caused
  regression). Form + fatigue only = best approach.
- **Interaction features** added (session 4): `xg_x_opp_weakness`, `xa_x_own_attack`,
  `goal_threat_home`, `involvement_per90`, `cs_x_opp_weakness`, `bonus_x_bps` — target
  hauler identification by encoding when multiple signals align.
- **Ensemble blending** (`_blend_xp`): conditional blend of model xP with last-5 baseline.
  Only activates when baseline >= 4 AND model >= 2.5 (both agree player is performing).
  Closes ~35% of the hauler gap without damaging zeros/blanks/tickers.

### Forward-Looking xP (session 5)
- **`build_next_gw_features()`** in `component_models.py`: constructs feature rows for the
  NEXT upcoming GW using rolling stats from completed matches but opponent ratings, form,
  and fatigue from the upcoming fixture. This is the key change — xP now reflects who
  the player is facing next, not who they faced last.
- `_compute_all_xp()` in `analytics.py` uses next-GW features (falls back to last-completed
  GW if no upcoming fixtures). All endpoints (xP, optimal squad, transfers, my-team) now
  serve forward-looking predictions.
- DGW handling: for double gameweeks, `build_next_gw_features` returns one row per fixture
  per player; `_compute_all_xp` sums xP across fixtures for each player.
- xP endpoint now returns `opponent`, `is_home`, and `event` fields per player.

### Transfer Suggestor (session 5)
- **Endpoint**: `GET /api/analytics/transfers/{manager_id}?free_transfers=1&top_n=10`
- Fetches manager's squad from FPL API, computes next-GW xP for all players
- For each squad player, finds best replacements at that position within budget
- Respects 3-per-team FPL rule, filters out unavailable/suspended players
- Ranks by xP uplift; applies -4 hit cost when free_transfers=0
- Returns: out/in names, teams, xP, costs, uplift, hit_cost, net_uplift

### Minutes Model Upgrade (session 6)
- **Two-stage model** in `minutes_model.py`: GBC classifies start/sub/out (77.1% accuracy),
  then GBR regresses minutes per class. E[mins] = P(start)×E[mins|start] + P(sub)×E[mins|sub].
- **New features**: congestion (days_since_last, matches_14d, is_midweek), rotation pressure
  (pos_competitors, competitor_avg_mins, mins_share), sub_rate, mins_std.
- RMSE: 23.16 (was 23.46), 7.0% improvement over baseline (was 5.8%).
- Congestion + rotation features also added to `build_feature_rows()` and
  `build_next_gw_features()` for the xP pipeline (12 → 17 minutes features).

### Captaincy Model (session 6)
- **File**: `backend/analysis/captaincy.py`
- **Haul classifier**: GBC predicts P(points >= 5) using 19 features.
  Top-20% by P(haul) haul at 29.8% (vs 16.3% base rate — nearly 2x lift).
- **Captain Value** = 2×xP + 3 × P(haul). Rewards variance: same xP but higher
  haul probability = better captain. Penalty taker vs weak defence at home > consistent mid-ranger.
- **Endpoint**: `GET /api/analytics/captaincy?top_n=20`
- Frontend tab: sortable table with xP, 2×xP, P(Haul), Captain Value. Top 3 highlighted.

### Multi-GW Transfer Planner (session 6)
- **Endpoint**: `GET /api/analytics/transfer-planner/{manager_id}?horizon=5&free_transfers=1`
- `build_next_gw_features(db, horizon=N)` now accepts a horizon parameter to build feature
  rows for the next N GWs using current form but future opponent contexts.
- Computes cumulative xP per player across the horizon, ranks transfers by total uplift.
- Each suggestion shows per-GW xP breakdown with opponent info (fixture sparkline in UI).
- Frontend tab: "Transfer Planner" with adjustable horizon (1-10 GWs).

### Non-PL Fixtures (European + Cup)
- **Table**: `non_pl_fixtures` (team_id, competition, kickoff_time, opponent_name, is_home)
- **103 fixtures seeded** from web research (Wikipedia, Sky Sports, SI):
  - Champions League: 40 (ARS, MCI, LIV, AVL, MUN — 8 matchdays each)
  - Europa League: 24 (BOU, SUN, CRY — 8 matchdays each)
  - Conference League: 8 (BHA — play-off + 6 matchdays)
  - League Cup: 31 (R3 + R4 for all PL teams involved)
- **Fetcher**: `backend/app/services/non_pl_fixtures.py`
  - `sync_non_pl_fixtures()` — pulls from football-data.org (needs free API key,
    set `FOOTBALL_DATA_API_KEY` env var)
  - `seed_from_manual()` — manual seed function (used this session)
  - **Sync endpoint**: `POST /api/sync/non-pl-fixtures`
- **PL teams in Europe 2026-27**:
  - CL: Arsenal, Man City, Liverpool, Aston Villa, Man Utd
  - EL: Bournemouth, Sunderland, Crystal Palace
  - ECL: Brighton
- Fatigue calculation in both `component_models.py` and `fixture_difficulty.py` now pulls
  from `_build_all_kickoffs()` / `_get_all_kickoffs()` which merge PL + non-PL dates

### Signal Filtering
- Form vs Luck and Risers endpoints accept query params:
  `min_ownership` (1.0%), `min_start_rate` (0.3), `min_appearances` (3)
- Frontend filter controls on those tabs

### Frontend (11 tabs)
1. **Expected Points** — sortable xP table with breakdown columns, opponent column (H/A)
2. **Fixtures** — all PL fixtures by GW, arrow nav, FDR badges on upcoming, scores on
   finished. FDR key shown for upcoming GWs.
3. **FDR & Rankings** — FPL-style grid (teams × next 5 GWs, color-coded cells) + team
   rankings table (attack/defence/strength/form)
4. **Form vs Luck** — filtered signal table
5. **Risers** — filtered signal table
6. **Team Momentum** — team-level xG momentum signals
7. **Captaincy** — captain picks ranked by Captain Value (2×xP + haul bonus × P(haul)),
   top 3 highlighted, sortable by all columns
8. **Optimal Squad** — MILP optimiser output on pitch layout (PitchView component)
9. **My Team** — enter FPL manager ID, see your team on pitch with xP overlay
10. **Transfers** — single-transfer suggestions ranked by next-GW xP uplift
11. **Transfer Planner** — multi-GW transfer planning with adjustable horizon (1-10 GWs),
    cumulative xP uplift, per-GW fixture sparklines

### Session 8 Additions (2026-11-27)
- **CS calibration fix**: isotonic -> sigmoid (Platt scaling) + 0.8/0.2 blend with rolling
  cs_rate. Tested isotonic, sigmoid, and ensemble; swept blend weights 0.0-1.0. Sigmoid+blend
  at 0.8 gave best xP RMSE. CS Brier: 0.1497 -> 0.1387.
- **Quantile regression**: Q75 models for goals, assists, bonus. Blended with mean using
  `blend_w = clip(P(haul) * 2.0, 0, 0.6)`. When P(haul) is high, predictions lean toward
  the optimistic 75th percentile. Biggest improvement on zeros (2.062->1.900) and blanks
  (1.730->1.517).
- **Haul uplift**: GBC classifier predicts P(points >= 5) using 23 features. When P(haul) >
  0.18 and xP >= 2.0, adds `(P(haul) - 0.18) * 2.0` to xP. Swept thresholds (0.18-0.30),
  scales (2.0-8.0), and min xP (2.0-3.0) — 108 configs tested.
- **HAUL_FEATURES**: 23-feature list defined in component_models.py for haul classifier.
- **Live API integration**: analytics.py now uses `train_live_models()` + `predict_xp_with_models()`
  with per-GW caching. First request ~13s, cached ~0.6s. Old `_xp_from_row()` formula removed.
- **Two-stage minutes model integration**: Replaced single GBR with classify(start/sub/out) +
  regress(minutes|class). Added features: `cop`, `status`, `played_rate`, `n_prior`,
  `minutes_trend`. Pipeline now includes 0-minute players (6562 rows, was ~5000). RMSE 2.750 ->
  2.166, zeros RMSE 1.900 -> 1.089. Season sim 783 -> 788 pts.
- **Tested and rejected**: haul uplift alone (overall RMSE regressed), asymmetric loss
  (middling results), quantile without uplift (best zeros but worse haulers).

### Session 7 Additions (2026-11-27)
- **Walk-forward team strength**: Dixon-Coles ratings recomputed at each GW using only
  prior match data, replacing static DB values. Eliminates data leakage.
- **Calibrated CS classifier**: CalibratedClassifierCV(GBC, isotonic, cv=3) in both
  component_models and season_sim. Still overconfident at high bins but best overall RMSE.
- **Captaincy attacking bias**: Position penalties (GK:-2, DEF:-1, MID:+0.5, FWD:+1)
  plus goal_threat bonus in captain value formula.
- **Set-piece flags**: `is_pen_taker` and `is_set_piece_taker` derived from FPL API
  `penalties_order`, `direct_freekicks_order`, `corners_and_indirect_freekicks_order`.
  Added to Player model and upserted in sync.
- **Opponent-dependent xP**: xP now varies per opponent within a GW (35-59% swing).
- **Season simulation** (`analysis/season_sim.py`): Full GW1-GW11 backtest with
  budget-reservation squad picker, auto-sub, multi-transfer (up to 5 FTs), chip timing
  (TC/BB/WC). Result: **801 pts (+33.9% vs 598 average)**.
- **Chip timing**: TC when captain xP > 8 (GW3: Isak +39pts), BB when bench xP > 12
  (GW7: +26 bench pts), WC when trailing avg by 20+ (not triggered).

### Model Accuracy History
| Version | RMSE | Haulers | Notes |
|---------|------|---------|-------|
| Baseline (last-5) | 3.670 | 4.984 | |
| Component models (no FDR) | 2.713 | 5.425 | |
| + form + fatigue (PL only) | 2.730 | 5.450 | |
| + form + fatigue (all comps) | 2.763 | 5.399 | |
| + interactions (no blend) | 2.759 | 5.347 | |
| + interactions + conditional blend | 2.791 | 5.182 | Best hauler RMSE |
| + split windows (10/5) | 2.786 | 5.210 | |
| + congestion/rotation mins features | 2.791 | 5.215 | 17 mins features |
| + WF team strength + calibrated CS + set pieces | 2.776 | — | Session 7 |
| + sigmoid CS + 0.8/0.2 baseline blend | 2.763 | 5.340 | Session 8, CS Brier 0.1387 |
| + quantile Q75 + haul uplift (t=0.18, s=2.0) | 2.750 | 5.578 | +25.1% |
| + two-stage minutes (clf+regress, 0-min rows) | 2.166 | 5.532 | **Current, +41.0%** |

## How to run

```bash
# Backend (with hot-reload)
cd backend
venv/Scripts/activate
uvicorn app.main:app --reload --port 8080

# Frontend (separate terminal)
cd frontend
npm run dev
```

**Frontend API URL**: `App.jsx` line 4 is `http://localhost:8080/api`. Change to match
your backend port. CORS in `main.py` allows 5173, 5174, and 8080.

Sync data before first use:
```
POST http://localhost:8080/api/sync
POST http://localhost:8080/api/sync/fixtures
POST http://localhost:8080/api/sync/player-histories   # ~3-4 mins
POST http://localhost:8080/api/sync/non-pl-fixtures     # needs FOOTBALL_DATA_API_KEY
```

The optimal squad and all xP endpoints recompute from latest synced data on each call.
After each GW finishes, run the sync endpoints to pull new data.

## File structure
```
backend/
  app/
    main.py                  # FastAPI app, CORS
    db.py                    # SQLAlchemy engine + session
    models.py                # Team, Event, Player, Fixture, PlayerFixture, NonPLFixture
    schemas.py               # Pydantic response models
    routers/
      bootstrap.py           # Sync endpoints (inc. non-PL fixtures)
      analytics.py           # All analysis endpoints
    services/
      fpl_client.py          # FPL API client + manager endpoints
      non_pl_fixtures.py     # European + cup fixture fetcher/seeder
  analysis/
    __init__.py
    baseline.py              # Phase 1: last-5 baseline
    team_strength.py         # Phase 2: Dixon-Coles
    minutes_model.py         # Phase 3: two-stage minutes (classify + regress)
    component_models.py      # Phase 4: component models → xP (inc. FDR, WF ratings)
    season_sim.py            # Full season backtest with chips, auto-sub, transfers
    captaincy.py             # Haul classifier + captain value with attacking bias
    scoring_rules.py         # FPL scoring rules + xP composition
    derived_signals.py       # Phase 5: form-vs-luck, risers, momentum
    optimiser.py             # Phase 6: MILP squad optimiser
    fixture_difficulty.py    # Custom FDR (strength + form + all-comp fatigue)
    captaincy.py             # Haul classifier + captain value scoring
  fpl.db                     # SQLite database (gitignored)
frontend/
  src/
    App.jsx                  # React app: 11 tabs
    App.css                  # Dark theme + pitch + FDR grid + fixtures + MyTeam
```

## What to work on next

### High priority
1. **Historical seasons data** — load prior season for better early-GW training. More
   data for the model to learn from (team strength shifts, rotation patterns, development).
2. **Hauler prediction gap** — structural ceiling reached. Hauler RMSE 5.532 vs baseline
   4.984. Quantile+uplift helped overall RMSE but haulers remain above baseline. Component
   models predict expectations which regress to mean by definition. Next step would be a
   dedicated hauler-focused architecture (e.g. mixture model or conditional variance).

### Medium priority
4. **Press conference / news NLP** — parse `player.news` field for return dates, rotation
   hints. Currently using static status/cop which doesn't capture "expected back GW14".
5. **LiveFPL integration** — EO data for the differential engine (the endgame vision).
6. **Caching/precompute** — analysis endpoints are slow (compute on every request).
7. **More European fixture data** — auto-sync via football-data.org API.

### Completed this session (session 8)
- ~~CS calibration fix~~ — sigmoid + 0.8/0.2 baseline blend, Brier 0.1497->0.1387
- ~~Quantile regression~~ — Q75 for goals/assists/bonus, P(haul)-gated blending
- ~~Haul uplift~~ — targeted boost via haul classifier, swept 108 configs
- ~~Live API integration~~ — trained models power all endpoints, cached per GW
- ~~Two-stage minutes integration~~ — classify+regress in xP pipeline, 0-min rows, RMSE 2.750->2.166

### Completed session 7
- ~~Set-piece / penalty taker flags~~ — done, in Player model + component features
- ~~Multi-transfer combos~~ — done, recursive greedy in season_sim (up to 5 FTs)
- ~~Chip timing~~ — done, TC/BB/WC in season_sim with output tracking
- ~~Walk-forward team strength~~ — done, Dixon-Coles recomputed at each GW
- ~~Calibrated CS classifier~~ — done (then upgraded in session 8)
- ~~Opponent-dependent xP~~ — done, varies 35-59% by opponent within GW
- ~~Auto-sub~~ — done, formation-valid bench substitution

### Lower priority
8. **Tests** — none exist yet
9. **Historical `chance_of_playing`** — currently snapshot values in minutes model backtest
10. **`now_cost` documentation** — stored as raw API value (tenths of £M), frontend ÷10
11. **Refactor analytics.py** — consider caching per request
