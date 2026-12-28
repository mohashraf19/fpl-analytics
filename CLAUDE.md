# CLAUDE.md — fpl-analytics

## What this project is

A Fantasy Premier League expected-points (xP) model and analytics platform, built from
scratch. The owner (Mo) uses it to make real FPL decisions: spotting players whose role
is improving, distinguishing genuine form from luck, and tracking team strength.

**The primary goal is deep skill-building, not shipping a demo.** Treat this as the most
important line in this file. See "How to work with me" below — it changes how you should
respond to almost every request.

## How to work with me

I learn by attempting first. Default behaviour:

- **Do not write code for a task I haven't attempted yet.** Set up the problem, name the
  design decisions, and ask me what I'd do. Point at the tradeoffs, not the answer.
- **When I show you code, review it Socratically.** Ask questions that expose the bug or
  the weakness before you name it. If something is outright wrong, say so plainly — don't
  make me guess for the sake of pedagogy.
- **Exceptions where you should just write it:** boilerplate I've already done once
  elsewhere in the repo, mechanical refactors, test scaffolding, and anything I explicitly
  say "just write this".
- **Explain the *why* behind conventions**, especially statistical ones. "Use walk-forward
  validation" is useless without "because a random split leaks future information into
  training and will make your backtest look 30% better than reality".
- Push back on my design decisions when they're wrong. I'd rather be corrected than
  agreed with. If I propose something that will work now but break in phase 3, say so.
- Don't pad responses with recaps of what I just said or summaries of what you're about to
  do. Bottom line first.

## Stack

- **Backend:** FastAPI, SQLAlchemy 2.x, SQLite (`backend/fpl.db`, gitignored)
- **Frontend:** React + Vite (not yet started)
- **Modelling:** Python — pandas, scikit-learn, XGBoost. Keep model code importable and
  runnable outside the API process.
- Python deps in `backend/requirements.txt`. Virtualenv at `backend/venv/` (gitignored).

Run the API: `cd backend && uvicorn app.main:app --reload`

## Data sources — read this before writing any fetcher

### Official FPL API (free, no auth, no key)

Base: `https://fantasy.premierleague.com/api`

| Endpoint | Gives you |
|---|---|
| `bootstrap-static/` | All players, teams, gameweek (event) metadata, current prices |
| `fixtures/` | All fixtures, with `event`, both team ids, kickoff, finished flag, difficulty |
| `element-summary/{player_id}/` | Per-player per-fixture history — **the backbone of the fact table** |
| `event/{gw}/live/` | Live stats for an in-progress gameweek |

Notes:
- `now_cost` is in **tenths of a million**: `105` means £10.5m. Convert at the API
  boundary or the presentation layer — pick one, document it, never convert twice.
- `element_type`: 1=GK, 2=DEF, 3=MID, 4=FWD.
- `form` from the API is just a points average. It is a **weak feature and never a
  target.** It carries no information about whether form is real.
- `element-summary` is one request per player (~700 players). Throttle it, cache it, and
  only refetch players whose data could have changed.

### Understat (free, fragile)

Source for xG, xA, shots, key passes, and team-level xG/xGA/deep/PPDA.

- No official API. `robots.txt` disallows crawling. Use a community wrapper
  (e.g. `understatapi`), throttle requests hard, and **cache every raw response to disk**
  so development never re-hits the site.
- The widely-cited `vaastav` historical mirror **stops at 2024-25.** Don't build on it as
  a live source.
- **Player ID mapping FPL ↔ Understat is a real subproject.** Names differ (`web_name`
  vs full names, accents, duplicate surnames). Build an explicit `player_mapping` table,
  populate it with fuzzy matching, and emit a report of unmatched players for manual
  review. Never silently drop unmatched players — that biases the dataset.

### LiveFPL (free, no auth)

Source for effective ownership (EO), live rank, captaincy percentages, and differential
analysis data that the official API does not provide.

- EO is the key input for differential strategy: a 15-point haul from a player owned by
  90% of managers barely moves your rank, but the same haul from a 5%-owned player is a
  massive swing. EO data makes this quantifiable.
- **Future vision:** build a personalized differential engine powered by LiveFPL EO data
  combined with our xP model. Layer agentic AI on top to surface the best statistical
  plays — transfers, captaincy, bench decisions — tailored to the user's rank, team, and
  remaining chips. This is the endgame: not just "who will score?" but "who will move
  *my* rank?"
- Integration is a Phase 5–6 concern. For now, design the `player_fixture` table with EO
  in mind (nullable `effective_ownership` column) so we don't need a migration later.

### FBref — DO NOT USE for advanced stats

On 2026-01-20 Sports Reference removed all advanced statistics from FBref after Opta
terminated their data agreement. xG, xA, progressive passes, shot-creating actions are
**gone**. Only basic stats remain. Any tutorial, blog post or repo built on FBref xG
predates this and will not run. Do not propose FBref as a source for underlying numbers.

## Architecture rules

### 1. Never regress total FPL points directly

This is the core modelling rule. Model each scoring component separately and compose
through the official scoring rules:

```
E[minutes]  →  E[goals], E[assists], E[clean sheet], E[saves],
               E[defensive contributions], E[bonus], E[cards]
            →  compose via scoring rules  →  xP per player per fixture
```

Why: a direct points model can't be debugged, can't be partially corrected when I have
information it lacks (confirmed suspension, press-conference rotation hint), can't be
validated component-by-component, and can't explain *why* it projects 6 points.

### 2. The fact table is per player per FIXTURE, not per gameweek

`player_fixture` primary key: `(player_id, fixture_id)`.

This is deliberate and load-bearing:
- **Double gameweeks** are two rows. Gameweek totals are `SUM(...) GROUP BY event`.
- **Blanks** are zero rows — no null handling needed.
- **Postponed/rescheduled fixtures** just change the `event` on the fixture row.

Projections follow the same shape: compute xP **per fixture**, aggregate to gameweek on
read. Never store a gameweek xP total. If a player is injured or sent off in the first
match of a DGW, the second fixture's expectation must change — that only works if the
aggregate is derived, not stored.

### 3. Team strength is estimated, not taken from FPL

FPL's `difficulty` fields are preseason assumptions and go stale by October. Estimate
separate attack and defence ratings per team from xG for/against with exponential time
decay. Each fixture then yields expected goals for and against for both sides. The decay
half-life is a hyperparameter — tune it against the backtest, don't guess it.

### 4. All sync jobs are idempotent

Every fetcher must be safe to re-run. Upsert, never blind insert. I will re-run these
constantly during development.

## Evaluation discipline — non-negotiable

**The evaluation harness is built in phase 1, before any model beyond the baseline.**
If the harness is written after the model, I will unconsciously tune to the test set.

- **One harness, one place.** `analysis/evaluate.py` is the only place model and
  baseline are compared. It recomputes the baseline from data (never a pasted
  constant), scores both on **identical rows**, and reports every number against
  three populations: all rows, played (1+ min), started (60+ min). Report the
  population alongside any RMSE — a figure without one is meaningless, and that
  omission is exactly what produced a phantom +41%.
- **Baseline:** mean points over last 5 appearances. Every model must beat this, and the
  margin is the only evidence that a model is working.
- **Walk-forward only.** For gameweek `N`, train and compute features using data from
  gameweeks `< N` exclusively. A random train/test split leaks future information and is
  always wrong here.
- **Two metric families, two jobs. Don't mix them up.**
  - **Accuracy of the estimate:** RMSE primary, MAE secondary, plus a calibration
    curve (bin by predicted xP, compare mean predicted against mean actual).
  - **Quality of the decision:** Spearman rank correlation, and haul rate in the
    top N per gameweek. This is what actually moves rank.
- **Segment by return bucket — but never judge hauler identification by hauler RMSE.**
  Bucket RMSE is useful for spotting where the estimate is biased. It is *not* a
  measure of whether the model finds haulers, and reading it that way sends you
  the wrong direction. A predictor of the true conditional mean minimises RMSE by
  construction, and therefore scores badly on any bucket selected by outcome —
  conditioning on `actual >= 5` keeps only the cases where reality beat the mean.
  The last-5 baseline "wins" that bucket purely by being noisy: it guesses high
  sometimes, so it occasionally lands near a haul. The only way to copy that is to
  widen your own predictions, which costs accuracy everywhere else.

  Measured on this project's data, the two families disagree completely:

  | | Model | Baseline |
  |---|---|---|
  | Hauler-bucket RMSE | 5.63 | 4.81 *(baseline "wins")* |
  | Spearman rank corr | **0.409** | 0.199 |
  | Haul rate in top 1 | **40.0%** | 10.0% |
  | Haul rate in top 5 | **38.0%** | 18.0% |
  | Avg points, top pick | **4.40** | 1.30 |

  Base haul rate is 18.8%. The model is roughly 4x better than the baseline at the
  job that matters and "17% worse" at a metric that cannot measure it. `HAUL_UPLIFT_SCALE`
  exists because someone optimised the wrong one.
- Also segment by position. GK/DEF and MID/FWD fail in different ways.
- Report the baseline's number alongside every model's number, every time.

Reference point: OpenFPL (arXiv 2508.09992) is an open-source method using only FPL API +
Understat data that achieves accuracy comparable to FPL Review's paid Massive Data Model
— better on tickers and haulers, worse on zeros and blanks. Its stated weakness is the
absence of expected-minutes data. **That tells us minutes prediction is where the edge
is**, not xG modelling. Everyone has xG.

## Build phases

Current phase: **4+ — v10 distributional + position-aware served xP live
(MODEL_VERSION=10), season sim working.**

- [x] **Phase 0 — Data foundation.** Tables: `teams`, `fixtures`, `players`,
      `player_fixture`, `events`. Sync jobs for bootstrap, fixtures,
      element-summary. Understat blocked by Cloudflare — FPL API xG adequate.
- [x] **Phase 1 — Baseline + evaluation harness.** Last-5 baseline, walk-forward
      backtest, segmented metrics (by position, by return bucket). RMSE primary.
- [x] **Phase 2 — Team strength.** Dixon-Coles attack/defence ratings with exponential
      decay (half-life=8). Walk-forward: recomputed at each GW using only prior data.
- [x] **Phase 3 — Minutes model.** Two-stage model (classify start/sub/out +
      regress minutes per class) — now **integrated into xP pipeline**. Features:
      avg_minutes, start_rate, sub_rate, mins_std, congestion, rotation pressure,
      pos_competitors, minutes_trend, riser_score. (`cop`/`status`/set-piece/pen
      order were pulled — only current values exist and they leaked present state
      onto historical rows; availability is applied live via `apply_availability`.)
      Pipeline includes 0-minute players so the classifier learns who gets benched.
- [x] **Phase 4 — Component models.** Goals, assists, bonus are **GBR mean only**
      (the mean+Q75 blend was inert — `goals_q75≈0` for every player — and was
      removed; the `HAUL_UPLIFT_SCALE` mean-inflation hack is banned and gone).
      CS: CalibratedClassifierCV(GBC, sigmoid) + 0.8/0.2 blend with rolling cs_rate.
      GC: Ridge, gated by P(60+). Saves: Ridge (GK). Cards: rolling rates. Features
      include opponent strength, home/away, congestion, rotation pressure,
      interaction terms. Chip timing (TC/BB/WC), auto-sub, multi-transfer combos
      (up to 5 banked FTs).
- [x] **Phase 4+ — distributional composition + served-xP policy.**
      - **Distributional λ (v8/v9).** `compute_points_distribution` composes
        `Σ_k P(k)·pts(k)` per component (CS⟺gc=0 coupling; empirical
        P(bonus|returns,pos) tail), yielding native `p_haul`, ceiling, floor. Its
        mean == `total_xp` by construction — it does **not** inflate hauler means
        (that would be the banned HAUL_UPLIFT_SCALE error). Captaincy ranks on the
        native `p_haul`.
      - **Position-aware served xP (v10, MODEL_VERSION=10).**
        `component_models._served_xp(element_type, model_xp, baseline_pts, dist_mean)`
        — MID/FWD rank on the **unblended distributional mean**; GK/DEF keep
        `_blend_xp` toward last-5 `pts_per_app` (defender CS+defcon returns the
        composed dist under-weights at the very top). Wired into walk_forward_xp,
        predict_xp_with_models (per-fixture dist for *every* row → DGW accumulation),
        and season_sim. Bumping MODEL_VERSION invalidates the on-disk model cache;
        a composition-only change needs only a backend restart.
      - **GC 60-min gate (shipped 2026-12-10).** GC penalty now `× P(60+)` in
        `scoring_rules.compute_expected_points` — the FPL goals-conceded penalty
        only applies to players who reach 60 minutes (was applied regardless).

      **Honest walk-forward numbers** (`analysis/evaluate.py`, v10 served xP, model
      and baseline scored on identical rows; latest full run = 8588 rows):

      | Population | Model RMSE | vs baseline | Spearman | mA@5 |
      |---|---|---|---|---|
      | all rows | 2.850 | +19.9% | 0.441 | 4.02 |
      | played (1+ min) | 3.057 | +12.0% | 0.263 | 4.33 |
      | started (60+ min) | 3.314 | +4.3% | 0.070 | 4.60 |

      RMSE is the accuracy family; Spearman and mA@5 (mean actual points in the
      top-5 per GW) are the decision family — never judge haulers by hauler-bucket
      RMSE (see Evaluation discipline). The previously reported "RMSE 2.166, +41.0%"
      was a population artifact (baseline on 60+ rows, model on all rows).
- [ ] **Phase 5 — Derived signals.** Form-vs-luck (xG90 over/underperformance over a 4-6
      match window), risers (slope of minutes share and shot share vs season baseline),
      team momentum. `analysis/derived_signals.py` exists with form-vs-luck.
- [ ] **Phase 6 — Optimiser + frontend.** React/Vite frontend started (15 tabs). MILP
      optimiser in `analysis/optimiser.py`. LiveFPL EO integration planned.

### Remaining improvements
- **Composed xP caps ~7-8 while haulers return 9-20** — inherent to composing
  through expectations. Handled for *decisions* by ranking captaincy on the
  distributional `p_haul`/ceiling rather than the mean (the Q75-blend and
  distributional-λ fixes are **done** — v4/v8/v9). The remaining *accuracy* gap is
  GBR elite shrinkage: squared-error on zero-inflated counts regresses premiums
  toward the base rate. A Poisson-loss goals estimator was tested and **rejected**
  (over-regularised the elites the current hybrid already un-squashes) — don't
  re-attempt without a new reason.
- **Minutes accuracy for nailed starters is a dead end for xP** (tested + rejected
  2026-12-10). FPL appearance points are a step function (1'/60' thresholds), so
  sharpening a nailed player's E[minutes] changes zero points — they clear 60 in
  both estimate and reality. Classifier calibration and a nailed-minutes blend both
  washed out. Minutes only moves points at the boundaries (play/no-play, rotation
  55-vs-65'), already covered by the model + `apply_availability`.
- Snapshot `cop`, `status`, `penalties_order` and set-piece order per GW at sync
  time. They were removed from all training feature lists because only current
  values exist, which leaked present-day state onto historical rows. Availability
  is now applied live via `apply_availability`, but as features they are gone
  until there is history to train on.
- Populate `player_fixture.effective_ownership`. Until then the captaincy
  differential term runs on a neutral constant (see `NEUTRAL_OWNERSHIP`).
- Historical seasons data for better early-GW training
- Press conference NLP for rotation signals (lowest priority)

## Code conventions

- Imports at the top of the file. (`services/fpl_client.py` currently violates this —
  fix when touching it.)
- **Pydantic response models on every endpoint.** Never return raw SQLAlchemy objects;
  it leaks internals and breaks serialization.
- Routers thin, services hold logic, models hold schema only.
- Model/analysis code lives outside the API package and must be runnable as a script.
- Type hints on function signatures.
- Prefer explicit SQL/ORM queries over fetching rows and filtering in Python. Say why when
  it matters (it matters for `player_fixture`, which grows to ~25k rows per season).

## Known gotchas

- `now_cost` is tenths of a million. Decide where conversion happens; never twice.
- FPL scoring rules changed recently — defensive contributions were added. **Verify
  current rules against the official site before implementing the scoring composition.**
  Do not take scoring rules from a tutorial, a blog, or from model memory. Verified
  vs LiveFPL 2026-12: DefCon = **2 pts**, threshold DEF=10 (CBIT) / MID-FWD=12
  (CBIRT), **CS-independent**, all outfield, no documented minutes requirement; goal
  GK=10/DEF=6/MID=5/FWD=4; CS GK-DEF=4/MID=1/FWD=0 (needs 60+); GC −1 per 2 for
  GK/DEF (needs 60+); appearance 1pt <60 / 2pt 60+.
- `GET /api/players` currently returns raw ORM objects with no response model.
- Players change teams mid-season. `players.team` is current, not historical — join
  historical team through `fixtures`, not through `players`.
- Many "best FPL model" sites are AI-generated affiliate content with confident accuracy
  claims and no published methodology or backtest. Don't cite them. Trusted references:
  FPL Review (the accuracy benchmark), LiveFPL (live rank/EO), Fantasy Football
  Scout/Hub (Opta stats + team news).

## Things not to do

- Don't propose FBref for xG or other advanced stats (removed 2026-01-20).
- Don't build a model before the evaluation harness exists.
- Don't use a random train/test split.
- Don't store gameweek-level xP totals.
- Don't regress total points directly.
- Don't use the FPL API's `form` field as a target or a strong feature.
- Don't write the implementation for a new concept before asking me how I'd approach it.