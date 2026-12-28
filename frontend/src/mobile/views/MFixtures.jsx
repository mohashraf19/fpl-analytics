import { useState, useMemo } from 'react'
import { PosBadge } from '../primitives'

const FDR_WORD = { 1: 'very easy', 2: 'easy', 3: 'average', 4: 'hard', 5: 'very hard' }

function FixtureRow({ f }) {
  const dh = f.fdr_home || 3, da = f.fdr_away || 3
  return (
    <div className="m-fix">
      <span className="m-fix-side">
        <span className={`m-fdr fdr-${dh}`} title={FDR_WORD[dh]}>{dh}</span>{f.team_h}
      </span>
      <span className="m-fix-vs">{f.finished ? `${f.team_h_score}-${f.team_a_score}` : 'vs'}</span>
      <span className="m-fix-side">{f.team_a}<span className={`m-fdr fdr-${da}`} title={FDR_WORD[da]}>{da}</span></span>
    </div>
  )
}

export function MAllFixtures({ app }) {
  const fixtures = app.allFixtures
  const byEvent = useMemo(() => {
    const m = {}
    for (const f of fixtures) { if (f.event) (m[f.event] ||= []).push(f) }
    return m
  }, [fixtures])
  const events = Object.keys(byEvent).map(Number).sort((a, b) => a - b)
  const initial = app.currentGw || events.find(gw => byEvent[gw].some(f => !f.finished)) || events[0]
  const [gw, setGw] = useState(initial)
  const list = byEvent[gw] || []

  return (
    <div>
      <div className="m-gwnav">
        <button disabled={gw <= events[0]} onClick={() => setGw(gw - 1)}>←</button>
        <span>Gameweek {gw}</span>
        <button disabled={gw >= events[events.length - 1]} onClick={() => setGw(gw + 1)}>→</button>
      </div>
      <div className="m-list">
        {list.map(f => <FixtureRow key={f.id} f={f} />)}
      </div>
    </div>
  )
}

export function MTicker({ app }) {
  const data = app.fixtureTickerData
  if (!data) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <p className="m-note">Best fixture runs — each player's upcoming opponents coloured by difficulty.</p>
      <div className="m-list">
        {data.map(p => (
          <div key={p.player_id} className="m-card">
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
              <span className="m-row-name"><PosBadge pos={p.pos} /> &nbsp;{p.web_name} <span style={{ color: 'var(--text-muted)', fontWeight: 400 }}>· {p.team}</span></span>
              <span className="m-row-xp" style={{ fontSize: 16 }}>{(p.total_xp ?? 0).toFixed(1)}</span>
            </div>
            <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
              {p.fixtures.map(fx => (
                <span key={fx.fixture_id} className={`m-fdr fdr-${fx.difficulty || 3}`} style={{ padding: '2px 7px', minWidth: 'auto' }}
                  title={`${fx.opponent} (${fx.is_home ? 'home' : 'away'}) · ${FDR_WORD[fx.difficulty || 3]}`}>
                  {fx.opponent} ({fx.is_home ? 'H' : 'A'}) {fx.difficulty || 3}
                </span>
              ))}
            </div>
          </div>
        ))}
      </div>
    </div>
  )
}

export function MRankings({ app }) {
  const rows = app.rankingsData
  const upcoming = useMemo(() => {
    const byTeam = {}
    const gw = app.currentGw || 0
    for (const f of app.fdrData || []) {
      if (f.event < gw) continue
      const add = (sn, opp, home, fdr) => {
        (byTeam[sn] = byTeam[sn] || []).push({ id: f.fixture_id, opp, home, fdr })
      }
      add(f.team_h_name, f.team_a_name, true, f.fdr_home)
      add(f.team_a_name, f.team_h_name, false, f.fdr_away)
    }
    for (const sn in byTeam) byTeam[sn].sort((a, b) => a.id - b.id)
    return byTeam
  }, [app.fdrData, app.currentGw])
  if (!rows?.length) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <p className="m-note">Estimated team strength from xG with time decay (not FPL&apos;s preseason difficulty). Next fixtures coloured by difficulty.</p>
      <div className="m-list">
        {rows.map(t => (
          <div key={t.team_id} className="m-card">
            <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
              <span className="m-row-rank">{t.rank}</span>
              <span className="m-row-main" style={{ flex: 1 }}>
                <span className="m-row-name">{t.team_name}</span>
                <span className="m-row-meta">Atk {t.attack_rating?.toFixed(2)} · Def {t.defence_rating?.toFixed(2)}</span>
              </span>
              <span className="m-row-trail">
                <span className="m-row-xp">{t.strength_score?.toFixed(2)}</span>
                <span className="m-row-xp-label">strength</span>
              </span>
            </div>
            {(upcoming[t.short_name] || []).length > 0 && (
              <div style={{ display: 'flex', gap: 5, flexWrap: 'wrap', marginTop: 8 }}>
                {(upcoming[t.short_name] || []).slice(0, 5).map(fx => (
                  <span key={fx.id} className={`m-fdr fdr-${fx.fdr || 3}`} style={{ padding: '2px 7px', minWidth: 'auto' }}
                    title={`${fx.opp} (${fx.home ? 'home' : 'away'}) · ${FDR_WORD[fx.fdr || 3]}`}>
                    {fx.opp} ({fx.home ? 'H' : 'A'}) {fx.fdr || 3}
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}
      </div>
    </div>
  )
}

export function MProbabilities({ app }) {
  const d = app.fixtureProbData
  const [view, setView] = useState('cs')
  if (!d) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <div className="m-toggle">
        <button className={view === 'cs' ? 'active' : ''} onClick={() => setView('cs')}>Clean sheets</button>
        <button className={view === 'goals' ? 'active' : ''} onClick={() => setView('goals')}>Goal scorers</button>
      </div>
      <div className="m-list">
        {view === 'cs' && d.clean_sheets.map((c, i) => (
          <div key={i} className="m-row" style={{ cursor: 'default' }}>
            <span className="m-row-main">
              <span className="m-row-name">{c.team}</span>
              <span className="m-row-meta">vs {c.opponent} ({c.is_home ? 'H' : 'A'}) · GW{c.event}</span>
            </span>
            <span className="m-row-trail"><span className="m-row-xp">{Math.round(c.cs_probability * 100)}%</span><span className="m-row-xp-label">CS prob</span></span>
          </div>
        ))}
        {view === 'goals' && d.goal_scorers.map((g, i) => (
          <div key={i} className="m-row" style={{ cursor: 'default' }}>
            <span className="m-row-main">
              <span className="m-row-name"><PosBadge pos={g.pos} /> &nbsp;{g.web_name}</span>
              <span className="m-row-meta">{g.team} vs {g.opponent} ({g.is_home ? 'H' : 'A'})</span>
            </span>
            <span className="m-row-trail"><span className="m-row-xp">{Math.round(g.goal_probability * 100)}%</span><span className="m-row-xp-label">goal prob</span></span>
          </div>
        ))}
      </div>
    </div>
  )
}
