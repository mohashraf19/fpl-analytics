import { ArrowRight } from 'lucide-react'
import { PosBadge } from '../primitives'

function SuggCard({ outName, outTeam, inName, inTeam, uplift, hit, isFree }) {
  return (
    <div className="m-card m-sugg">
      <div className="m-sugg-row">
        <span className="m-sugg-out">{outName}<small>{outTeam}</small></span>
        <ArrowRight size={16} strokeWidth={2} />
        <span className="m-sugg-in">{inName}<small>{inTeam}</small></span>
      </div>
      <div className="m-sugg-foot">
        <span className="m-sugg-uplift" style={{ color: uplift >= 0 ? 'var(--accent)' : 'var(--red)' }}>
          {uplift >= 0 ? '+' : ''}{(uplift ?? 0).toFixed(2)} xP
        </span>
        <span className="m-sugg-hit">{isFree ? 'Free' : `−${hit} hit`}</span>
      </div>
    </div>
  )
}

function needLink(app) { return !app.managerId }

export function MTransfers({ app }) {
  const d = app.transfersData
  if (needLink(app)) return <div className="m-empty">Link your FPL team (tap the account icon) to see transfer suggestions.</div>
  if (!d || d.error) return <div className="m-empty">{d?.error || 'Loading…'}</div>
  return (
    <div>
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div className="m-mini-stats">
          <div className="m-mini-stat"><span>Free transfers</span><strong>{d.free_transfers}</strong></div>
          <div className="m-mini-stat"><span>Best package</span><strong>{d.package_uplift >= 0 ? '+' : ''}{(d.package_uplift ?? 0).toFixed(1)} xP</strong></div>
        </div>
      </div>
      <div className="m-h2" style={{ marginTop: 4 }}>Single transfers</div>
      {(d.suggestions || []).map((s, i) => (
        <SuggCard key={i} outName={s.out_name} outTeam={s.out_team} inName={s.in_name} inTeam={s.in_team}
          uplift={s.net_uplift} hit={s.hit_cost} isFree={s.is_free} />
      ))}
      {(!d.suggestions || d.suggestions.length === 0) && <p className="m-note">No net-positive transfers this week — holding is best.</p>}
    </div>
  )
}

export function MPlanner({ app }) {
  const d = app.plannerData
  if (needLink(app)) return <div className="m-empty">Link your FPL team (tap the account icon) to plan transfers.</div>
  if (!d || d.error) return <div className="m-empty">{d?.error || 'Loading…'}</div>
  return (
    <div>
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div className="m-mini-stats">
          <div className="m-mini-stat"><span>Horizon</span><strong>{d.horizon} GWs</strong></div>
          <div className="m-mini-stat"><span>Free transfers</span><strong>{d.free_transfers}</strong></div>
          <div className="m-mini-stat"><span>Best package</span><strong>{d.package_uplift >= 0 ? '+' : ''}{(d.package_uplift ?? 0).toFixed(1)}</strong></div>
        </div>
      </div>
      <div className="m-h2" style={{ marginTop: 4 }}>Over {d.horizon} gameweeks</div>
      {(d.suggestions || []).map((s, i) => (
        <SuggCard key={i} outName={s.out_name} outTeam={s.out_team} inName={s.in_name} inTeam={s.in_team}
          uplift={s.net_uplift} hit={s.hit_cost} isFree={s.is_free} />
      ))}
      {(!d.suggestions || d.suggestions.length === 0) && <p className="m-note">No net-positive moves over this horizon.</p>}
    </div>
  )
}

export function MChips({ app }) {
  const d = app.chipData
  if (needLink(app)) return <div className="m-empty">Link your FPL team (tap the account icon) for chip strategy.</div>
  if (!d || d.error) return <div className="m-empty">{d?.error || 'Loading…'}</div>
  return (
    <div>
      {d.this_week && (
        <div className="m-card" style={{ marginBottom: 12 }}>
          <div className="m-h2" style={{ marginTop: 0 }}>This week</div>
          <div style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-h)', textTransform: 'capitalize' }}>{d.this_week.action}</div>
          {d.this_week.reason && <p className="m-note" style={{ marginBottom: 0 }}>{d.this_week.reason}</p>}
        </div>
      )}
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div className="m-h2" style={{ marginTop: 0 }}>Strategy</div>
        <p className="m-note" style={{ marginBottom: 0 }}>{d.strategy || '—'}</p>
      </div>
      {d.chips_used?.length > 0 && (
        <div className="m-card">
          <div className="m-h2" style={{ marginTop: 0 }}>Chips used</div>
          {d.chips_used.map((c, i) => (
            <div className="m-kv" key={i}><span className="m-kv-k" style={{ textTransform: 'capitalize' }}>{c.name.replace(/_/g, ' ')}</span><span className="m-kv-v">GW{c.event}</span></div>
          ))}
        </div>
      )}
    </div>
  )
}

export function MRankMover({ app }) {
  const d = app.rankMoverData
  if (needLink(app)) return <div className="m-empty">Link your FPL team (tap the account icon) for rank-mover analysis.</div>
  if (!d || d.error) return <div className="m-empty">{d?.error || 'Loading…'}</div>
  const squad = [...(d.squad || [])].sort((a, b) => Math.abs(b.swing) - Math.abs(a.swing))
  const chase = d.chase_targets || []
  const protect = d.protect_gaps || []
  return (
    <div>
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div className="m-h2" style={{ marginTop: 0 }}>Captain by goal</div>
        <div className="m-kv"><span className="m-kv-k">Expected value</span><span className="m-kv-v">{d.ev_captain}</span></div>
        <div className="m-kv"><span className="m-kv-k">Chase (climb rank)</span><span className="m-kv-v">{d.chase_captain}</span></div>
        <div className="m-kv"><span className="m-kv-k">Protect (defend rank)</span><span className="m-kv-v">{d.protect_captain}</span></div>
      </div>

      {chase.length > 0 && (
        <>
          <div className="m-h2" style={{ marginTop: 4 }}>Chase targets</div>
          <p className="m-note">Differentials to climb with — low rival ownership, high upside.</p>
          <div className="m-list">
            {chase.map(p => (
              <div key={p.player_id} className="m-row" style={{ cursor: 'default' }}>
                <span className="m-row-main">
                  <span className="m-row-name"><PosBadge pos={p.pos} /> &nbsp;{p.web_name}</span>
                  <span className="m-row-meta">{p.team} · xP {(p.xp ?? 0).toFixed(1)} · EO rivals {Math.round(p.eo_mine ?? 0)}%</span>
                </span>
                <span className="m-row-trail">
                  <span className="m-row-xp" style={{ color: 'var(--accent)' }}>+{(p.chase_gain ?? 0).toFixed(2)}</span>
                  <span className="m-row-xp-label">chase gain</span>
                </span>
              </div>
            ))}
          </div>
        </>
      )}

      {protect.length > 0 && (
        <>
          <div className="m-h2" style={{ marginTop: 4 }}>Protect gaps</div>
          <p className="m-note">Template you don&apos;t own — rivals have these, so missing them bleeds rank.</p>
          <div className="m-list">
            {protect.map(p => (
              <div key={p.player_id} className="m-row" style={{ cursor: 'default' }}>
                <span className="m-row-main">
                  <span className="m-row-name"><PosBadge pos={p.pos} /> &nbsp;{p.web_name}</span>
                  <span className="m-row-meta">{p.team} · xP {(p.xp ?? 0).toFixed(1)} · EO rivals {Math.round(p.eo_mine ?? 0)}%</span>
                </span>
                <span className="m-row-trail">
                  <span className="m-row-xp" style={{ color: 'var(--red)' }}>{(p.bleed ?? 0).toFixed(2)}</span>
                  <span className="m-row-xp-label">rank bleed</span>
                </span>
              </div>
            ))}
          </div>
        </>
      )}

      <div className="m-h2" style={{ marginTop: 4 }}>Your squad — rank swing</div>
      <p className="m-note">Swing = how much owning each player moves your expected score vs managers near your rank. EO = how owned they are by those rivals vs the elite bracket.</p>
      <div className="m-list">
        {squad.map(p => (
          <div key={p.player_id} className="m-row" style={{ cursor: 'default' }}>
            <span className="m-row-main">
              <span className="m-row-name"><PosBadge pos={p.pos} /> &nbsp;{p.web_name}</span>
              <span className="m-row-meta">EO rivals {Math.round(p.eo_mine ?? 0)}% · elite {Math.round(p.eo_elite ?? 0)}%</span>
            </span>
            <span className="m-row-trail">
              <span className="m-row-xp" style={{ color: p.swing >= 0 ? 'var(--accent)' : 'var(--red)' }}>{p.swing >= 0 ? '+' : ''}{(p.swing ?? 0).toFixed(2)}</span>
              <span className="m-row-xp-label">swing</span>
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}
