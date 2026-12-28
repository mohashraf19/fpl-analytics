import { formatCost } from '../../lib'
import { POS_COLORS } from '../../constants'

const ROWS = ['GK', 'DEF', 'MID', 'FWD']

function PitchPlayer({ p, onBench }) {
  const opp = p.opponent ? `${p.opponent} (${p.is_home ? 'H' : 'A'})` : p.team
  return (
    <div className={`m-pp ${onBench ? 'm-pp-bench' : ''}`}>
      <span className="m-jersey" style={{ background: POS_COLORS[p.position] || '#64748b' }}>
        {p.is_captain && <span className="m-pp-badge">C</span>}
        {p.is_vice_captain && <span className="m-pp-badge m-pp-vc">V</span>}
      </span>
      <span className="m-pp-name">{p.web_name}</span>
      <span className="m-pp-xp">{(p.xp ?? 0).toFixed(1)}</span>
      {opp && <span className="m-pp-opp">{opp}</span>}
    </div>
  )
}

function Pitch({ squad, startingKey }) {
  const starters = squad.filter(p => p[startingKey])
  const bench = squad.filter(p => !p[startingKey])
  return (
    <div>
      <div className="m-pitch">
        {ROWS.map(pos => {
          const row = starters.filter(p => p.position === pos)
          if (!row.length) return null
          return (
            <div key={pos} className="m-pitch-row">
              {row.map(p => <PitchPlayer key={p.player_id} p={p} />)}
            </div>
          )
        })}
      </div>
      {bench.length > 0 && (
        <div className="m-bench">
          <div className="m-bench-label">Bench</div>
          <div className="m-bench-row">
            {bench.map(p => <PitchPlayer key={p.player_id} p={p} onBench />)}
          </div>
        </div>
      )}
    </div>
  )
}

function Stat({ label, value }) {
  return <div className="m-mini-stat"><span>{label}</span><strong>{value}</strong></div>
}

export function MMyTeam({ app }) {
  const d = app.myTeamData
  if (!app.managerId) return <div className="m-empty">Link your FPL team (tap the account icon) to see your squad.</div>
  if (!d || d.error) return <div className="m-empty">{d?.error || 'Loading…'}</div>
  return (
    <div>
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-h)' }}>{d.team_name}</div>
        <div className="m-mini-stats">
          <Stat label="GW xP" value={(d.starting_xp ?? 0).toFixed(1)} />
          <Stat label="Points" value={d.overall_points} />
          <Stat label="Bank" value={formatCost(d.bank)} />
          <Stat label="Value" value={formatCost(d.total_value)} />
        </div>
      </div>
      <Pitch squad={d.squad} startingKey="starting" />
    </div>
  )
}

export function MPickTeam({ app }) {
  const d = app.pickTeamData
  if (!app.managerId) return <div className="m-empty">Link your FPL team (tap the account icon) to pick your team.</div>
  if (!d || d.error) return <div className="m-empty">{d?.error || 'Loading…'}</div>
  return (
    <div>
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div className="m-mini-stats">
          <Stat label="GW xP" value={(d.starting_xp ?? 0).toFixed(1)} />
          <Stat label="Captain" value={d.captain} />
          <Stat label="Vice" value={d.vice_captain} />
        </div>
      </div>
      {d.changes?.length > 0 && (
        <div className="m-card" style={{ marginBottom: 12 }}>
          <div className="m-h2" style={{ marginTop: 0 }}>Suggested changes</div>
          {d.changes.map((c, i) => {
            const verb = c.type === 'captain' ? 'Captain' : c.type === 'start' ? 'Start' : 'Bench'
            const color = c.type === 'start' ? 'var(--accent)' : c.type === 'bench' ? 'var(--red)' : 'var(--text-h)'
            return (
              <div key={i} className="m-note" style={{ margin: '6px 0' }}>
                <span style={{ color, fontWeight: 600 }}>{verb} {c.player}</span>
                {c.reason ? ` — ${c.reason}` : ''}
              </div>
            )
          })}
        </div>
      )}
      <Pitch squad={d.squad} startingKey="recommended_starting" />
    </div>
  )
}

export function MOptimalSquad({ app }) {
  const d = app.squadData
  if (!d) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <div className="m-card" style={{ marginBottom: 12 }}>
        <div className="m-mini-stats">
          <Stat label="XI xP" value={(d.starting_xp ?? 0).toFixed(1)} />
          <Stat label="Bench xP" value={(d.bench_xp ?? 0).toFixed(1)} />
          <Stat label="Cost" value={formatCost(d.total_cost)} />
          <Stat label="Left" value={formatCost(d.budget_remaining)} />
        </div>
      </div>
      <Pitch squad={d.squad} startingKey="starting" />
    </div>
  )
}
