import { useState, useMemo } from 'react'
import { PosBadge, UpsideBar, RangeBar, MSheet, oppLabel } from '../primitives'
import { formatCost } from '../../lib'

const POSITIONS = ['ALL', 'GK', 'DEF', 'MID', 'FWD']

// Component rows to show in the detail sheet, if present on the breakdown.
const COMPONENTS = [
  ['minutes', 'Minutes'],
  ['goals', 'Goals'],
  ['assists', 'Assists'],
  ['clean_sheet', 'Clean sheet'],
  ['defensive_contribution', 'Defensive'],
  ['bonus', 'Bonus'],
]

export default function MXP({ app }) {
  const { xpData, posFilter, setPosFilter, filterByPos } = app
  const [sel, setSel] = useState(null)

  const rows = filterByPos(xpData)
  const scaleMax = useMemo(() => {
    let m = 1
    for (const p of xpData) { const c = p.breakdown?.ceiling; if (c && c > m) m = c }
    return m
  }, [xpData])

  return (
    <div>
      <div className="m-chips">
        {POSITIONS.map(p => (
          <button key={p} className={`m-chip ${posFilter === p ? 'active' : ''}`} onClick={() => setPosFilter(p)}>{p}</button>
        ))}
      </div>

      <div className="m-list">
        {rows.map((p, i) => {
          const b = p.breakdown || {}
          return (
            <button key={p.player_id} className="m-row" onClick={() => setSel(p)}>
              <span className="m-row-rank">{i + 1}</span>
              <span className="m-row-main">
                <span className="m-row-name">{p.web_name}</span>
                <span className="m-row-meta"><PosBadge pos={p.position} /> {p.team} · {oppLabel(p)}</span>
                <RangeBar floor={b.floor} mean={b.dist_mean} ceiling={b.ceiling} scaleMax={scaleMax} />
              </span>
              <span className="m-row-trail">
                <span className="m-row-xp">{(p.xp ?? 0).toFixed(1)}</span>
                <span className="m-row-xp-label">xP</span>
                <UpsideBar value={b.p_haul} />
              </span>
            </button>
          )
        })}
      </div>

      {sel && <XPSheet p={sel} onClose={() => setSel(null)} />}
    </div>
  )
}

function XPSheet({ p, onClose }) {
  const b = p.breakdown || {}
  return (
    <MSheet onClose={onClose}>
      <div className="m-sheet-title">{p.web_name}</div>
      <div className="m-sheet-sub">
        <PosBadge pos={p.position} /> &nbsp;{p.team} · {oppLabel(p)} · {formatCost(p.now_cost)}
      </div>

      <div className="m-kv" style={{ borderTop: 'none' }}>
        <span className="m-kv-k">Expected points (xP)</span>
        <span className="m-kv-v" style={{ fontSize: 20 }}>{(p.xp ?? 0).toFixed(2)}</span>
      </div>

      <RangeBar floor={b.floor} mean={b.dist_mean} ceiling={b.ceiling} scaleMax={Math.max(b.ceiling || 1, 1)} />
      <div className="m-kv"><span className="m-kv-k">Floor · Mean · Ceiling</span>
        <span className="m-kv-v">{(b.floor ?? 0).toFixed(1)} · {(b.dist_mean ?? 0).toFixed(1)} · {(b.ceiling ?? 0).toFixed(1)}</span></div>
      <div className="m-kv"><span className="m-kv-k">Haul upside (0–1, not a probability)</span>
        <span className="m-kv-v">{(b.p_haul ?? 0).toFixed(2)}</span></div>

      {COMPONENTS.filter(([k]) => typeof b[k] === 'number').map(([k, label]) => (
        <div className="m-kv" key={k}><span className="m-kv-k">{label}</span><span className="m-kv-v">{b[k].toFixed(2)}</span></div>
      ))}

      <div className="m-kv"><span className="m-kv-k">Ownership</span><span className="m-kv-v">{(p.ownership ?? 0).toFixed(1)}%</span></div>
    </MSheet>
  )
}
