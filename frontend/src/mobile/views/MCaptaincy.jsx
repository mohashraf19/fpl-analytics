import { useState } from 'react'
import { PosBadge, UpsideBar, MSheet, oppLabel } from '../primitives'

export default function MCaptaincy({ app }) {
  const { captaincyData } = app
  const [sel, setSel] = useState(null)

  return (
    <div>
      <p className="m-stat-sub" style={{ margin: '2px 2px 12px', lineHeight: 1.5 }}>
        Ranked by Captain Value = 2×xP + 3×upside + 1.5×(1−own%). Upside is a 0–1 ranking
        score, not a probability.
      </p>
      <div className="m-list">
        {captaincyData.map((p, i) => (
          <button key={p.player_id} className="m-row" onClick={() => setSel(p)}>
            <span className="m-row-rank">{i + 1}</span>
            <span className="m-row-main">
              <span className="m-row-name">{p.web_name}</span>
              <span className="m-row-meta"><PosBadge pos={p.position} /> {p.team} · {oppLabel(p)}</span>
            </span>
            <span className="m-row-trail">
              <span className="m-row-xp">{(p.captain_value ?? 0).toFixed(1)}</span>
              <span className="m-row-xp-label">CV</span>
              <UpsideBar value={p.p_haul} />
            </span>
          </button>
        ))}
      </div>

      {sel && (
        <MSheet onClose={() => setSel(null)}>
          <div className="m-sheet-title">{sel.web_name}</div>
          <div className="m-sheet-sub"><PosBadge pos={sel.position} /> &nbsp;{sel.team} · {oppLabel(sel)}</div>
          <div className="m-kv" style={{ borderTop: 'none' }}><span className="m-kv-k">Captain Value</span>
            <span className="m-kv-v" style={{ fontSize: 20 }}>{(sel.captain_value ?? 0).toFixed(2)}</span></div>
          <div className="m-kv"><span className="m-kv-k">Expected points (xP)</span><span className="m-kv-v">{(sel.xp ?? 0).toFixed(2)}</span></div>
          <div className="m-kv"><span className="m-kv-k">2×xP</span><span className="m-kv-v">{(sel.captain_xp ?? 0).toFixed(2)}</span></div>
          <div className="m-kv"><span className="m-kv-k">Captain differential</span><span className="m-kv-v">{(sel.captain_diff ?? 0).toFixed(2)}</span></div>
          <div className="m-kv"><span className="m-kv-k">Differential value</span><span className="m-kv-v">{(sel.differential_value ?? 0).toFixed(2)}</span></div>
          <div className="m-kv"><span className="m-kv-k">Haul upside (0–1)</span><span className="m-kv-v">{(sel.p_haul ?? 0).toFixed(2)}</span></div>
          <div className="m-kv"><span className="m-kv-k">Ownership</span><span className="m-kv-v">{(sel.ownership ?? 0).toFixed(1)}%</span></div>
        </MSheet>
      )}
    </div>
  )
}
