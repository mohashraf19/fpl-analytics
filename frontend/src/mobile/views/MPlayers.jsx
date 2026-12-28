import { useState } from 'react'
import { PosBadge, MSheet } from '../primitives'
import { POS_MAP, POSITIONS } from '../../constants'

const posOf = (p) => p.pos || POS_MAP[p.element_type]

function PosChips({ app }) {
  return (
    <div className="m-chips">
      {POSITIONS.map(p => (
        <button key={p} className={`m-chip ${app.posFilter === p ? 'active' : ''}`} onClick={() => app.setPosFilter(p)}>{p}</button>
      ))}
    </div>
  )
}
const signed = (n, d = 2) => `${n >= 0 ? '+' : ''}${(n ?? 0).toFixed(d)}`
const signColor = (n) => (n > 0 ? 'var(--accent)' : n < 0 ? 'var(--red)' : 'var(--text-muted)')

function Row({ rank, name, meta, value, label, valueColor }) {
  return (
    <div className="m-row" style={{ cursor: 'default' }}>
      {rank != null && <span className="m-row-rank">{rank}</span>}
      <span className="m-row-main">
        <span className="m-row-name">{name}</span>
        <span className="m-row-meta">{meta}</span>
      </span>
      <span className="m-row-trail">
        <span className="m-row-xp" style={valueColor ? { color: valueColor } : undefined}>{value}</span>
        <span className="m-row-xp-label">{label}</span>
      </span>
    </div>
  )
}

export function MForm({ app }) {
  const rows = [...app.filterByPos(app.formData)].sort((a, b) => (b.overperformance_p90 ?? 0) - (a.overperformance_p90 ?? 0))
  return (
    <div>
      <PosChips app={app} />
      <p className="m-note">Goals + assists above/below expected per 90. Green = overperforming (may regress), red = unlucky (may be due).</p>
      <div className="m-list">
        {rows.map(p => (
          <Row key={p.player_id} name={p.web_name}
            meta={<><PosBadge pos={posOf(p)} /> {p.signal}</>}
            value={signed(p.overperformance_p90)} label="o/p 90" valueColor={signColor(p.overperformance_p90)} />
        ))}
      </div>
    </div>
  )
}

export function MRisers({ app }) {
  const rows = [...app.filterByPos(app.risersData)].sort((a, b) => (b.adjusted_score ?? 0) - (a.adjusted_score ?? 0))
  return (
    <div>
      <PosChips app={app} />
      <p className="m-note">Players whose minutes and shot share are rising vs their season baseline.</p>
      <div className="m-list">
        {rows.map((p, i) => (
          <Row key={p.player_id} rank={i + 1} name={p.web_name}
            meta={<><PosBadge pos={posOf(p)} /> mins {signed(p.minutes_delta, 0)} · {p.signal}</>}
            value={(p.adjusted_score ?? 0).toFixed(3)} label="adj" />
        ))}
      </div>
    </div>
  )
}

export function MMomentum({ app }) {
  const rows = [...app.momentumData].sort((a, b) => (b.overall_momentum ?? 0) - (a.overall_momentum ?? 0))
  return (
    <div>
      <p className="m-note">Recent attack/defence xG vs season baseline. Positive = improving form.</p>
      <div className="m-list">
        {rows.map((t, i) => (
          <Row key={t.team_id} rank={i + 1} name={t.team_name}
            meta={<>Atk {signed(t.attack_momentum)} · Def {signed(t.defence_momentum)}</>}
            value={signed(t.overall_momentum)} label="momentum" valueColor={signColor(t.overall_momentum)} />
        ))}
      </div>
    </div>
  )
}

function PriceSection({ title, items, rise }) {
  return (
    <>
      <div className="m-h2">{title}</div>
      <div className="m-list">
        {items.map(p => (
          <Row key={p.player_id} name={p.web_name}
            meta={<><PosBadge pos={p.pos} /> {p.team} · {p.price_display}</>}
            value={`${rise ? '▲' : '▼'} ${Math.abs(p.net_transfers).toLocaleString()}`}
            label="net transfers" valueColor={rise ? 'var(--accent)' : 'var(--red)'} />
        ))}
      </div>
    </>
  )
}

export function MPriceWatch({ app }) {
  const d = app.priceWatchData
  if (!d) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <PriceSection title="Rising" items={d.risers} rise />
      <PriceSection title="Falling" items={d.fallers} />
    </div>
  )
}

export function MSetPieces({ app }) {
  const tag = (on, letter, order) => on ? <span className="m-sp" title={order ? `Order ${order}` : ''}>{letter}{order ? order : ''}</span> : null
  if (!app.setPieceData) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <p className="m-note">Set-piece and penalty takers (P = penalties, C = corners, F = free kicks).</p>
      <div className="m-list">
        {app.setPieceData.map(p => (
          <div key={p.player_id} className="m-row" style={{ cursor: 'default' }}>
            <span className="m-row-main">
              <span className="m-row-name">{p.web_name}</span>
              <span className="m-row-meta"><PosBadge pos={p.pos} /> {p.team}</span>
            </span>
            <span style={{ display: 'flex', gap: 5, alignItems: 'center' }}>
              {tag(p.penalties, 'P', p.penalties_order)}
              {tag(p.corners, 'C', p.corners_order)}
              {tag(p.free_kicks, 'F', p.free_kicks_order)}
            </span>
          </div>
        ))}
      </div>
    </div>
  )
}

const SEV_COLOR = { high: 'var(--red)', medium: '#d4a017', low: 'var(--text-muted)' }

export function MRisk({ app }) {
  const [sel, setSel] = useState(null)
  const data = app.playerRiskData
  if (!app.managerId) return <div className="m-empty">Link your FPL team (tap the account icon) to see squad risk.</div>
  if (!data) return <div className="m-empty">Loading…</div>
  return (
    <div>
      <p className="m-note">Injury, rotation and price risks in your squad. Tap for detail.</p>
      <div className="m-list">
        {data.map(p => (
          <button key={p.player_id} className="m-row" onClick={() => setSel(p)}>
            <span className="m-row-main">
              <span className="m-row-name">{p.web_name}</span>
              <span className="m-row-meta"><PosBadge pos={p.pos} /> {p.team} · {p.risks.length} {p.risks.length === 1 ? 'flag' : 'flags'}</span>
            </span>
            <span className="m-row-trail">
              <span className="m-row-xp" style={{ color: p.risk_score >= 50 ? 'var(--red)' : p.risk_score >= 25 ? '#d4a017' : 'var(--accent)' }}>{p.risk_score}</span>
              <span className="m-row-xp-label">risk</span>
            </span>
          </button>
        ))}
      </div>
      {sel && (
        <MSheet onClose={() => setSel(null)}>
          <div className="m-sheet-title">{sel.web_name}</div>
          <div className="m-sheet-sub"><PosBadge pos={sel.pos} /> &nbsp;{sel.team} · risk score {sel.risk_score}</div>
          {sel.risks.length === 0 && <p className="m-note">No flags — looks clean.</p>}
          {sel.risks.map((r, i) => (
            <div className="m-kv" key={i}>
              <span className="m-kv-k">{r.type}</span>
              <span className="m-kv-v" style={{ color: SEV_COLOR[r.severity] || 'var(--text-h)', fontWeight: 500, textAlign: 'right', maxWidth: '62%' }}>{r.detail}</span>
            </div>
          ))}
        </MSheet>
      )}
    </div>
  )
}
