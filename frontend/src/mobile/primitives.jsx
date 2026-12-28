// Small presentational building blocks for the mobile layer. These are phone-specific
// (card/sheet context), distinct from the desktop table cells in App.jsx.
import { useEffect } from 'react'
import { POS_COLORS } from '../constants'

export function PosBadge({ pos }) {
  return <span className="m-pos" style={{ background: POS_COLORS[pos] || '#64748b' }}>{pos}</span>
}

export function oppLabel(p) {
  if (!p.opponent) return ''
  return `${p.opponent} (${p.is_home ? 'H' : 'A'})`
}

// Haul upside: a 0–1 ranking score, NOT a calibrated probability. Rendered as a bar +
// 2-dp number, never a percentage (see CLAUDE.md / the desktop treatment).
export function UpsideBar({ value }) {
  const v = Math.max(0, Math.min(1, value || 0))
  const color = v >= 0.25 ? 'var(--accent)' : v >= 0.15 ? '#d4a017' : 'var(--text-muted)'
  return (
    <div className="m-upside" aria-label={`Haul upside ${v.toFixed(2)} of 1`}>
      <div className="m-upside-fill" style={{ width: `${v * 100}%`, background: color }} />
    </div>
  )
}

// floor · mean · ceiling from the points distribution; marker is the distribution mean.
export function RangeBar({ floor, mean, ceiling, scaleMax }) {
  if (floor == null || ceiling == null) return null
  const max = scaleMax || Math.max(ceiling, mean || 0, 1)
  const pct = (x) => `${Math.max(0, Math.min(100, (x / max) * 100))}%`
  return (
    <div className="m-range" aria-label={`floor ${floor?.toFixed(1)}, mean ${mean?.toFixed(1)}, ceiling ${ceiling?.toFixed(1)}`}>
      <div className="m-range-fill" style={{ left: pct(floor), width: `calc(${pct(ceiling)} - ${pct(floor)})` }} />
      {mean != null && <div className="m-range-marker" style={{ left: pct(mean) }} />}
    </div>
  )
}

// Bottom sheet. Locks body scroll, closes on backdrop tap / Escape.
export function MSheet({ onClose, children }) {
  useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', onKey)
    const prev = document.body.style.overflow
    document.body.style.overflow = 'hidden'
    return () => { document.removeEventListener('keydown', onKey); document.body.style.overflow = prev }
  }, [onClose])
  return (
    <>
      <div className="m-sheet-backdrop" onClick={onClose} />
      <div className="m-sheet" role="dialog" aria-modal="true">
        <div className="m-sheet-grip" />
        {children}
      </div>
    </>
  )
}
