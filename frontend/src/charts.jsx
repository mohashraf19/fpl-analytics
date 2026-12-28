// All Recharts-based charts live here, in a single module that is lazy-loaded from
// App.jsx. Recharts (+ its d3 dependencies) is the heaviest part of the bundle, so
// keeping every chart in one dynamically-imported chunk keeps Recharts out of the
// initial page load — it only downloads when a chart is actually shown.
import {
  ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip,
  ResponsiveContainer, BarChart, Bar, Cell,
} from 'recharts'
import { POS_COLORS } from './constants'

const TOOLTIP_STYLE = {
  background: 'var(--bg-card)', border: '1px solid var(--border)',
  borderRadius: 8, color: 'var(--text-h)', fontSize: 12,
}

// xP-component breakdown, shown in the player detail modal. `components` is
// [{ label, value }]; `barColors` is a palette indexed per bar.
export function BreakdownBarChart({ components, barColors }) {
  return (
    <ResponsiveContainer width="100%" height={180}>
      <BarChart data={components} layout="vertical" margin={{ left: 50, right: 20, top: 5, bottom: 5 }}>
        <XAxis type="number" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
        <YAxis type="category" dataKey="label" tick={{ fill: 'var(--text)', fontSize: 12 }} axisLine={false} tickLine={false} width={50} />
        <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={20}>
          {components.map((_, i) => (
            <Cell key={i} fill={barColors[i % barColors.length]} />
          ))}
        </Bar>
        <RTooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [v.toFixed(2), 'Points']} />
      </BarChart>
    </ResponsiveContainer>
  )
}

// xP vs ownership differential quadrant (xP table). Takes the raw player rows and
// derives its own point data.
export function DifferentialScatter({ data }) {
  const chartData = data.slice(0, 80).map(p => ({
    name: p.web_name,
    xp: p.xp,
    ownership: p.ownership,
    diff: p.differential_value,
    pos: p.position,
  }))

  return (
    <div className="chart-container">
      <h4 className="chart-title">xP vs Ownership — Differential Quadrant</h4>
      <ResponsiveContainer width="100%" height={300}>
        <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="ownership" name="Ownership" unit="%" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={{ stroke: 'var(--border)' }} />
          <YAxis dataKey="xp" name="xP" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={{ stroke: 'var(--border)' }} />
          <RTooltip
            contentStyle={TOOLTIP_STYLE}
            formatter={(v, name) => [typeof v === 'number' ? v.toFixed(2) : v, name]}
            labelFormatter={() => ''}
            content={({ payload }) => {
              if (!payload?.length) return null
              const d = payload[0]?.payload
              if (!d) return null
              return (
                <div style={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, padding: '8px 12px', color: 'var(--text-h)', fontSize: 12 }}>
                  <div style={{ fontWeight: 500, marginBottom: 4 }}>{d.name}</div>
                  <div>xP: {d.xp.toFixed(2)} · Own: {d.ownership.toFixed(1)}%</div>
                  <div style={{ color: 'var(--green)' }}>Diff: {d.diff.toFixed(2)}</div>
                </div>
              )
            }}
          />
          <Scatter data={chartData.filter(d => d.pos === 'GK')} fill={POS_COLORS.GK} name="GK" opacity={0.8} />
          <Scatter data={chartData.filter(d => d.pos === 'DEF')} fill={POS_COLORS.DEF} name="DEF" opacity={0.8} />
          <Scatter data={chartData.filter(d => d.pos === 'MID')} fill={POS_COLORS.MID} name="MID" opacity={0.8} />
          <Scatter data={chartData.filter(d => d.pos === 'FWD')} fill={POS_COLORS.FWD} name="FWD" opacity={0.8} />
        </ScatterChart>
      </ResponsiveContainer>
      <div className="chart-legend">
        {Object.entries(POS_COLORS).map(([pos, color]) => (
          <span key={pos} className="legend-item"><span className="legend-dot" style={{ background: color }} />{pos}</span>
        ))}
        <span className="legend-hint">Top-left = high xP, low ownership = best differentials</span>
      </div>
    </div>
  )
}

// Form vs luck scatter (form-vs-luck view). `data` is [{ name, pos, overperformance, xp }].
export function FormChart({ data }) {
  return (
    <div className="chart-container">
      <h4 className="chart-title">Form vs Luck — Overperformance per 90 vs xP</h4>
      <ResponsiveContainer width="100%" height={300}>
        <ScatterChart margin={{ top: 10, right: 20, bottom: 10, left: 10 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis dataKey="overperformance" name="Over/90" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={{ stroke: 'var(--border)' }} />
          <YAxis dataKey="xp" name="xP" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={{ stroke: 'var(--border)' }} />
          <RTooltip content={({ payload }) => {
            if (!payload?.length) return null
            const d = payload[0]?.payload
            if (!d) return null
            return (
              <div style={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, padding: '8px 12px', color: 'var(--text-h)', fontSize: 12 }}>
                <div style={{ fontWeight: 600 }}>{d.name} ({d.pos})</div>
                <div>Over/90: {d.overperformance > 0 ? '+' : ''}{d.overperformance.toFixed(3)}</div>
                <div>xP: {d.xp.toFixed(2)}</div>
              </div>
            )
          }} />
          <Scatter data={data.filter(d => d.pos === 'DEF')} fill={POS_COLORS.DEF} name="DEF" opacity={0.8} />
          <Scatter data={data.filter(d => d.pos === 'MID')} fill={POS_COLORS.MID} name="MID" opacity={0.8} />
          <Scatter data={data.filter(d => d.pos === 'FWD')} fill={POS_COLORS.FWD} name="FWD" opacity={0.8} />
        </ScatterChart>
      </ResponsiveContainer>
      <div className="chart-legend">
        {['DEF', 'MID', 'FWD'].map(pos => (
          <span key={pos} className="legend-item"><span className="legend-dot" style={{ background: POS_COLORS[pos] }} />{pos}</span>
        ))}
        <span className="legend-hint">Right = overperforming (regression risk), Left = underperforming (upside)</span>
      </div>
    </div>
  )
}

// Top risers bar chart (risers view). `data` is [{ name, score, signal }].
export function RisersChart({ data }) {
  return (
    <div className="chart-container">
      <h4 className="chart-title">Top 15 Risers — Adjusted Score</h4>
      <ResponsiveContainer width="100%" height={320}>
        <BarChart data={data} layout="vertical" margin={{ left: 80, right: 20, top: 5, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis type="number" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
          <YAxis type="category" dataKey="name" tick={{ fill: 'var(--text)', fontSize: 11 }} axisLine={false} tickLine={false} width={80} />
          <Bar dataKey="score" radius={[0, 4, 4, 0]} barSize={16}>
            {data.map((d, i) => (
              <Cell key={i} fill={d.signal === 'rising' ? '#00d68f' : d.signal === 'falling' ? '#ff6b6b' : '#5c6478'} />
            ))}
          </Bar>
          <RTooltip contentStyle={TOOLTIP_STYLE} formatter={(v) => [v.toFixed(4), 'Adj Score']} />
        </BarChart>
      </ResponsiveContainer>
    </div>
  )
}

// Team momentum attack-vs-defence bars (momentum view). `data` is [{ name, attack, defence, signal }].
export function MomentumChart({ data }) {
  return (
    <div className="chart-container">
      <h4 className="chart-title">Team Momentum — Attack vs Defence</h4>
      <ResponsiveContainer width="100%" height={Math.max(400, data.length * 28)}>
        <BarChart data={data} layout="vertical" margin={{ left: 50, right: 20, top: 5, bottom: 5 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis type="number" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
          <YAxis type="category" dataKey="name" tick={{ fill: 'var(--text)', fontSize: 11 }} axisLine={false} tickLine={false} width={50} />
          <Bar dataKey="attack" fill="#ff6b6b" name="Attack" barSize={10} radius={[0, 4, 4, 0]} />
          <Bar dataKey="defence" fill="#4dabf7" name="Defence" barSize={10} radius={[0, 4, 4, 0]} />
          <RTooltip contentStyle={TOOLTIP_STYLE} formatter={(v, name) => [(v > 0 ? '+' : '') + v.toFixed(3), name]} />
        </BarChart>
      </ResponsiveContainer>
      <div className="chart-legend">
        <span className="legend-item"><span className="legend-dot" style={{ background: '#ff6b6b' }} />Attack</span>
        <span className="legend-item"><span className="legend-dot" style={{ background: '#4dabf7' }} />Defence</span>
        <span className="legend-hint">Positive = improving vs season average</span>
      </div>
    </div>
  )
}
