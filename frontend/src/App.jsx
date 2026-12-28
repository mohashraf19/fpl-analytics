import { useState, useEffect, useMemo, useRef, useCallback, useLayoutEffect } from 'react'
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip, ResponsiveContainer, BarChart, Bar, Cell, LineChart, Line } from 'recharts'
import { LayoutDashboard, Target, Crown, Users, Activity, TrendingUp, Zap, Radio, Grid3x3, User, ArrowLeftRight, Calendar, CalendarDays, BarChart3, ChevronLeft, ChevronRight, Menu, Sun, Moon, UserCircle, LogOut, Trophy, Gem, ClipboardList, Bolt, Shuffle, Link2, ChevronDown, ChevronUp, Crosshair, DollarSign, Shield, AlertTriangle, BarChart2, Percent, Search, X, Plus, Sparkles, Send } from 'lucide-react'
import './App.css'

const API = 'http://localhost:8081/api'
const POS_MAP = { 1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD' }
const POS_COLORS = { GK: '#d4a017', DEF: '#16a34a', MID: '#2563eb', FWD: '#dc2626' }
const SHIRT_COLORS = { GK: '#d4a017', DEF: '#16a34a', MID: '#2563eb', FWD: '#dc2626' }

const SIGNAL_LABELS = {
  injured: 'Injured', doubtful: 'Doubtful', suspended: 'Suspended',
  lucky_sell: 'Lucky', unlucky_buy: 'Unlucky', lucky: 'Lucky', unlucky: 'Unlucky',
  rising: 'Rising', falling: 'Falling', differential: 'Diff',
}

const NAV_ICONS = {
  dashboard: LayoutDashboard, xp: Target, captaincy: Crown, squad: Users, form: Activity, risers: TrendingUp,
  momentum: Zap, live: Radio, pickteam: Grid3x3, myteam: User, transfers: ArrowLeftRight,
  planner: Calendar, allfix: CalendarDays, fixtures: BarChart3,
  accuracy: BarChart2, probabilities: Percent, ticker: CalendarDays, pricewatch: DollarSign, setpieces: Crosshair, risk: AlertTriangle,
  rankmover: Trophy,
  advisor: Sparkles,
}

function formatCost(tenths) {
  return `£${(tenths / 10).toFixed(1)}m`
}

function formatRank(n) {
  if (n == null) return '-'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return n.toLocaleString()
}

const TIPS = {
  xp: 'Model-predicted expected points for next fixture',
  differential_value: 'xP × (1 − ownership%) — high = rank-moving potential',
  captain_diff: '2×xP × (1 − ownership%) — captain differential impact',
  captain_value: '2×xP + 3×P(haul) + 1.5×(1−own%) — composite captain score',
  p_haul: 'Probability of a 5+ point return (haul)',
  overperformance_p90: 'Goals + assists above expected per 90 minutes',
  value_signal: 'Whether player is overperforming or underperforming xG',
  adjusted_score: 'Riser score weighted by xP and minutes trend',
  overall_momentum: 'Attack momentum + defence momentum combined',
  attack_rating: 'Dixon-Coles estimated attack strength',
  defence_rating: 'Dixon-Coles estimated defence strength',
  strength_score: 'Combined attack + defence rating',
  form_score: 'Recent form vs season average',
  'breakdown.minutes': 'Expected minutes in next fixture',
  'breakdown.goals': 'Expected goals contribution to points',
  'breakdown.assists': 'Expected assists contribution to points',
  'breakdown.clean_sheet': 'Expected clean sheet points',
  'breakdown.defensive_contribution': 'Expected defensive bonus points',
  'breakdown.bonus': 'Expected bonus points',
  ownership: 'Percentage of FPL managers who own this player',
}

function useSort(defaultKey, defaultDir = 'desc') {
  const [sortKey, setSortKey] = useState(defaultKey)
  const [sortDir, setSortDir] = useState(defaultDir)

  const toggle = (key) => {
    if (sortKey === key) {
      setSortDir(d => d === 'desc' ? 'asc' : 'desc')
    } else {
      setSortKey(key)
      setSortDir('desc')
    }
  }

  const setSort = (key, dir = 'desc') => {
    setSortKey(key)
    setSortDir(dir)
  }

  const sorted = (data, accessor) => {
    const get = accessor || ((d, k) => {
      const parts = k.split('.')
      let v = d
      for (const p of parts) v = v?.[p]
      return v
    })
    return [...data].sort((a, b) => {
      let va = get(a, sortKey), vb = get(b, sortKey)
      if (typeof va === 'string') va = va.toLowerCase()
      if (typeof vb === 'string') vb = vb.toLowerCase()
      if (va == null) return 1
      if (vb == null) return -1
      if (va < vb) return sortDir === 'asc' ? -1 : 1
      if (va > vb) return sortDir === 'asc' ? 1 : -1
      return 0
    })
  }

  return { sortKey, sortDir, toggle, setSort, sorted }
}

function SortTh({ label, field, sortKey, sortDir, onSort }) {
  const active = sortKey === field
  const tip = TIPS[field]
  return (
    <th onClick={() => onSort(field)} style={{ cursor: 'pointer', userSelect: 'none' }} className="sortable-th">
      <span className="th-content">
        {label} {active ? (sortDir === 'desc' ? '▼' : '▲') : ''}
        {tip && <span className="th-tip" data-tip={tip}>?</span>}
      </span>
    </th>
  )
}

function SkeletonTable({ cols = 6, rows = 8 }) {
  return (
    <div className="skeleton-table">
      {Array.from({ length: rows }).map((_, i) => (
        <div key={i} className="skeleton-row" style={{ animationDelay: `${i * 60}ms` }}>
          {Array.from({ length: cols }).map((_, j) => (
            <div key={j} className="skeleton-cell" />
          ))}
        </div>
      ))}
    </div>
  )
}

function EmptyState({ icon = '—', title, message, action, onAction }) {
  return (
    <div className="empty-state">
      <div className="empty-icon">{icon}</div>
      <h3 className="empty-title">{title}</h3>
      <p className="empty-message">{message}</p>
      {action && <button className="empty-action" onClick={onAction}>{action}</button>}
    </div>
  )
}

function AnimatedNumber({ value, decimals = 1, prefix = '', suffix = '' }) {
  const [display, setDisplay] = useState(0)
  const prevRef = useRef(0)

  useEffect(() => {
    const from = prevRef.current
    const to = value
    if (from === to) return
    const duration = 600
    const start = performance.now()
    const step = (now) => {
      const t = Math.min((now - start) / duration, 1)
      const ease = 1 - Math.pow(1 - t, 3)
      setDisplay(from + (to - from) * ease)
      if (t < 1) requestAnimationFrame(step)
      else prevRef.current = to
    }
    requestAnimationFrame(step)
  }, [value])

  return <>{prefix}{display.toFixed(decimals)}{suffix}</>
}

function useToast() {
  const [toasts, setToasts] = useState([])
  const show = useCallback((message, type = 'info') => {
    const id = Date.now()
    setToasts(t => [...t, { id, message, type }])
    setTimeout(() => setToasts(t => t.filter(x => x.id !== id)), 3500)
  }, [])
  return { toasts, show }
}

function ToastContainer({ toasts }) {
  if (!toasts.length) return null
  return (
    <div className="toast-container">
      {toasts.map(t => (
        <div key={t.id} className={`toast toast-${t.type}`}>
          {t.type === 'success' && '✓ '}
          {t.type === 'info' && 'ℹ '}
          {t.message}
        </div>
      ))}
    </div>
  )
}

function SearchInput({ value, onChange, placeholder = 'Search players...' }) {
  return (
    <div className="search-input-wrap">
      <span className="search-icon">⌕</span>
      <input
        type="text"
        className="search-input"
        value={value}
        onChange={e => onChange(e.target.value)}
        placeholder={placeholder}
      />
      {value && <button className="search-clear" onClick={() => onChange('')}>×</button>}
    </div>
  )
}

function SignalSelect({ value, onChange }) {
  return (
    <div className="signal-select-wrap">
      <span>Signal:</span>
      <select value={value} onChange={e => onChange(e.target.value)}>
        <option value="auto">Auto (priority)</option>
        <option value="injured">Injured</option>
        <option value="doubtful">Doubtful</option>
        <option value="lucky_sell">Lucky (sell)</option>
        <option value="unlucky_buy">Unlucky (buy)</option>
        <option value="rising">Rising</option>
        <option value="falling">Falling</option>
        <option value="differential">Differential</option>
        <option value="none">None</option>
      </select>
    </div>
  )
}

function ShirtSVG({ color }) {
  return (
    <svg viewBox="0 0 48 44" fill="none" xmlns="http://www.w3.org/2000/svg">
      <path d="M16 0L11 3L3 8L0 17L9 20L12 13L12 44L36 44L36 13L39 20L48 17L45 8L37 3L32 0L28 5C26 7 22 7 20 5Z" fill={color}/>
      <path d="M20 5C22 7 26 7 28 5" stroke="rgba(0,0,0,0.15)" strokeWidth="1" fill="none"/>
      <path d="M12 13L9 20M36 13L39 20" stroke="rgba(0,0,0,0.1)" strokeWidth="0.5"/>
    </svg>
  )
}

function exportCSV(rows, columns, filename) {
  const header = columns.map(c => c.label).join(',')
  const body = rows.map(r =>
    columns.map(c => {
      const v = c.get(r)
      return typeof v === 'string' && v.includes(',') ? `"${v}"` : v
    }).join(',')
  ).join('\n')
  const blob = new Blob([header + '\n' + body], { type: 'text/csv' })
  const url = URL.createObjectURL(blob)
  const a = document.createElement('a')
  a.href = url
  a.download = filename
  a.click()
  URL.revokeObjectURL(url)
}

function CompareModal({ players, onClose }) {
  const ref = useRef()

  useEffect(() => {
    const handler = (e) => { if (ref.current && !ref.current.contains(e.target)) onClose() }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [onClose])

  useEffect(() => {
    const handler = (e) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', handler)
    return () => document.removeEventListener('keydown', handler)
  }, [onClose])

  if (!players.length) return null

  const stats = [
    { label: 'xP', get: p => (p.xp || 0).toFixed(2) },
    { label: 'Ownership', get: p => `${(p.ownership || 0).toFixed(1)}%` },
    { label: 'Diff Value', get: p => (p.differential_value || 0).toFixed(2) },
    { label: 'Cost', get: p => formatCost(p.now_cost || p.cost || 0) },
    { label: 'Minutes', get: p => (p.breakdown?.minutes || 0).toFixed(1) },
    { label: 'Goals', get: p => (p.breakdown?.goals || 0).toFixed(1) },
    { label: 'Assists', get: p => (p.breakdown?.assists || 0).toFixed(1) },
    { label: 'CS', get: p => (p.breakdown?.clean_sheet || 0).toFixed(1) },
    { label: 'Bonus', get: p => (p.breakdown?.bonus || 0).toFixed(1) },
  ]

  return (
    <div className="modal-backdrop">
      <div className="compare-modal" ref={ref}>
        <button className="modal-close" onClick={onClose}>×</button>
        <h3 className="compare-title">Player Comparison</h3>
        <table className="compare-table">
          <thead>
            <tr>
              <th></th>
              {players.map(p => (
                <th key={p.player_id}>
                  <span className={`pos pos-${p.position || POS_MAP[p.element_type]}`}>
                    {p.position || POS_MAP[p.element_type]}
                  </span>
                  <div className="compare-player-name">{p.web_name}</div>
                  <div className="compare-team">{p.team}</div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {stats.map(s => {
              const vals = players.map(p => parseFloat(s.get(p)) || 0)
              const best = Math.max(...vals)
              return (
                <tr key={s.label}>
                  <td className="compare-stat-label">{s.label}</td>
                  {players.map((p, i) => (
                    <td key={p.player_id} className={vals[i] === best && players.length > 1 ? 'compare-best' : ''}>
                      {s.get(p)}
                    </td>
                  ))}
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function PlayerDetailModal({ player, onClose, allPlayers = [] }) {
  const ref = useRef()

  useEffect(() => {
    const handler = (e) => {
      if (ref.current && !ref.current.contains(e.target)) onClose()
    }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [onClose])

  useEffect(() => {
    const handler = (e) => { if (e.key === 'Escape') onClose() }
    document.addEventListener('keydown', handler)
    return () => document.removeEventListener('keydown', handler)
  }, [onClose])

  if (!player) return null

  const bd = player.breakdown || {}
  const components = [
    { label: 'Minutes', value: bd.minutes || 0 },
    { label: 'Goals', value: bd.goals || 0 },
    { label: 'Assists', value: bd.assists || 0 },
    { label: 'CS', value: bd.clean_sheet || 0 },
    { label: 'DefCon', value: bd.defensive_contribution || 0 },
    { label: 'Bonus', value: bd.bonus || 0 },
  ].filter(c => c.value > 0)

  const barColors = ['#0d9488', '#3b82f6', '#16a34a', '#d97706', '#dc2626', '#f59e0b']

  const pos = player.position || POS_MAP[player.element_type]
  const samePos = allPlayers.filter(p => (p.position || POS_MAP[p.element_type]) === pos)
  const posRank = samePos.filter(p => (p.xp || 0) > (player.xp || 0)).length + 1
  const similar = samePos
    .filter(p => p.player_id !== player.player_id)
    .sort((a, b) => Math.abs((a.xp || 0) - (player.xp || 0)) - Math.abs((b.xp || 0) - (player.xp || 0)))
    .slice(0, 3)

  return (
    <div className="modal-backdrop">
      <div className="player-detail-modal" ref={ref}>
        <button className="modal-close" onClick={onClose}>×</button>

        <div className="pd-header">
          <div className="pd-name-row">
            <span className={`pos pos-${pos}`}>{pos}</span>
            <h2>{player.web_name}</h2>
            {samePos.length > 0 && <span className="pd-pos-rank">#{posRank} {pos}</span>}
          </div>
          <div className="pd-meta">
            <span>{player.team}</span>
            {player.opponent && <span>vs {player.opponent} {player.is_home ? '(H)' : '(A)'}</span>}
            {player.now_cost && <span>{formatCost(player.now_cost)}</span>}
          </div>
        </div>

        <div className="pd-stats-grid">
          <div className="pd-stat">
            <span className="pd-stat-label">xP</span>
            <span className="pd-stat-value accent">{(player.xp || 0).toFixed(2)}</span>
          </div>
          <div className="pd-stat">
            <span className="pd-stat-label">Ownership</span>
            <span className="pd-stat-value">{(player.ownership || 0).toFixed(1)}%</span>
          </div>
          <div className="pd-stat">
            <span className="pd-stat-label">Diff Value</span>
            <span className="pd-stat-value">{(player.differential_value || 0).toFixed(2)}</span>
          </div>
          {player.p_haul != null && (
            <div className="pd-stat">
              <span className="pd-stat-label">P(Haul)</span>
              <span className="pd-stat-value">{(player.p_haul * 100).toFixed(1)}%</span>
            </div>
          )}
        </div>

        {components.length > 0 && (
          <div className="pd-chart-section">
            <h4>xP Breakdown</h4>
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={components} layout="vertical" margin={{ left: 50, right: 20, top: 5, bottom: 5 }}>
                <XAxis type="number" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis type="category" dataKey="label" tick={{ fill: 'var(--text)', fontSize: 12 }} axisLine={false} tickLine={false} width={50} />
                <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={20}>
                  {components.map((_, i) => (
                    <Cell key={i} fill={barColors[i % barColors.length]} />
                  ))}
                </Bar>
                <RTooltip
                  contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-h)', fontSize: 12 }}
                  formatter={(v) => [v.toFixed(2), 'Points']}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}

        {similar.length > 0 && (
          <div className="pd-similar">
            <h4>Similar Players</h4>
            <div className="pd-similar-list">
              {similar.map(s => (
                <div key={s.player_id} className="pd-similar-item">
                  <span className="pd-similar-name">{s.web_name}</span>
                  <span className="pd-similar-team">{s.team}</span>
                  <span className="pd-similar-xp">{(s.xp || 0).toFixed(2)} xP</span>
                </div>
              ))}
            </div>
          </div>
        )}
      </div>
    </div>
  )
}

function DashboardView({ xpData, captaincyData, risersData, allFixtures, currentGw, onNavigate }) {
  const topXp = xpData.length ? [...xpData].sort((a, b) => b.xp - a.xp)[0] : null
  const topCaptain = captaincyData.length ? [...captaincyData].sort((a, b) => b.captain_value - a.captain_value)[0] : null
  const topDiff = xpData.length ? [...xpData].sort((a, b) => (b.differential_value || 0) - (a.differential_value || 0))[0] : null
  const topRiser = risersData.length ? [...risersData].sort((a, b) => (b.adjusted_score || 0) - (a.adjusted_score || 0))[0] : null
  const gwFixtures = currentGw ? allFixtures.filter(f => f.event === currentGw) : []

  return (
    <div className="dashboard-view">
      <div className="dashboard-cards">
        <div className="dash-card" onClick={() => onNavigate('xp')}>
          <span className="dash-card-label">Top xP</span>
          <span className="dash-card-value">{topXp ? topXp.web_name : '—'}</span>
          <span className="dash-card-sub">{topXp ? `${topXp.xp.toFixed(2)} xP · ${topXp.team}` : 'Loading...'}</span>
        </div>
        <div className="dash-card" onClick={() => onNavigate('captaincy')}>
          <span className="dash-card-label">Best Captain</span>
          <span className="dash-card-value">{topCaptain ? topCaptain.web_name : '—'}</span>
          <span className="dash-card-sub">{topCaptain ? `${topCaptain.captain_value.toFixed(2)} CV · P(haul) ${(topCaptain.p_haul * 100).toFixed(0)}%` : 'Loading...'}</span>
        </div>
        <div className="dash-card" onClick={() => onNavigate('xp')}>
          <span className="dash-card-label">Top Differential</span>
          <span className="dash-card-value">{topDiff ? topDiff.web_name : '—'}</span>
          <span className="dash-card-sub">{topDiff ? `${(topDiff.differential_value || 0).toFixed(2)} diff · ${(topDiff.ownership || 0).toFixed(0)}% owned` : 'Loading...'}</span>
        </div>
        <div className="dash-card" onClick={() => onNavigate('risers')}>
          <span className="dash-card-label">Top Riser</span>
          <span className="dash-card-value">{topRiser ? topRiser.web_name : '—'}</span>
          <span className="dash-card-sub">{topRiser ? `${(topRiser.adjusted_score || 0).toFixed(4)} adj · ${topRiser.signal}` : 'Loading...'}</span>
        </div>
      </div>

      {gwFixtures.length > 0 && (
        <div className="dashboard-fixtures">
          <h3>GW{currentGw} Fixtures</h3>
          <div className="dash-fixture-grid">
            {gwFixtures.map(f => (
              <div key={f.id} className="dash-fixture-chip">
                <span className={`dash-fix-side fdr-${f.fdr_home || 3}`}>{f.team_h}</span>
                <span className="dash-fix-vs">{f.finished ? `${f.team_h_score}-${f.team_a_score}` : 'vs'}</span>
                <span className={`dash-fix-side fdr-${f.fdr_away || 3}`}>{f.team_a}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      <div className="dashboard-links">
        <h3>Quick Links</h3>
        <div className="dash-link-grid">
          {[
            { id: 'xp', label: 'Expected Points', Icon: Target },
            { id: 'captaincy', label: 'Captain Picks', Icon: Crown },
            { id: 'form', label: 'Form vs Luck', Icon: Activity },
            { id: 'risers', label: 'Rising Players', Icon: TrendingUp },
            { id: 'momentum', label: 'Team Momentum', Icon: Zap },
            { id: 'fixtures', label: 'FDR Calendar', Icon: BarChart3 },
          ].map(link => (
            <button key={link.id} className="dash-link-btn" onClick={() => onNavigate(link.id)}>
              <link.Icon size={18} strokeWidth={1.5} className="dash-link-icon" />
              <span>{link.label}</span>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

function App() {
  const [tab, setTab] = useState('dashboard')
  const [xpData, setXpData] = useState([])
  const [formData, setFormData] = useState([])
  const [risersData, setRisersData] = useState([])
  const [momentumData, setMomentumData] = useState([])
  const [squadData, setSquadData] = useState(null)
  const [fdrData, setFdrData] = useState([])
  const [rankingsData, setRankingsData] = useState([])
  const [allFixtures, setAllFixtures] = useState([])
  const [myTeamData, setMyTeamData] = useState(null)
  const [transfersData, setTransfersData] = useState(null)
  const [plannerData, setPlannerData] = useState(null)
  const [chipData, setChipData] = useState(null)
  const [accuracyData, setAccuracyData] = useState(null)
  const [priceWatchData, setPriceWatchData] = useState(null)
  const [fixtureTickerData, setFixtureTickerData] = useState(null)
  const [setPieceData, setSetPieceData] = useState(null)
  const [playerRiskData, setPlayerRiskData] = useState(null)
  const [fixtureProbData, setFixtureProbData] = useState(null)
  const [rankMoverData, setRankMoverData] = useState(null)
  const [pickTeamData, setPickTeamData] = useState(null)
  const [captaincyData, setCaptaincyData] = useState([])
  const [liveData, setLiveData] = useState(null)
  const [livePolling, setLivePolling] = useState(false)
  const [freeTransfers, setFreeTransfers] = useState(1)
  const [plannerHorizon, setPlannerHorizon] = useState(5)
  const [managerId, setManagerId] = useState(localStorage.getItem('fpl_manager_id') || '')
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState(null)
  const [posFilter, setPosFilter] = useState('ALL')
  const [theme, setTheme] = useState(() => { try { return localStorage.getItem('fpl_theme') || 'dark' } catch { return 'dark' } })
  const [showTicker, setShowTicker] = useState(true)
  const [currentGw, setCurrentGw] = useState(null)
  const [managerProfile, setManagerProfile] = useState(null)
  const [showAccountMenu, setShowAccountMenu] = useState(false)
  const [accountIdInput, setAccountIdInput] = useState(() => localStorage.getItem('fpl_manager_id') || '')
  const accountRef = useRef(null)

  useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    try { localStorage.setItem('fpl_theme', theme) } catch {}
  }, [theme])

  useEffect(() => {
    fetch(`${API}/analytics/fixtures`).then(r => r.json()).then(data => {
      setAllFixtures(data)
      const upcoming = data.filter(f => !f.finished && f.event)
      if (upcoming.length) setCurrentGw(Math.min(...upcoming.map(f => f.event)))
    }).catch(() => {})
  }, [])

  useEffect(() => {
    if (managerId) {
      fetch(`${API}/analytics/manager-info/${managerId}`)
        .then(r => r.json())
        .then(data => { if (!data.error) setManagerProfile(data) })
        .catch(() => {})
    } else {
      setManagerProfile(null)
    }
    setMyTeamData(null)
    setTransfersData(null)
    setPickTeamData(null)
    setLiveData(null)
    setPlannerData(null)
    setChipData(null)
  }, [managerId])

  useEffect(() => {
    if (!showAccountMenu) return
    function handler(e) { if (accountRef.current && !accountRef.current.contains(e.target)) setShowAccountMenu(false) }
    document.addEventListener('mousedown', handler)
    return () => document.removeEventListener('mousedown', handler)
  }, [showAccountMenu])

  const linkAccount = () => {
    const id = accountIdInput.trim()
    if (!id) return
    setManagerId(id)
    try { localStorage.setItem('fpl_manager_id', id) } catch {}
    setAccountIdInput('')
    // persist to the advisor backend so the AI Advisor tab reasons about this team
    fetch(`${API}/advisor/manager-id`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ manager_id: Number(id) }),
    }).catch(() => {})
    fetch(`${API}/analytics/manager-info/${id}`)
      .then(r => r.json())
      .then(data => {
        if (!data.error) {
          setManagerProfile(data)
          showToast(`Linked to ${data.manager_name}`, 'success')
        } else {
          showToast('Manager not found', 'error')
        }
      })
      .catch(() => showToast('Failed to fetch manager info', 'error'))
    setShowAccountMenu(false)
  }

  const unlinkAccount = () => {
    setManagerId('')
    setManagerProfile(null)
    try { localStorage.removeItem('fpl_manager_id') } catch {}
    setShowAccountMenu(false)
  }

  const [minOwnership, setMinOwnership] = useState(1.0)
  const [minStartRate, setMinStartRate] = useState(0.3)
  const [minAppearances, setMinAppearances] = useState(3)
  const { toasts, show: showToast } = useToast()

  const fetchData = async (endpoint, setter) => {
    setLoading(true)
    setError(null)
    try {
      const r = await fetch(`${API}/analytics/${endpoint}`)
      if (!r.ok) throw new Error(`${endpoint}: ${r.status} ${r.statusText}`)
      const data = await r.json()
      setter(data)
      showToast(`${endpoint.replace(/-/g, ' ')} loaded`, 'success')
    } catch (e) {
      console.error(e)
      setError(`Failed to load ${endpoint.replace(/-/g, ' ')}`)
      showToast('Failed to load data', 'error')
    }
    setLoading(false)
  }

  const fetchFiltered = async (endpoint, setter) => {
    setLoading(true)
    setError(null)
    try {
      const params = new URLSearchParams({
        min_ownership: minOwnership,
        min_start_rate: minStartRate,
        min_appearances: minAppearances,
      })
      const r = await fetch(`${API}/analytics/${endpoint}?${params}`)
      if (!r.ok) throw new Error(`${endpoint}: ${r.status} ${r.statusText}`)
      const data = await r.json()
      setter(data)
    } catch (e) {
      console.error(e)
      setError(`Failed to load ${endpoint.replace(/-/g, ' ')}`)
      showToast('Failed to load data', 'error')
    }
    setLoading(false)
  }

  const fetchMyTeam = async () => {
    if (!managerId) return
    try { localStorage.setItem('fpl_manager_id', managerId) } catch {}
    setLoading(true)
    try {
      const r = await fetch(`${API}/analytics/my-team/${managerId}`)
      const data = await r.json()
      setMyTeamData(data)
    } catch (e) {
      console.error(e)
    }
    setLoading(false)
  }

  const fetchTransfers = async () => {
    if (!managerId) return
    try { localStorage.setItem('fpl_manager_id', managerId) } catch {}
    setLoading(true)
    try {
      const params = new URLSearchParams({ free_transfers: freeTransfers, top_n: 20 })
      const r = await fetch(`${API}/analytics/transfers/${managerId}?${params}`)
      const data = await r.json()
      setTransfersData(data)
    } catch (e) {
      console.error(e)
    }
    setLoading(false)
  }

  const fetchPickTeam = async () => {
    if (!managerId) return
    try { localStorage.setItem('fpl_manager_id', managerId) } catch {}
    setLoading(true)
    try {
      const params = new URLSearchParams({ free_transfers: freeTransfers })
      const r = await fetch(`${API}/analytics/pick-team/${managerId}?${params}`)
      const data = await r.json()
      setPickTeamData(data)
    } catch (e) {
      console.error(e)
    }
    setLoading(false)
  }

  const fetchLiveTeam = async (silent = false) => {
    if (!managerId) return
    try { localStorage.setItem('fpl_manager_id', managerId) } catch {}
    if (!silent) setLoading(true)
    try {
      const r = await fetch(`${API}/analytics/live-team/${managerId}`)
      const data = await r.json()
      setLiveData(data)
      if (data.all_finished) setLivePolling(false)
    } catch (e) {
      console.error(e)
    }
    if (!silent) setLoading(false)
  }

  const fetchChipStrategy = async () => {
    if (!managerId) return
    setLoading(true)
    try {
      const r = await fetch(`${API}/analytics/chip-strategy/${managerId}`)
      const data = await r.json()
      setChipData(data)
    } catch (e) {
      console.error(e)
    }
    setLoading(false)
  }

  const fetchRankMover = async () => {
    if (!managerId) return
    try { localStorage.setItem('fpl_manager_id', managerId) } catch {}
    setLoading(true)
    try {
      const r = await fetch(`${API}/analytics/rank-mover?manager_id=${managerId}`)
      const data = await r.json()
      setRankMoverData(data)
    } catch (e) {
      console.error(e)
    }
    setLoading(false)
  }

  useEffect(() => {
    if (!livePolling || tab !== 'live') return
    const id = setInterval(() => fetchLiveTeam(true), 60000)
    return () => clearInterval(id)
  }, [livePolling, tab, managerId])

  const fetchPlanner = async () => {
    if (!managerId) return
    try { localStorage.setItem('fpl_manager_id', managerId) } catch {}
    setLoading(true)
    try {
      const params = new URLSearchParams({ free_transfers: freeTransfers, horizon: plannerHorizon, top_n: 15 })
      const r = await fetch(`${API}/analytics/transfer-planner/${managerId}?${params}`)
      const data = await r.json()
      setPlannerData(data)
    } catch (e) {
      console.error(e)
    }
    setLoading(false)
  }

  useEffect(() => {
    if (tab === 'dashboard') {
      if (xpData.length === 0) fetchData('xp', setXpData)
      if (captaincyData.length === 0) fetchData('captaincy', setCaptaincyData)
      if (risersData.length === 0) fetchFiltered('risers', setRisersData)
    }
    if (tab === 'xp' && xpData.length === 0) fetchData('xp', setXpData)
    if (tab === 'form') fetchFiltered('form-vs-luck', setFormData)
    if (tab === 'risers') fetchFiltered('risers', setRisersData)
    if (tab === 'momentum' && momentumData.length === 0) fetchData('team-momentum', setMomentumData)
    if (tab === 'squad' && !squadData) fetchData('optimal-squad', setSquadData)
    if (tab === 'fixtures' && fdrData.length === 0) {
      fetchData('fixture-difficulty', setFdrData)
      fetchData('team-rankings', setRankingsData)
    }
    if (tab === 'allfix' && allFixtures.length === 0) fetchData('fixtures', setAllFixtures)
    if (tab === 'captaincy' && captaincyData.length === 0) fetchData('captaincy', setCaptaincyData)
    if (tab === 'myteam' && managerId) fetchMyTeam()
    if (tab === 'pickteam' && managerId) fetchPickTeam()
    if (tab === 'live' && managerId) fetchLiveTeam()
    if (tab === 'transfers' && managerId) fetchTransfers()
    if (tab === 'planner' && managerId) fetchPlanner()
    if (tab === 'chips' && !chipData && managerId) fetchChipStrategy()
    if (tab === 'rankmover' && !rankMoverData && managerId) fetchRankMover()
    if (tab === 'accuracy' && !accuracyData) fetchData('accuracy', setAccuracyData)
    if (tab === 'pricewatch' && !priceWatchData) fetchData('price-watch', setPriceWatchData)
    if (tab === 'ticker' && !fixtureTickerData) fetchData('fixture-ticker', setFixtureTickerData)
    if (tab === 'setpieces' && !setPieceData) fetchData('set-pieces', setSetPieceData)
    if (tab === 'probabilities' && !fixtureProbData) fetchData('fixture-probabilities?horizon=3', setFixtureProbData)
    if (tab === 'risk' && managerId && !playerRiskData) {
      setLoading(true)
      fetch(`${API}/analytics/player-risk/${managerId}`).then(r => r.json()).then(setPlayerRiskData).catch(console.error).finally(() => setLoading(false))
    }
  }, [tab, managerId, freeTransfers, plannerHorizon, minOwnership, minStartRate, minAppearances])

  const sections = [
    {
      title: 'Model',
      items: [
        { id: 'dashboard', label: 'Dashboard' },
        { id: 'xp', label: 'Expected Points' },
        { id: 'captaincy', label: 'Captaincy' },
        { id: 'squad', label: 'Optimal Squad' },
        { id: 'accuracy', label: 'Model Accuracy' },
        { id: 'probabilities', label: 'Probabilities' },
      ],
    },
    {
      title: 'Signals',
      items: [
        { id: 'form', label: 'Form vs Luck' },
        { id: 'risers', label: 'Risers' },
        { id: 'momentum', label: 'Team Momentum' },
        { id: 'ticker', label: 'Fixture Ticker' },
        { id: 'pricewatch', label: 'Price Watch' },
        { id: 'setpieces', label: 'Set Pieces' },
      ],
    },
    {
      title: 'My FPL',
      items: [
        { id: 'advisor', label: 'AI Advisor' },
        { id: 'live', label: 'Live GW' },
        { id: 'pickteam', label: 'Pick Team' },
        { id: 'myteam', label: 'My Team' },
        { id: 'transfers', label: 'Transfers' },
        { id: 'planner', label: 'Transfer Planner' },
        { id: 'chips', label: 'Chip Strategy' },
        { id: 'rankmover', label: 'Rank Mover' },
        { id: 'risk', label: 'Squad Risk' },
      ],
    },
    {
      title: 'Fixtures',
      items: [
        { id: 'allfix', label: 'All Fixtures' },
        { id: 'fixtures', label: 'FDR & Rankings' },
      ],
    },
  ]

  const [sidebarOpen, setSidebarOpen] = useState(true)

  const positions = ['ALL', 'GK', 'DEF', 'MID', 'FWD']

  const filterByPos = (data) => {
    if (posFilter === 'ALL') return data
    return data.filter(d => {
      const pos = d.position || POS_MAP[d.element_type]
      return pos === posFilter
    })
  }

  const currentSection = sections.find(s => s.items.some(i => i.id === tab))

  return (
    <div className={`layout ${sidebarOpen ? '' : 'sidebar-is-collapsed'}`}>
      <header className="topbar">
        <div className="topbar-left">
          <div className="topbar-brand">
            <span className="brand-icon">xP</span>
            <span className="brand-text">FPL Analytics</span>
          </div>
          <button className="sidebar-toggle" onClick={() => setSidebarOpen(o => !o)}>
            {sidebarOpen ? <ChevronLeft size={16} strokeWidth={1.5} /> : <ChevronRight size={16} strokeWidth={1.5} />}
          </button>
          <button className="sidebar-toggle-mobile" onClick={() => setSidebarOpen(o => !o)}><Menu size={18} strokeWidth={1.5} /></button>
          {currentSection && (
            <nav className="topbar-nav">
              {currentSection.items.map(item => (
                <button
                  key={item.id}
                  className={`topbar-tab ${tab === item.id ? 'active' : ''}`}
                  onClick={() => setTab(item.id)}
                >
                  {item.label}
                </button>
              ))}
            </nav>
          )}
        </div>
        <div className="topbar-right">
          {currentGw && (
            <button className="topbar-gw" onClick={() => setTab('allfix')} title="View fixtures">
              GW{currentGw}
            </button>
          )}
          <button className="theme-toggle" onClick={() => setTheme(t => t === 'dark' ? 'light' : 'dark')} title={`Switch to ${theme === 'dark' ? 'light' : 'dark'} mode`}>
            {theme === 'dark' ? <Sun size={16} strokeWidth={1.5} /> : <Moon size={16} strokeWidth={1.5} />}
          </button>
          <div className="account-wrapper" ref={accountRef}>
            <button className="account-btn" onClick={() => setShowAccountMenu(o => !o)} title={managerProfile ? managerProfile.manager_name : 'Link FPL account'}>
              {managerProfile ? (
                <span className="account-avatar">{managerProfile.manager_name.charAt(0).toUpperCase()}</span>
              ) : (
                <UserCircle size={18} strokeWidth={1.5} />
              )}
            </button>
            {showAccountMenu && (
              <div className="account-dropdown">
                {managerProfile ? (
                  <>
                    <div className="account-info">
                      <span className="account-greeting">Hello, {managerProfile.manager_name.split(' ')[0]}</span>
                      <span className="account-team">{managerProfile.team_name}</span>
                      <div className="account-stats">
                        <span><Trophy size={12} strokeWidth={1.5} /> {managerProfile.overall_points} pts</span>
                        <span>Rank {formatRank(managerProfile.overall_rank)}</span>
                      </div>
                    </div>
                    <button className="account-action" onClick={unlinkAccount}>
                      <LogOut size={14} strokeWidth={1.5} /> Unlink account
                    </button>
                  </>
                ) : (
                  <div className="account-link-form">
                    <span className="account-link-label">Enter your FPL Manager ID</span>
                    <div className="account-link-row">
                      <input
                        className="account-link-input"
                        value={accountIdInput}
                        onChange={e => setAccountIdInput(e.target.value)}
                        placeholder="e.g. 123456"
                        onKeyDown={e => e.key === 'Enter' && linkAccount()}
                        autoFocus
                      />
                      <button className="account-link-btn" onClick={linkAccount}>Link</button>
                    </div>
                    <span className="account-link-hint">Find it in the URL of your FPL team page</span>
                  </div>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      <div className="layout-body">
      {sidebarOpen && <div className="sidebar-backdrop" onClick={() => setSidebarOpen(false)} />}
      <aside className={`sidebar ${sidebarOpen ? 'open' : 'collapsed'}`}>
        <nav className="sidebar-nav">
          {sections.map(section => {
            const isActiveSection = section.items.some(i => i.id === tab)
            return (
              <div key={section.title} className={`nav-section ${isActiveSection ? 'nav-section-active' : ''}`}>
                {sidebarOpen && <div className="nav-section-title">{section.title}</div>}
                {section.items.map(item => (
                  <button
                    key={item.id}
                    className={`nav-item ${tab === item.id ? 'active' : ''}`}
                    onClick={() => { setTab(item.id); if (window.innerWidth <= 768) setSidebarOpen(false); }}
                    title={item.label}
                  >
                    {(() => { const Icon = NAV_ICONS[item.id]; return Icon ? <Icon size={18} strokeWidth={1.5} className="nav-icon" /> : <span className="nav-icon">·</span> })()}
                    {sidebarOpen && <span className="nav-label">{item.label}</span>}
                  </button>
                ))}
              </div>
            )
          })}
        </nav>
      </aside>

      <div className="main-area">
        <h1 className="page-title page-title-mobile-only">
          {sections.flatMap(s => s.items).find(i => i.id === tab)?.label}
        </h1>

        {showTicker && allFixtures.length > 0 && currentGw && (
          <div className="fixture-ticker">
            <div className="ticker-scroll">
              {allFixtures.filter(f => f.event === currentGw).map(f => (
                <span key={f.id} className="ticker-chip">
                  <span className={`ticker-side fdr-${f.fdr_home || 3}`}>{f.team_h}</span>
                  <span className="ticker-vs">{f.finished ? `${f.team_h_score}-${f.team_a_score}` : 'vs'}</span>
                  <span className={`ticker-side fdr-${f.fdr_away || 3}`}>{f.team_a}</span>
                </span>
              ))}
            </div>
            <button className="ticker-close" onClick={() => setShowTicker(false)}>×</button>
          </div>
        )}

        <main className="content">
          {['xp', 'form', 'risers'].includes(tab) && (
            <div className="filters">
              {positions.map(p => (
                <button
                  key={p}
                  className={`filter-btn ${posFilter === p ? 'active' : ''}`}
                  onClick={() => setPosFilter(p)}
                >
                  {p}
                </button>
              ))}
            </div>
          )}

          {['form', 'risers'].includes(tab) && (
            <div className="signal-filters">
              <label>
                <span>Min Own%</span>
                <input type="number" value={minOwnership} step="0.5" min="0"
                  onChange={e => setMinOwnership(parseFloat(e.target.value) || 0)} />
              </label>
              <label>
                <span>Min Start Rate</span>
                <input type="number" value={minStartRate} step="0.1" min="0" max="1"
                  onChange={e => setMinStartRate(parseFloat(e.target.value) || 0)} />
              </label>
              <label>
                <span>Min Apps</span>
                <input type="number" value={minAppearances} step="1" min="1"
                  onChange={e => setMinAppearances(parseInt(e.target.value) || 1)} />
              </label>
            </div>
          )}

          {loading && <SkeletonTable cols={['xp','captaincy','form','risers','momentum'].includes(tab) ? 8 : 5} />}
          {error && !loading && <ErrorCard message={error} onRetry={() => setError(null)} />}

          {tab === 'dashboard' && (
            <DashboardView
              xpData={xpData}
              captaincyData={captaincyData}
              risersData={risersData}
              allFixtures={allFixtures}
              currentGw={currentGw}
              onNavigate={setTab}
            />
          )}
          {tab === 'xp' && <XPTable data={filterByPos(xpData)} />}
          {tab === 'allfix' && <AllFixturesView fixtures={allFixtures} />}
          {tab === 'fixtures' && <FixturesView fdr={fdrData} rankings={rankingsData} />}
          {tab === 'form' && <FormTable data={filterByPos(formData)} />}
          {tab === 'risers' && <RisersTable data={filterByPos(risersData)} />}
          {tab === 'momentum' && <MomentumTable data={momentumData} />}
          {tab === 'captaincy' && <CaptaincyView data={filterByPos(captaincyData)} />}
          {tab === 'squad' && squadData && <SquadView data={squadData} />}
          {tab === 'live' && (
            <LiveGWView
              data={liveData}
              managerId={managerId}
              polling={livePolling}
              setPolling={setLivePolling}
              onFetch={fetchLiveTeam}
            />
          )}
          {tab === 'pickteam' && (
            <PickTeamView
              data={pickTeamData}
              managerId={managerId}
              freeTransfers={freeTransfers}
              setFreeTransfers={setFreeTransfers}
              onFetch={fetchPickTeam}
            />
          )}
          {tab === 'myteam' && (
            <MyTeamView
              data={myTeamData}
              managerId={managerId}
              onFetch={fetchMyTeam}
            />
          )}
          {tab === 'transfers' && (
            <TransfersView
              data={transfersData}
              managerId={managerId}
              freeTransfers={freeTransfers}
              setFreeTransfers={setFreeTransfers}
              onFetch={fetchTransfers}
            />
          )}
          {tab === 'planner' && (
            <PlannerView
              data={plannerData}
              managerId={managerId}
              freeTransfers={freeTransfers}
              setFreeTransfers={setFreeTransfers}
              horizon={plannerHorizon}
              setHorizon={setPlannerHorizon}
              onFetch={fetchPlanner}
            />
          )}
          {tab === 'chips' && (
            <ChipStrategyView data={chipData} managerId={managerId} onFetch={fetchChipStrategy} />
          )}
          {tab === 'accuracy' && accuracyData && <AccuracyView data={accuracyData} />}
          {tab === 'probabilities' && fixtureProbData && <ProbabilitiesView data={fixtureProbData} />}
          {tab === 'ticker' && fixtureTickerData && <FixtureTickerView data={fixtureTickerData} />}
          {tab === 'pricewatch' && priceWatchData && <PriceWatchView data={priceWatchData} />}
          {tab === 'setpieces' && setPieceData && <SetPieceView data={setPieceData} />}
          {tab === 'risk' && <PlayerRiskView data={playerRiskData} managerId={managerId} onFetch={() => {
            setLoading(true)
            fetch(`${API}/analytics/player-risk/${managerId}`).then(r => r.json()).then(setPlayerRiskData).catch(console.error).finally(() => setLoading(false))
          }} />}
          {tab === 'rankmover' && <RankMoverView data={rankMoverData} managerId={managerId} onFetch={fetchRankMover} />}
          {tab === 'advisor' && <AdvisorChat managerId={managerId} />}
        </main>
      </div>
      </div>

      <nav className="mobile-bottom-nav">
        {[
          { id: 'xp', label: 'xP', Icon: Target },
          { id: 'captaincy', label: 'Captain', Icon: Crown },
          { id: 'live', label: 'Live', Icon: Radio },
          { id: 'pickteam', label: 'Pick', Icon: Grid3x3 },
          { id: 'transfers', label: 'Transfers', Icon: ArrowLeftRight },
        ].map(item => (
          <button
            key={item.id}
            className={`bottom-nav-item ${tab === item.id ? 'active' : ''}`}
            onClick={() => setTab(item.id)}
          >
            <item.Icon size={18} strokeWidth={1.5} className="bottom-nav-icon" />
            <span className="bottom-nav-label">{item.label}</span>
          </button>
        ))}
      </nav>

      <ToastContainer toasts={toasts} />
    </div>
  )
}

function ErrorCard({ message, onRetry }) {
  return (
    <div className="error-card">
      <span className="error-card-msg">{message}</span>
      {onRetry && <button className="error-card-retry" onClick={onRetry}>Retry</button>}
    </div>
  )
}

function FdrCell({ fdr, label }) {
  return (
    <td className={`fdr-cell fdr-${fdr || 3}`}>
      {label}
    </td>
  )
}

function AllFixturesView({ fixtures }) {
  const byEvent = useMemo(() => {
    const map = {}
    for (const f of fixtures) {
      if (!f.event) continue
      if (!map[f.event]) map[f.event] = []
      map[f.event].push(f)
    }
    return map
  }, [fixtures])

  const events = Object.keys(byEvent).map(Number).sort((a, b) => a - b)

  // Find current/next GW: first event with an unfinished fixture
  const currentGw = events.find(gw => byEvent[gw].some(f => !f.finished)) || events[events.length - 1]

  const [viewGw, setViewGw] = useState(null)
  const displayGw = viewGw ?? currentGw

  const gwFixtures = byEvent[displayGw] || []

  const formatDate = (iso) => {
    if (!iso) return ''
    const d = new Date(iso)
    return d.toLocaleDateString('en-GB', { weekday: 'short', day: 'numeric', month: 'short' }) +
      ' ' + d.toLocaleTimeString('en-GB', { hour: '2-digit', minute: '2-digit' })
  }

  return (
    <div className="all-fixtures-view">
      <div className="gw-nav">
        <button disabled={displayGw <= events[0]} onClick={() => setViewGw(displayGw - 1)}>&larr;</button>
        <span className="gw-label">Gameweek {displayGw}</span>
        <button disabled={displayGw >= events[events.length - 1]} onClick={() => setViewGw(displayGw + 1)}>&rarr;</button>
        {viewGw !== null && viewGw !== currentGw && (
          <button className="gw-current-btn" onClick={() => setViewGw(null)}>Current</button>
        )}
      </div>

      {!gwFixtures.some(f => f.finished) && (
        <div className="fdr-key" style={{ marginBottom: 12 }}>
          <span className="fdr-key-label">Difficulty:</span>
          {[1,2,3,4,5].map(n => (
            <span key={n} className={`fdr-key-item fdr-${n}`}>{n}</span>
          ))}
          <span className="fdr-key-desc">1=easy &rarr; 5=hard</span>
        </div>
      )}

      <div className="fixture-cards">
        {gwFixtures.map(f => {
          const isUpcoming = !f.finished
          return (
            <div key={f.id} className={`fixture-card ${f.finished ? 'finished' : 'upcoming'}`}>
              <div className="fixture-date">{formatDate(f.kickoff_time)}</div>
              <div className="fixture-match">
                <div className="fixture-team home">
                  <span className="fixture-team-name">{f.team_h}</span>
                  {isUpcoming && f.fdr_home && (
                    <span className={`fixture-fdr fdr-${f.fdr_home}`}>
                      {f.fdr_home}
                    </span>
                  )}
                </div>
                <div className="fixture-score">
                  {f.finished
                    ? <span className="score-final">{f.team_h_score} - {f.team_a_score}</span>
                    : <span className="score-vs">vs</span>
                  }
                </div>
                <div className="fixture-team away">
                  {isUpcoming && f.fdr_away && (
                    <span className={`fixture-fdr fdr-${f.fdr_away}`}>
                      {f.fdr_away}
                    </span>
                  )}
                  <span className="fixture-team-name">{f.team_a}</span>
                </div>
              </div>
            </div>
          )
        })}
      </div>
    </div>
  )
}

function FixturesView({ fdr, rankings }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('rank')
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />
  const [teamFilter, setTeamFilter] = useState('')
  const [fdrSortBy, setFdrSortBy] = useState('sum')

  const teamFixtures = useMemo(() => {
    const map = {}
    for (const f of fdr) {
      if (!map[f.team_h_name]) map[f.team_h_name] = { id: f.team_h_id, fixtures: [] }
      if (!map[f.team_a_name]) map[f.team_a_name] = { id: f.team_a_id, fixtures: [] }
      map[f.team_h_name].fixtures.push({
        event: f.event, opponent: f.team_a_name, side: 'H', fdr: f.fdr_home,
      })
      map[f.team_a_name].fixtures.push({
        event: f.event, opponent: f.team_h_name, side: 'A', fdr: f.fdr_away,
      })
    }
    return map
  }, [fdr])

  const allEvents = useMemo(() => {
    const evts = [...new Set(fdr.map(f => f.event))].sort((a, b) => a - b)
    return evts.slice(0, 10)
  }, [fdr])

  const teamRows = useMemo(() => {
    let names = Object.keys(teamFixtures)
    if (teamFilter) {
      const q = teamFilter.toLowerCase()
      names = names.filter(n => n.toLowerCase().includes(q))
    }
    return names.map(name => {
      const tf = teamFixtures[name]
      const sum = allEvents.reduce((acc, gw) => {
        const m = tf.fixtures.find(f => f.event === gw)
        return acc + (m ? m.fdr : 3)
      }, 0)
      return { name, tf, sum }
    }).sort((a, b) => fdrSortBy === 'sum' ? a.sum - b.sum : a.name.localeCompare(b.name))
  }, [teamFixtures, allEvents, teamFilter, fdrSortBy])

  return (
    <div className="fixtures-view">
      <div className="fdr-key">
        <span className="fdr-key-label">FDR Key:</span>
        {[1,2,3,4,5].map(n => (
          <span key={n} className={`fdr-key-item fdr-${n}`}>{n}</span>
        ))}
        <span className="fdr-key-desc">1=easy, 5=hard</span>
      </div>

      <h3>Fixture Difficulty — Next {allEvents.length} GWs</h3>
      <div className="view-toolbar">
        <SearchInput value={teamFilter} onChange={setTeamFilter} placeholder="Filter teams..." />
        <button className={`toolbar-btn ${fdrSortBy === 'sum' ? 'active' : ''}`} onClick={() => setFdrSortBy(s => s === 'sum' ? 'name' : 'sum')}>
          Sort: {fdrSortBy === 'sum' ? 'Easiest' : 'A-Z'}
        </button>
      </div>
      <div className="fdr-grid-wrapper">
        <table className="fdr-grid">
          <thead>
            <tr>
              <th>Team</th>
              {allEvents.map(gw => <th key={gw}>GW{gw}</th>)}
              <th className="fdr-sum-header">Sum</th>
            </tr>
          </thead>
          <tbody>
            {teamRows.map(({ name, tf, sum }) => (
              <tr key={name}>
                <td className="name fdr-team">{name}</td>
                {allEvents.map(gw => {
                  const match = tf.fixtures.find(f => f.event === gw)
                  if (!match) return <td key={gw} className="fdr-cell fdr-blank">-</td>
                  return (
                    <FdrCell key={gw} fdr={match.fdr}
                      label={`${match.opponent} (${match.side})`}
                    />
                  )
                })}
                <td className={`fdr-sum ${sum <= allEvents.length * 2.5 ? 'fdr-sum-easy' : sum >= allEvents.length * 3.5 ? 'fdr-sum-hard' : ''}`}>
                  {sum}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h3>Team Rankings</h3>
      <table className="data-table">
        <thead>
          <tr>
            <S label="#" field="rank" />
            <S label="Team" field="short_name" />
            <S label="Attack" field="attack_rating" />
            <S label="Defence" field="defence_rating" />
            <S label="Strength" field="strength_score" />
            <S label="Form" field="form_score" />
            <S label="MP" field="matches_played" />
          </tr>
        </thead>
        <tbody>
          {sorted(rankings).map(t => (
            <tr key={t.team_id}>
              <td>{t.rank}</td>
              <td className="name">{t.short_name}</td>
              <td>{t.attack_rating?.toFixed(3) ?? '-'}</td>
              <td>{t.defence_rating?.toFixed(3) ?? '-'}</td>
              <td className="xp">{t.strength_score.toFixed(3)}</td>
              <td className={t.form_score > 0 ? 'positive' : t.form_score < 0 ? 'negative' : ''}>
                {t.form_score > 0 ? '+' : ''}{t.form_score.toFixed(3)}
              </td>
              <td>{t.matches_played}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function PitchView({ squad, showCaptain = false, signalFilter = 'auto' }) {
  const starters = squad.filter(p => p.starting)
  const bench = squad.filter(p => !p.starting)

  const gk = starters.filter(p => p.element_type === 1)
  const def_ = starters.filter(p => p.element_type === 2)
  const mid = starters.filter(p => p.element_type === 3)
  const fwd = starters.filter(p => p.element_type === 4)

  const PlayerCard = ({ p }) => {
    const pos = p.position || POS_MAP[p.element_type]
    const shirtColor = p.team_color || SHIRT_COLORS[pos] || '#666'
    const signal = signalFilter === 'none' ? null : signalFilter === 'auto' ? p.signal : (p.signal === signalFilter ? p.signal : null)
    return (
      <div className={`pitch-player pos-bg-${pos}`}>
        <div className="pitch-shirt">
          {showCaptain && p.is_captain && <span className="captain-badge">C</span>}
          {showCaptain && p.is_vice_captain && <span className="captain-badge vc">V</span>}
          <ShirtSVG color={shirtColor} />
        </div>
        <div className="pitch-name">{p.web_name}</div>
        <div className="pitch-info">
          <span className="pitch-xp">{p.xp.toFixed(1)}</span>
          <span className="pitch-cost">{formatCost(p.cost)}</span>
        </div>
        {p.opponent && (
          <div className="pitch-fixture">
            <span className={`pitch-fixture-badge fdr-${p.fdr || 3}`}>
              {p.opponent} {p.is_home ? '(H)' : '(A)'}
            </span>
          </div>
        )}
        {signal && SIGNAL_LABELS[signal] && (
          <span className={`pitch-signal signal-${signal}`}>{SIGNAL_LABELS[signal]}</span>
        )}
        {p.ownership != null && (
          <div className="pitch-eo">
            <span className={`pitch-own ${p.ownership <= 10 ? 'own-low' : p.ownership >= 50 ? 'own-high' : ''}`}>{p.ownership.toFixed(0)}%</span>
            <span className={`pitch-diff ${p.differential_value >= 3 ? 'diff-high' : p.differential_value >= 1.5 ? 'diff-mid' : ''}`}>D:{p.differential_value.toFixed(1)}</span>
          </div>
        )}
        <div className="pitch-enrichment">
          {p.risk_score > 0 && <span className={`enr-badge enr-risk ${p.risk_score >= 30 ? 'enr-high' : 'enr-med'}`} title={p.risk_flags?.join(', ')}>!</span>}
          {p.price_direction === 'rising' && <span className="enr-badge enr-rise" title={`Price rising (${p.price_confidence})`}>&uarr;</span>}
          {p.price_direction === 'falling' && <span className="enr-badge enr-fall" title={`Price falling (${p.price_confidence})`}>&darr;</span>}
          {p.set_pieces?.length > 0 && <span className="enr-badge enr-sp" title={p.set_pieces.join(', ')}>SP</span>}
        </div>
      </div>
    )
  }

  return (
    <div className="pitch">
      <div className="pitch-field">
        <div className="pitch-row">{fwd.map(p => <PlayerCard key={p.player_id} p={p} />)}</div>
        <div className="pitch-row">{mid.map(p => <PlayerCard key={p.player_id} p={p} />)}</div>
        <div className="pitch-row">{def_.map(p => <PlayerCard key={p.player_id} p={p} />)}</div>
        <div className="pitch-row">{gk.map(p => <PlayerCard key={p.player_id} p={p} />)}</div>
      </div>
      {bench.length > 0 && (
        <div className="pitch-bench">
          <div className="bench-label">Bench</div>
          <div className="pitch-row bench-row">
            {bench.map(p => <PlayerCard key={p.player_id} p={p} />)}
          </div>
        </div>
      )}
    </div>
  )
}

function DifferentialScatter({ data }) {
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
            contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-h)', fontSize: 12 }}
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

// Floor · expected · ceiling from the points distribution. The marker sits on the
// distribution's OWN mean (breakdown.dist_mean) — the true centre of floor..ceiling.
// Note: dist_mean != the served/blended ranking value (row.xp) for GK/DEF, and !=
// the component-composed total_xp; for MID/FWD served xp == dist_mean exactly.
// floor/ceiling are percentile points, so for doubtful/benched players the mean can
// sit just outside a band that has collapsed toward 0 — the marker clamps to track.
function DistBar({ floor, mean, ceiling, max }) {
  const lo = Math.max(0, floor ?? 0)
  const hi = Math.max(lo, ceiling ?? 0)
  const m = mean ?? 0
  const at = (v) => Math.max(0, Math.min(100, (v / max) * 100))
  const left = at(lo)
  const width = Math.max(1.5, at(hi) - left)
  return (
    <div className="dist-bar" role="img"
      aria-label={`floor ${lo.toFixed(1)}, expected ${m.toFixed(1)}, ceiling ${hi.toFixed(1)}`}
      title={`Floor ${lo.toFixed(1)}  ·  Expected ${m.toFixed(1)}  ·  Ceiling ${hi.toFixed(1)}`}>
      <span className="dist-end">{lo.toFixed(1)}</span>
      <span className="dist-track">
        <span className="dist-range" style={{ left: `${left}%`, width: `${width}%` }} />
        <span className="dist-marker" style={{ left: `${at(m)}%` }} />
      </span>
      <span className="dist-end">{hi.toFixed(1)}</span>
    </div>
  )
}

// p_haul is a relative UPSIDE RANKING SCORE (0–1), NOT a calibrated probability —
// its face-value calibration is unverified (see advisor_tools.py). The bar length is
// a relative visual only; it is never labelled as a percentage.
function UpsideBar({ value }) {
  const v = value ?? 0
  const len = Math.max(0, Math.min(100, v * 100))
  const tone = v >= 0.5 ? 'hi' : v >= 0.25 ? 'mid' : 'lo'
  return (
    <div className={`upside-bar tone-${tone}`} role="img"
      aria-label={`upside score ${v.toFixed(2)} of 1`}
      title={`Upside score ${v.toFixed(2)} — relative haul upside, not a probability`}>
      <span className="upside-fill" style={{ width: `${len}%` }} />
      <span className="upside-val">{v.toFixed(2)}</span>
    </div>
  )
}

function XPTable({ data }) {
  const { sortKey, sortDir, toggle, setSort, sorted } = useSort('xp')
  const [selectedPlayer, setSelectedPlayer] = useState(null)
  const [showChart, setShowChart] = useState(false)
  const [search, setSearch] = useState('')
  const [compareIds, setCompareIds] = useState(new Set())
  const [showCompare, setShowCompare] = useState(false)

  const accessor = (d, k) => {
    if (k.startsWith('breakdown.')) return d.breakdown?.[k.slice(10)]
    return d[k]
  }

  const filtered = useMemo(() => {
    if (!search) return data
    const q = search.toLowerCase()
    return data.filter(p => p.web_name.toLowerCase().includes(q) || p.team?.toLowerCase().includes(q))
  }, [data, search])

  const rows = sorted(filtered, accessor).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  // Shared domain so every row's Range bar is visually comparable. Computed from the
  // whole dataset (not the visible/sorted slice) so the scale is stable across sorting,
  // searching and rank-mode changes. Min 12 so a low-ceiling set doesn't fill every bar.
  const scaleMax = useMemo(
    () => Math.max(12, ...data.map(p => p.breakdown?.ceiling ?? 0)),
    [data]
  )

  const RANK_MODES = [
    ['xp', 'Value'],
    ['breakdown.p_haul', 'Upside'],
    ['breakdown.floor', 'Floor'],
  ]

  const toggleCompare = (id) => {
    setCompareIds(prev => {
      const next = new Set(prev)
      if (next.has(id)) next.delete(id)
      else if (next.size < 4) next.add(id)
      return next
    })
  }

  const comparePlayers = data.filter(p => compareIds.has(p.player_id))

  const csvColumns = [
    { label: 'Player', get: p => p.web_name },
    { label: 'Pos', get: p => p.position },
    { label: 'Team', get: p => p.team },
    { label: 'Cost', get: p => (p.now_cost / 10).toFixed(1) },
    { label: 'Own%', get: p => p.ownership.toFixed(1) },
    { label: 'xP', get: p => p.xp.toFixed(2) },
    { label: 'Expected (dist mean)', get: p => (p.breakdown.dist_mean ?? p.xp).toFixed(2) },
    { label: 'Floor', get: p => (p.breakdown.floor ?? 0).toFixed(1) },
    { label: 'Ceiling', get: p => (p.breakdown.ceiling ?? 0).toFixed(1) },
    { label: 'Upside (p_haul)', get: p => (p.breakdown.p_haul ?? 0).toFixed(3) },
    { label: 'Diff Val', get: p => p.differential_value.toFixed(2) },
    { label: 'Mins', get: p => p.breakdown.minutes.toFixed(1) },
    { label: 'Goals', get: p => p.breakdown.goals.toFixed(1) },
    { label: 'Assists', get: p => p.breakdown.assists.toFixed(1) },
  ]

  if (!data.length && !rows.length) return <EmptyState icon="—" title="No xP data" message="Expected points will appear once the model runs for the current gameweek." />

  return (
    <>
      <div className="view-toolbar">
        <SearchInput value={search} onChange={setSearch} />
        <div className="rank-toggle" role="group" aria-label="Rank by">
          <span className="rank-toggle-label">Rank</span>
          {RANK_MODES.map(([k, label]) => (
            <button key={k} className={sortKey === k ? 'active' : ''}
              onClick={() => setSort(k)}>{label}</button>
          ))}
        </div>
        <button className={`toolbar-btn ${showChart ? 'active' : ''}`} onClick={() => setShowChart(c => !c)}>
          {showChart ? 'Hide Chart' : 'Chart'}
        </button>
        {compareIds.size >= 2 && (
          <button className="toolbar-btn active" onClick={() => setShowCompare(true)}>
            Compare ({compareIds.size})
          </button>
        )}
        <button className="toolbar-btn" onClick={() => exportCSV(rows, csvColumns, 'fpl-xp.csv')}>
          Export CSV
        </button>
      </div>

      <p className="view-subtitle">
        <strong>Range</strong> = floor · expected · ceiling from the points distribution; the marker is the distribution's mean.
        <strong> Upside</strong> is a relative haul-upside score (0–1), <em>not</em> a probability.
        The headline <strong>xP</strong> is the served ranking value — equal to the mean for MID/FWD, blended toward recent form for GK/DEF.
      </p>

      {showChart && <DifferentialScatter data={filtered} />}

      <div className="table-scroll">
        <table className="data-table sticky-header">
          <thead>
            <tr>
              <th className="th-check"></th>
              <th>#</th>
              <S label="Player" field="web_name" />
              <S label="Pos" field="position" />
              <S label="Team" field="team" />
              <S label="Opp" field="opponent" />
              <S label="Cost" field="now_cost" />
              <S label="Own%" field="ownership" />
              <S label="xP" field="xp" />
              <S label="Range" field="breakdown.dist_mean" />
              <S label="Upside" field="breakdown.p_haul" />
              <S label="Diff Val" field="differential_value" />
              <S label="Mins" field="breakdown.minutes" />
              <S label="Goals" field="breakdown.goals" />
              <S label="Assists" field="breakdown.assists" />
              <S label="CS" field="breakdown.clean_sheet" />
              <S label="DefCon" field="breakdown.defensive_contribution" />
              <S label="Bonus" field="breakdown.bonus" />
            </tr>
          </thead>
          <tbody>
            {rows.map((p, i) => (
              <tr key={p.player_id} className={compareIds.has(p.player_id) ? 'row-selected' : ''}>
                <td className="td-check">
                  <input type="checkbox" checked={compareIds.has(p.player_id)}
                    onChange={() => toggleCompare(p.player_id)} />
                </td>
                <td>{i + 1}</td>
                <td className="name clickable" onClick={() => setSelectedPlayer(p)}>{p.web_name}</td>
                <td><span className={`pos pos-${p.position}`}>{p.position}</span></td>
                <td>{p.team}</td>
                <td className={p.is_home ? 'positive' : ''}>{p.opponent}{p.opponent ? (p.is_home ? ' (H)' : ' (A)') : ''}</td>
                <td>{formatCost(p.now_cost)}</td>
                <td>{p.ownership.toFixed(1)}%</td>
                <td className="xp">{p.xp.toFixed(2)}</td>
                <td className="td-dist"><DistBar floor={p.breakdown.floor} mean={p.breakdown.dist_mean ?? p.xp} ceiling={p.breakdown.ceiling} max={scaleMax} /></td>
                <td className="td-upside"><UpsideBar value={p.breakdown.p_haul} /></td>
                <td className={p.differential_value >= 3 ? 'diff-high' : p.differential_value >= 1.5 ? 'diff-mid' : ''}>{p.differential_value.toFixed(2)}</td>
                <td>{p.breakdown.minutes.toFixed(1)}</td>
                <td>{p.breakdown.goals.toFixed(1)}</td>
                <td>{p.breakdown.assists.toFixed(1)}</td>
                <td>{p.breakdown.clean_sheet.toFixed(1)}</td>
                <td>{p.breakdown.defensive_contribution.toFixed(1)}</td>
                <td>{p.breakdown.bonus.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      {selectedPlayer && <PlayerDetailModal player={selectedPlayer} onClose={() => setSelectedPlayer(null)} allPlayers={data} />}
      {showCompare && comparePlayers.length >= 2 && <CompareModal players={comparePlayers} onClose={() => setShowCompare(false)} />}
    </>
  )
}

function FormTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('overperformance_p90')
  const [showChart, setShowChart] = useState(false)

  const filtered = data.filter(d => d.element_type !== 1)
  const rows = sorted(filtered).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="—" title="No form data" message="Adjust filters or wait for enough fixtures to calculate form vs luck." />

  const flagged = rows.filter(p => (p.value_signal || p.signal) === 'overperforming').slice(0, 3)

  const chartData = filtered.slice(0, 60).map(p => ({
    name: p.web_name,
    overperformance: p.overperformance_p90,
    xp: p.xp || 0,
    pos: POS_MAP[p.element_type],
  }))

  return (
    <>
      <div className="view-toolbar">
        <button className={`toolbar-btn ${showChart ? 'active' : ''}`} onClick={() => setShowChart(c => !c)}>
          {showChart ? 'Hide Chart' : 'Chart'}
        </button>
      </div>

      {showChart && (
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
              <Scatter data={chartData.filter(d => d.pos === 'DEF')} fill={POS_COLORS.DEF} name="DEF" opacity={0.8} />
              <Scatter data={chartData.filter(d => d.pos === 'MID')} fill={POS_COLORS.MID} name="MID" opacity={0.8} />
              <Scatter data={chartData.filter(d => d.pos === 'FWD')} fill={POS_COLORS.FWD} name="FWD" opacity={0.8} />
            </ScatterChart>
          </ResponsiveContainer>
          <div className="chart-legend">
            {['DEF','MID','FWD'].map(pos => (
              <span key={pos} className="legend-item"><span className="legend-dot" style={{ background: POS_COLORS[pos] }} />{pos}</span>
            ))}
            <span className="legend-hint">Right = overperforming (regression risk), Left = underperforming (upside)</span>
          </div>
        </div>
      )}

      {flagged.length > 0 && (
        <div className="alert-banner alert-warn">
          <span className="alert-icon">⚠</span>
          <span>Regression risk: {flagged.map(p => p.web_name).join(', ')} significantly overperforming xG — returns may decline.</span>
        </div>
      )}
      <div className="table-scroll">
        <table className="data-table">
          <thead>
            <tr>
              <S label="Player" field="web_name" />
              <S label="Pos" field="element_type" />
              <S label="Goals" field="actual_goals" />
              <S label="xG" field="xg" />
              <S label="Assists" field="actual_assists" />
              <S label="xA" field="xa" />
              <S label="Over/90" field="overperformance_p90" />
              <S label="xP" field="xp" />
              <S label="Value" field="value_signal" />
            </tr>
          </thead>
          <tbody>
            {rows.map(p => (
              <tr key={p.player_id} className={p.value_signal || p.signal}>
                <td className="name">{p.web_name}</td>
                <td><span className={`pos pos-${POS_MAP[p.element_type]}`}>{POS_MAP[p.element_type]}</span></td>
                <td>{p.actual_goals}</td>
                <td>{p.xg.toFixed(2)}</td>
                <td>{p.actual_assists}</td>
                <td>{p.xa.toFixed(2)}</td>
                <td className={p.overperformance_p90 > 0 ? 'positive' : 'negative'}>
                  {p.overperformance_p90 > 0 ? '+' : ''}{p.overperformance_p90.toFixed(3)}
                </td>
                <td>{(p.xp || 0).toFixed(2)}</td>
                <td><span className={`signal signal-${p.value_signal || p.signal}`}>{(p.value_signal || p.signal).replace('_', ' ')}</span></td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  )
}

function RisersTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('adjusted_score')
  const [showChart, setShowChart] = useState(false)
  const rows = sorted(data).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="—" title="No risers data" message="Adjust filters or wait for enough gameweeks to detect rising players." />

  const hotRisers = rows.filter(p => p.signal === 'rising').slice(0, 3)
  const riserChartData = [...data].sort((a, b) => (b.adjusted_score || 0) - (a.adjusted_score || 0)).slice(0, 15).map(p => ({
    name: p.web_name,
    score: p.adjusted_score || 0,
    signal: p.signal,
  }))

  return (
    <>
      <div className="view-toolbar">
        <button className={`toolbar-btn ${showChart ? 'active' : ''}`} onClick={() => setShowChart(c => !c)}>
          {showChart ? 'Hide Chart' : 'Chart'}
        </button>
      </div>

      {showChart && (
        <div className="chart-container">
          <h4 className="chart-title">Top 15 Risers — Adjusted Score</h4>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={riserChartData} layout="vertical" margin={{ left: 80, right: 20, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis type="number" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="name" tick={{ fill: 'var(--text)', fontSize: 11 }} axisLine={false} tickLine={false} width={80} />
              <Bar dataKey="score" radius={[0, 4, 4, 0]} barSize={16}>
                {riserChartData.map((d, i) => (
                  <Cell key={i} fill={d.signal === 'rising' ? '#00d68f' : d.signal === 'falling' ? '#ff6b6b' : '#5c6478'} />
                ))}
              </Bar>
              <RTooltip
                contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-h)', fontSize: 12 }}
                formatter={(v) => [v.toFixed(4), 'Adj Score']}
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}

      {hotRisers.length > 0 && (
        <div className="alert-banner alert-info">
          <span className="alert-icon">🔥</span>
          <span>Rising: {hotRisers.map(p => p.web_name).join(', ')} — increasing minutes share and shot involvement.</span>
        </div>
      )}
      <div className="table-scroll">
        <table className="data-table">
          <thead>
        <tr>
          <S label="Player" field="web_name" />
          <S label="Pos" field="element_type" />
          <S label="Mins delta" field="minutes_delta" />
          <S label="Start rate delta" field="start_rate_delta" />
          <S label="xGI delta" field="xgi_delta" />
          <S label="Raw" field="riser_score" />
          <S label="xP" field="xp" />
          <S label="Adj Score" field="adjusted_score" />
          <S label="Signal" field="signal" />
        </tr>
      </thead>
      <tbody>
        {rows.map(p => (
          <tr key={p.player_id} className={p.signal}>
            <td className="name">{p.web_name}</td>
            <td><span className={`pos pos-${POS_MAP[p.element_type]}`}>{POS_MAP[p.element_type]}</span></td>
            <td className={p.minutes_delta > 0 ? 'positive' : 'negative'}>
              {p.minutes_delta > 0 ? '+' : ''}{p.minutes_delta.toFixed(1)}
            </td>
            <td className={p.start_rate_delta > 0 ? 'positive' : 'negative'}>
              {p.start_rate_delta > 0 ? '+' : ''}{p.start_rate_delta.toFixed(2)}
            </td>
            <td className={p.xgi_delta > 0 ? 'positive' : 'negative'}>
              {p.xgi_delta > 0 ? '+' : ''}{p.xgi_delta.toFixed(3)}
            </td>
            <td className={p.riser_score > 0 ? 'positive' : 'negative'}>
              {p.riser_score > 0 ? '+' : ''}{p.riser_score.toFixed(4)}
            </td>
            <td>{(p.xp || 0).toFixed(2)}</td>
            <td className={(p.adjusted_score || 0) > 0 ? 'positive' : 'negative'}>
              {(p.adjusted_score || 0) > 0 ? '+' : ''}{(p.adjusted_score || 0).toFixed(4)}
            </td>
            <td><span className={`signal signal-${p.signal}`}>{p.signal}</span></td>
          </tr>
        ))}
      </tbody>
    </table>
      </div>
    </>
  )
}

function MomentumTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('overall_momentum')
  const [showChart, setShowChart] = useState(false)
  const rows = sorted(data)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="—" title="No momentum data" message="Team momentum is calculated from recent xG data." />

  const momChartData = [...data].sort((a, b) => b.overall_momentum - a.overall_momentum).map(m => ({
    name: m.team_name,
    attack: m.attack_momentum,
    defence: m.defence_momentum,
    overall: m.overall_momentum,
    signal: m.signal,
  }))

  return (
    <>
      <div className="view-toolbar">
        <button className={`toolbar-btn ${showChart ? 'active' : ''}`} onClick={() => setShowChart(c => !c)}>
          {showChart ? 'Hide Chart' : 'Chart'}
        </button>
      </div>

      {showChart && (
        <div className="chart-container">
          <h4 className="chart-title">Team Momentum — Attack vs Defence</h4>
          <ResponsiveContainer width="100%" height={Math.max(400, momChartData.length * 28)}>
            <BarChart data={momChartData} layout="vertical" margin={{ left: 50, right: 20, top: 5, bottom: 5 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis type="number" tick={{ fill: 'var(--text-muted)', fontSize: 11 }} axisLine={false} tickLine={false} />
              <YAxis type="category" dataKey="name" tick={{ fill: 'var(--text)', fontSize: 11 }} axisLine={false} tickLine={false} width={50} />
              <Bar dataKey="attack" fill="#ff6b6b" name="Attack" barSize={10} radius={[0, 4, 4, 0]} />
              <Bar dataKey="defence" fill="#4dabf7" name="Defence" barSize={10} radius={[0, 4, 4, 0]} />
              <RTooltip
                contentStyle={{ background: 'var(--bg-card)', border: '1px solid var(--border)', borderRadius: 8, color: 'var(--text-h)', fontSize: 12 }}
                formatter={(v, name) => [(v > 0 ? '+' : '') + v.toFixed(3), name]}
              />
            </BarChart>
          </ResponsiveContainer>
          <div className="chart-legend">
            <span className="legend-item"><span className="legend-dot" style={{ background: '#ff6b6b' }} />Attack</span>
            <span className="legend-item"><span className="legend-dot" style={{ background: '#4dabf7' }} />Defence</span>
            <span className="legend-hint">Positive = improving vs season average</span>
          </div>
        </div>
      )}

    <div className="table-scroll">
    <table className="data-table">
      <thead>
        <tr>
          <S label="Team" field="team_name" />
          <S label="Szn xGF" field="season_xgf" />
          <S label="Recent xGF" field="recent_xgf" />
          <S label="Atk Mom" field="attack_momentum" />
          <S label="Szn xGA" field="season_xga" />
          <S label="Recent xGA" field="recent_xga" />
          <S label="Def Mom" field="defence_momentum" />
          <S label="Overall" field="overall_momentum" />
          <S label="Signal" field="signal" />
        </tr>
      </thead>
      <tbody>
        {rows.map(m => (
          <tr key={m.team_id} className={m.signal}>
            <td className="name">{m.team_name}</td>
            <td>{m.season_xgf.toFixed(2)}</td>
            <td>{m.recent_xgf.toFixed(2)}</td>
            <td className={m.attack_momentum > 0 ? 'positive' : 'negative'}>
              {m.attack_momentum > 0 ? '+' : ''}{m.attack_momentum.toFixed(3)}
            </td>
            <td>{m.season_xga.toFixed(2)}</td>
            <td>{m.recent_xga.toFixed(2)}</td>
            <td className={m.defence_momentum > 0 ? 'positive' : 'negative'}>
              {m.defence_momentum > 0 ? '+' : ''}{m.defence_momentum.toFixed(3)}
            </td>
            <td className={m.overall_momentum > 0 ? 'positive' : 'negative'}>
              {m.overall_momentum > 0 ? '+' : ''}{m.overall_momentum.toFixed(3)}
            </td>
            <td><span className={`signal signal-${m.signal}`}>{m.signal}</span></td>
          </tr>
        ))}
      </tbody>
    </table>
    </div>
    </>
  )
}

function SquadView({ data }) {
  if (data.status !== 'Optimal') return <p>Optimisation failed: {data.status}</p>

  const starters = data.squad.filter(p => p.starting)
  const formation = `${starters.filter(p => p.element_type === 2).length}-${starters.filter(p => p.element_type === 3).length}-${starters.filter(p => p.element_type === 4).length}`

  return (
    <div className="squad-view">
      <div className="squad-summary">
        <div className="stat-card">
          <span className="stat-label">Starting XI xP</span>
          <span className="stat-value"><AnimatedNumber value={data.starting_xp} /></span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Formation</span>
          <span className="stat-value">{formation}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Budget Used</span>
          <span className="stat-value">{formatCost(data.total_cost)}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">ITB</span>
          <span className="stat-value">{formatCost(data.budget_remaining)}</span>
        </div>
      </div>
      <PitchView squad={data.squad} />
    </div>
  )
}

function LiveGWView({ data, managerId, polling, setPolling, onFetch }) {
  const [signalFilter, setSignalFilter] = useState('auto')
  if (!managerId) return <div className="view live-view"><p className="no-manager-msg">Link your FPL account in the top-right menu to view live gameweek.</p></div>
  const starters = data?.squad?.filter(s => s.starting) || []
  const bench = data?.squad?.filter(s => !s.starting) || []

  const gk = starters.filter(p => p.element_type === 1)
  const def_ = starters.filter(p => p.element_type === 2)
  const mid = starters.filter(p => p.element_type === 3)
  const fwd = starters.filter(p => p.element_type === 4)

  const LivePlayerCard = ({ p }) => {
    const playing = p.live_stats.minutes > 0
    const finished = p.match_finished
    const delta = p.live_points - p.xp

    return (
      <div className={`pitch-player pos-bg-${p.position} ${finished ? '' : playing ? 'live-playing' : ''}`}>
        <div className="pitch-shirt">
          {p.is_captain && <span className="captain-badge">C</span>}
          {p.is_vice_captain && <span className="captain-badge vc">V</span>}
          {playing && !finished && <span className="live-pulse" />}
          <ShirtSVG color={p.team_color || SHIRT_COLORS[p.position] || '#666'} />
        </div>
        <div className="pitch-name">{p.web_name}</div>
        <div className="live-points-row">
          <span className="live-pts-badge">{p.effective_points}</span>
          <span className={`live-delta ${delta > 0 ? 'positive' : delta < 0 ? 'negative' : ''}`}>
            {delta > 0 ? '+' : ''}{delta.toFixed(1)}
          </span>
        </div>
        <div className="live-stats-mini">
          {p.live_stats.goals > 0 && <span title="Goals">G:{p.live_stats.goals}</span>}
          {p.live_stats.assists > 0 && <span title="Assists">A:{p.live_stats.assists}</span>}
          {p.live_stats.clean_sheet > 0 && <span title="Clean Sheet">CS</span>}
          {p.live_stats.bonus > 0 && <span title="Bonus" className="live-bonus">+{p.live_stats.bonus}</span>}
          {p.live_stats.yellow_cards > 0 && <span title="Yellow Card" style={{color: '#f59e0b'}}>YC</span>}
          {p.live_stats.red_cards > 0 && <span title="Red Card" style={{color: '#ef4444'}}>RC</span>}
        </div>
        <div className="live-fixture-info">
          {p.opponent} {p.is_home ? '(H)' : '(A)'}
          {p.match_score && <span className="live-score-mini"> {p.match_score}</span>}
        </div>
        {(() => {
          const sig = signalFilter === 'none' ? null : signalFilter === 'auto' ? p.signal : (p.signal === signalFilter ? p.signal : null)
          return sig && SIGNAL_LABELS[sig] ? <span className={`pitch-signal signal-${sig}`}>{SIGNAL_LABELS[sig]}</span> : null
        })()}
        {p.ownership != null && (
          <div className="pitch-eo">
            <span className={`pitch-own ${(p.effective_ownership || p.ownership) <= 10 ? 'own-low' : (p.effective_ownership || p.ownership) >= 50 ? 'own-high' : ''}`}
              title={p.effective_ownership ? `EO: ${p.effective_ownership}%` : `Owned: ${p.ownership}%`}>
              {p.effective_ownership ? `EO ${p.effective_ownership.toFixed(0)}%` : `${p.ownership.toFixed(0)}%`}
            </span>
            <span className={`pitch-diff ${p.differential_value >= 3 ? 'diff-high' : p.differential_value >= 1.5 ? 'diff-mid' : ''}`}>D:{p.differential_value.toFixed(1)}</span>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="view live-view">
      <div className="manager-input">
        <button onClick={() => { onFetch(); setPolling(true); }}>Refresh</button>
        {data && !data.error && (
          <label className="live-toggle">
            <input type="checkbox" checked={polling} onChange={e => setPolling(e.target.checked)} />
            <span>Auto-refresh {polling ? '(60s)' : 'off'}</span>
          </label>
        )}
      </div>

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data && !data.error && (
        <>
          <div className="live-header">
            <div className="squad-summary">
              <div className="stat-card">
                <span className="stat-label">{data.team_name}</span>
                <span className="stat-value stat-value-sm">{data.manager_name}</span>
              </div>
              <div className="stat-card live-total-card">
                <span className="stat-label">GW{data.gameweek} Live</span>
                <span className="stat-value live-total"><AnimatedNumber value={data.total_live_points} decimals={0} /></span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Pre-match xP</span>
                <span className="stat-value"><AnimatedNumber value={data.total_xp} /></span>
              </div>
              <div className="stat-card">
                <span className="stat-label">Bench Pts</span>
                <span className="stat-value"><AnimatedNumber value={data.bench_points} decimals={0} /></span>
              </div>
              {data.overall_rank && (
                <div className="stat-card">
                  <span className="stat-label">Overall Rank</span>
                  <span className="stat-value stat-value-sm">{formatRank(data.overall_rank)}</span>
                </div>
              )}
              {data.gw_rank && (
                <div className="stat-card">
                  <span className="stat-label">GW Rank</span>
                  <span className="stat-value stat-value-sm">{formatRank(data.gw_rank)}</span>
                </div>
              )}
              {data.total_points && (
                <div className="stat-card">
                  <span className="stat-label">Total Pts</span>
                  <span className="stat-value">{data.total_points}</span>
                </div>
              )}
              <div className="stat-card">
                <span className="stat-label">Status</span>
                <span className={`stat-value stat-value-sm live-status ${data.is_live ? 'is-live' : ''}`}>
                  {data.is_live ? '● LIVE' : data.all_finished ? 'Finished' : 'Upcoming'}
                </span>
              </div>
            </div>
          </div>

          <SignalSelect value={signalFilter} onChange={setSignalFilter} />
          <div className="pitch">
            <div className="pitch-field">
              <div className="pitch-row">{fwd.map(p => <LivePlayerCard key={p.player_id} p={p} />)}</div>
              <div className="pitch-row">{mid.map(p => <LivePlayerCard key={p.player_id} p={p} />)}</div>
              <div className="pitch-row">{def_.map(p => <LivePlayerCard key={p.player_id} p={p} />)}</div>
              <div className="pitch-row">{gk.map(p => <LivePlayerCard key={p.player_id} p={p} />)}</div>
            </div>
          </div>

          <div className="live-bench">
            <h3>Bench</h3>
            <div className="live-bench-row">
              {bench.map(p => (
                <div key={p.player_id} className="live-bench-player">
                  <span className={`pos pos-${p.position}`}>{p.position}</span>
                  <span className="name">{p.web_name}</span>
                  <span className="live-bench-opp">{p.opponent} {p.is_home ? '(H)' : '(A)'}</span>
                  <span className="live-pts-badge small">{p.live_points}</span>
                  <span className="live-bench-xp">xP {p.xp.toFixed(1)}</span>
                </div>
              ))}
            </div>
          </div>

          {data.auto_subs.length > 0 && (
            <div className="live-autosubs">
              <h3>Potential Auto-Subs</h3>
              {data.auto_subs.map((s, i) => (
                <div key={i} className="change-item change-start">
                  <span className="change-type">Sub</span>
                  <span className="change-player">{s.out} → {s.in}</span>
                  <span className="change-reason">+{s.in_points} pts</span>
                </div>
              ))}
            </div>
          )}
        </>
      )}
    </div>
  )
}


function TransferEnrBadges({ t, side = 'in' }) {
  const risk = side === 'in' ? t.in_risk_score : t.out_risk_score
  const flags = side === 'out' ? t.out_risk_flags : null
  const price = side === 'in' ? t.in_price_direction : null
  const sp = side === 'in' ? t.in_set_pieces : null
  const conf = side === 'in' ? t.in_price_confidence : null
  return (
    <span className="enr-inline">
      {risk > 0 && <span className={`enr-badge enr-risk ${risk >= 30 ? 'enr-high' : 'enr-med'}`} title={flags?.join(', ') || `Risk: ${risk}`}>!</span>}
      {price === 'rising' && <span className="enr-badge enr-rise" title={`Rising (${conf})`}>&uarr;</span>}
      {price === 'falling' && <span className="enr-badge enr-fall" title={`Falling (${conf})`}>&darr;</span>}
      {sp?.length > 0 && <span className="enr-badge enr-sp" title={sp.join(', ')}>SP</span>}
    </span>
  )
}

function PickTeamView({ data, managerId, freeTransfers, setFreeTransfers, onFetch }) {
  const [signalFilter, setSignalFilter] = useState('auto')
  const [chip, setChip] = useState('none')
  const [manualTransfers, setManualTransfers] = useState([])
  const [showTransferForm, setShowTransferForm] = useState(false)
  const [selectedOut, setSelectedOut] = useState(null)
  const [searchQuery, setSearchQuery] = useState('')
  const [searchResults, setSearchResults] = useState([])
  const [searching, setSearching] = useState(false)
  const searchTimeout = useRef(null)

  useEffect(() => {
    if (!managerId) return
    fetch(`${API}/analytics/manual-transfers/${managerId}`)
      .then(r => r.json())
      .then(d => setManualTransfers(d.transfers || []))
      .catch(() => {})
  }, [managerId])

  const addManualTransfer = async (outId, inId) => {
    try {
      const r = await fetch(`${API}/analytics/manual-transfers/${managerId}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ out_id: outId, in_id: inId }),
      })
      const d = await r.json()
      setManualTransfers(d.transfers || [])
      setShowTransferForm(false)
      setSelectedOut(null)
      setSearchQuery('')
      setSearchResults([])
      onFetch()
    } catch (e) { console.error(e) }
  }

  const removeManualTransfer = async (outId, inId) => {
    try {
      await fetch(`${API}/analytics/manual-transfers/${managerId}/${outId}/${inId}`, { method: 'DELETE' })
      setManualTransfers(prev => prev.filter(t => !(t.out === outId && t.in === inId)))
      onFetch()
    } catch (e) { console.error(e) }
  }

  const clearAllManual = async () => {
    try {
      await fetch(`${API}/analytics/manual-transfers/${managerId}`, { method: 'DELETE' })
      setManualTransfers([])
      onFetch()
    } catch (e) { console.error(e) }
  }

  const handleSearch = (q) => {
    setSearchQuery(q)
    if (searchTimeout.current) clearTimeout(searchTimeout.current)
    if (q.length < 2) { setSearchResults([]); return }
    setSearching(true)
    searchTimeout.current = setTimeout(async () => {
      try {
        const r = await fetch(`${API}/analytics/player-search?q=${encodeURIComponent(q)}`)
        const results = await r.json()
        const squadIds = new Set((data?.squad || []).map(s => s.player_id))
        setSearchResults(results.filter(p => !squadIds.has(p.id)))
      } catch { setSearchResults([]) }
      setSearching(false)
    }, 300)
  }

  const chipMath = useMemo(() => {
    const squad = data?.squad || []
    if (!squad.length) return null
    const xi = squad.filter(s => s.recommended_starting)
    const bench = squad.filter(s => !s.recommended_starting)
    const cap = squad.find(s => s.recommended_captain)
    const xiSum = xi.reduce((a, s) => a + s.xp, 0)
    const benchSum = bench.reduce((a, s) => a + s.xp, 0)
    const capXp = cap ? cap.xp : 0
    // Projected GW points WITH captain doubling (unlike data.starting_xp, which is the
    // raw XI sum). TC = captain counts ×3; BB = all 4 bench players also score.
    const none = xiSum + capXp
    return {
      cap: cap?.web_name,
      benchSum,
      totals: { none, tc: none + capXp, bb: none + benchSum },
      deltas: { none: 0, tc: capXp, bb: benchSum },
    }
  }, [data])

  if (!managerId) return <div className="view myteam-view"><p className="no-manager-msg">Link your FPL account in the top-right menu to use Pick Team.</p></div>
  return (
    <div className="view myteam-view">
      <div className="manager-input">
        <label className="ft-input">
          <span>Free Transfers</span>
          <select value={freeTransfers} onChange={e => setFreeTransfers(Number(e.target.value))}>
            {[0,1,2,3,4,5].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <button onClick={onFetch}>Refresh</button>
      </div>

      {/* Manual Transfers */}
      <div className="manual-transfers-section">
        <div className="manual-transfers-header">
          <h3>Manual Transfers</h3>
          <div className="manual-transfers-actions">
            {manualTransfers.length > 0 && (
              <button className="btn-sm btn-danger" onClick={clearAllManual}>Clear All</button>
            )}
            <button className="btn-sm btn-primary" onClick={() => { setShowTransferForm(!showTransferForm); setSelectedOut(null); setSearchQuery(''); setSearchResults([]) }}>
              <Plus size={14} strokeWidth={2} /> Add Transfer
            </button>
          </div>
        </div>
        <p className="manual-transfers-hint">Record transfers you've made on FPL that haven't hit the API yet (pre-deadline).</p>

        {manualTransfers.length > 0 && (
          <div className="manual-transfers-list">
            {manualTransfers.map((t, i) => {
              const outPlayer = data?.squad?.find(s => s.player_id === t.out)
              const inPlayer = data?.squad?.find(s => s.player_id === t.in)
              return (
                <div key={i} className="manual-transfer-item">
                  <span className="mt-out">{outPlayer?.web_name || `#${t.out}`}</span>
                  <ArrowLeftRight size={14} strokeWidth={1.5} />
                  <span className="mt-in">{inPlayer?.web_name || `#${t.in}`}</span>
                  <button className="mt-remove" onClick={() => removeManualTransfer(t.out, t.in)} title="Remove">
                    <X size={14} strokeWidth={2} />
                  </button>
                </div>
              )
            })}
          </div>
        )}

        {showTransferForm && (
          <div className="manual-transfer-form">
            <div className="mt-step">
              <label>Player Out (from your squad)</label>
              <div className="mt-squad-grid">
                {(data?.squad || []).map(s => (
                  <button
                    key={s.player_id}
                    className={`mt-player-chip ${selectedOut === s.player_id ? 'selected' : ''}`}
                    onClick={() => setSelectedOut(s.player_id)}
                  >
                    <span className={`pos-dot pos-${s.position}`} />
                    {s.web_name}
                    <span className="mt-chip-meta">{s.team}</span>
                  </button>
                ))}
              </div>
            </div>
            {selectedOut && (
              <div className="mt-step">
                <label>Player In (search)</label>
                <div className="mt-search-box">
                  <Search size={14} strokeWidth={1.5} />
                  <input
                    type="text"
                    placeholder="Search player name..."
                    value={searchQuery}
                    onChange={e => handleSearch(e.target.value)}
                    autoFocus
                  />
                  {searching && <span className="mt-spinner" />}
                </div>
                {searchResults.length > 0 && (
                  <div className="mt-search-results">
                    {searchResults.map(p => (
                      <button
                        key={p.id}
                        className="mt-search-result"
                        onClick={() => addManualTransfer(selectedOut, p.id)}
                      >
                        <span className={`pos pos-${p.position}`}>{p.position}</span>
                        <span className="mt-result-name">{p.web_name}</span>
                        <span className="mt-result-meta">{p.team} · {formatCost(p.cost)} · {p.total_points}pts</span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}
          </div>
        )}
      </div>

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data && !data.error && (
        <>
          <div className="squad-summary">
            <div className="stat-card">
              <span className="stat-label">Manager</span>
              <span className="stat-value stat-value-sm">{data.manager_name}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">GW {data.gameweek}{data.is_live ? ' (Next)' : ''}</span>
              <span className="stat-value">{data.starting_xp.toFixed(1)} xP</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Captain</span>
              <span className="stat-value stat-value-sm">{data.captain}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Vice</span>
              <span className="stat-value stat-value-sm">{data.vice_captain}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">ITB</span>
              <span className="stat-value">{formatCost(data.bank)}</span>
            </div>
          </div>

          {chipMath && (
            <div className="chip-panel">
              <div className="chip-panel-head">
                <h3>Chip Usage</h3>
                <div className="prob-toggle">
                  <button className={chip === 'none' ? 'active' : ''} onClick={() => setChip('none')}>No Chip</button>
                  <button className={chip === 'tc' ? 'active' : ''} onClick={() => setChip('tc')}>Triple Captain</button>
                  <button className={chip === 'bb' ? 'active' : ''} onClick={() => setChip('bb')}>Bench Boost</button>
                </div>
              </div>
              <div className="chip-projection">
                <div className="chip-proj-main">
                  <span className="chip-proj-val">{chipMath.totals[chip].toFixed(1)}</span>
                  <span className="chip-proj-lbl">projected GW points{chip !== 'none' && <span className="chip-delta"> +{chipMath.deltas[chip].toFixed(1)}</span>}</span>
                </div>
                <div className="chip-proj-note">
                  {chip === 'none' && 'Captain counts double. Switch a chip to see its point impact on your current squad.'}
                  {chip === 'tc' && `${chipMath.cap} scores ×3 instead of ×2 — adds their ${chipMath.deltas.tc.toFixed(1)} xP again.`}
                  {chip === 'bb' && `All 4 bench players score — adds ${chipMath.benchSum.toFixed(1)} bench xP.`}
                </div>
              </div>
            </div>
          )}

          {data.changes.length > 0 && (
            <div className="pick-changes">
              <h3>Suggested Changes</h3>
              {data.changes.map((c, i) => (
                <div key={i} className={`change-item change-${c.type}`}>
                  <span className="change-type">{c.type === 'captain' ? 'Captain' : c.type === 'start' ? 'Start' : 'Bench'}</span>
                  <span className="change-player">{c.player}</span>
                  <span className="change-reason">{c.reason}</span>
                </div>
              ))}
            </div>
          )}

          <h3>Recommended XI</h3>
          <SignalSelect value={signalFilter} onChange={setSignalFilter} />
          <PitchView squad={data.squad.filter(s => s.recommended_starting).map(s => ({
            ...s, is_captain: s.recommended_captain, is_vice_captain: s.recommended_vice, starting: true
          }))} showCaptain={true} signalFilter={signalFilter} />

          <h3>Bench {chip === 'bb' && <span className="chip-bench-active">active — Bench Boost</span>}</h3>
          <table className={`data-table ${chip === 'bb' ? 'bench-boosted' : ''}`}>
            <thead>
              <tr><th>#</th><th>Player</th><th>Pos</th><th>Team</th><th>xP</th><th>Flags</th></tr>
            </thead>
            <tbody>
              {data.squad.filter(s => !s.recommended_starting).map((s, i) => (
                <tr key={s.player_id} className={chip === 'bb' ? 'bench-row-active' : ''}>
                  <td>{i + 1}</td>
                  <td className="name">{s.web_name}</td>
                  <td><span className={`pos pos-${s.position}`}>{s.position}</span></td>
                  <td>{s.team}</td>
                  <td>{s.xp.toFixed(2)}</td>
                  <td className="enr-cell">
                    {s.risk_score > 0 && <span className={`enr-badge enr-risk ${s.risk_score >= 30 ? 'enr-high' : 'enr-med'}`} title={s.risk_flags?.join(', ')}>!</span>}
                    {s.price_direction === 'rising' && <span className="enr-badge enr-rise">&uarr;</span>}
                    {s.price_direction === 'falling' && <span className="enr-badge enr-fall">&darr;</span>}
                    {s.set_pieces?.length > 0 && <span className="enr-badge enr-sp">SP</span>}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>

          {data.transfers?.length > 0 && (
            <>
              <h3>Recommended Transfers ({data.free_transfers} FT{data.free_transfers !== 1 ? 's' : ''})</h3>
              <div className="transfer-package">
                {data.transfers.map((t, i) => (
                  <div key={i} className="transfer-swap">
                    <div className="transfer-out">
                      <span className="transfer-direction">OUT</span>
                      <span className="transfer-player-name">{t.out_name} <TransferEnrBadges t={t} side="out" /></span>
                      <span className="transfer-player-meta">{t.out_team} · {t.out_xp} xP</span>
                    </div>
                    <ArrowLeftRight size={14} strokeWidth={1.5} className="transfer-arrow" />
                    <div className="transfer-in">
                      <span className="transfer-direction">IN</span>
                      <span className="transfer-player-name">{t.in_name} <TransferEnrBadges t={t} side="in" /></span>
                      <span className="transfer-player-meta">{t.in_team} · {t.in_xp} xP · {formatCost(t.in_cost)}</span>
                    </div>
                    <div className="transfer-uplift-col">
                      <span className={`transfer-net ${t.net_uplift > 0 ? 'positive' : 'negative'}`}>
                        {t.net_uplift > 0 ? '+' : ''}{t.net_uplift.toFixed(1)} xP
                      </span>
                      {t.is_free ? <span className="transfer-free-badge">Free</span> : <span className="transfer-hit-badge">-4 hit</span>}
                    </div>
                  </div>
                ))}
                <div className="transfer-package-total">
                  <span>Total: {data.total_uplift > 0 ? '+' : ''}{data.total_uplift?.toFixed(1)} xP</span>
                  {data.total_hit > 0 && <span className="transfer-hit-badge">-{data.total_hit} hits</span>}
                </div>
              </div>
            </>
          )}
        </>
      )}
    </div>
  )
}


function MyTeamView({ data, managerId, onFetch }) {
  const [signalFilter, setSignalFilter] = useState('auto')
  if (!managerId) return <div className="view myteam-view"><p className="no-manager-msg">Link your FPL account in the top-right menu to view your team.</p></div>
  return (
    <div className="view myteam-view">

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data && !data.error && (
        <>
          <div className="squad-summary">
            <div className="stat-card">
              <span className="stat-label">Manager</span>
              <span className="stat-value stat-value-sm">{data.manager_name}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Team</span>
              <span className="stat-value stat-value-sm">{data.team_name}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Overall Rank</span>
              <span className="stat-value">{formatRank(data.overall_rank)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Total Points</span>
              <span className="stat-value">{data.overall_points ?? '-'}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">GW {data.gameweek}{data.active_chip ? ` (${data.active_chip.toUpperCase()})` : ''} xP</span>
              <span className="stat-value">{data.starting_xp.toFixed(1)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Team Value</span>
              <span className="stat-value">{formatCost(data.total_value)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">ITB</span>
              <span className="stat-value">{formatCost(data.bank)}</span>
            </div>
          </div>
          <SignalSelect value={signalFilter} onChange={setSignalFilter} />
          <PitchView squad={data.squad} showCaptain={true} signalFilter={signalFilter} />
        </>
      )}
    </div>
  )
}

function CaptaincyView({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('captain_value')
  const [selectedPlayer, setSelectedPlayer] = useState(null)
  const [search, setSearch] = useState('')

  const filtered = useMemo(() => {
    if (!search) return data
    const q = search.toLowerCase()
    return data.filter(p => p.web_name.toLowerCase().includes(q) || p.team?.toLowerCase().includes(q))
  }, [data, search])

  const rows = sorted(filtered)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="—" title="Loading captaincy picks" message="Computing haul probabilities and captain values..." />

  const capCsvCols = [
    { label: 'Player', get: p => p.web_name },
    { label: 'Pos', get: p => p.position },
    { label: 'Team', get: p => p.team },
    { label: 'Own%', get: p => (p.ownership || 0).toFixed(1) },
    { label: 'xP', get: p => p.xp.toFixed(2) },
    { label: 'Capt Value', get: p => p.captain_value.toFixed(2) },
    { label: 'P(Haul)', get: p => (p.p_haul * 100).toFixed(1) },
  ]

  return (
    <div>
      <p className="captaincy-explainer">
        Captain Value = 2×xP + 3×P(haul) + 1.5×(1 − ownership%). Diff Val = xP × (1 − own%). High diff = rank-moving potential.
      </p>
      <div className="view-toolbar">
        <SearchInput value={search} onChange={setSearch} />
        <button className="toolbar-btn" onClick={() => exportCSV(rows, capCsvCols, 'fpl-captaincy.csv')}>
          Export CSV
        </button>
      </div>
      <div className="table-scroll">
        <table className="data-table sticky-header">
          <thead>
            <tr>
              <th>#</th>
              <S label="Player" field="web_name" />
              <S label="Pos" field="position" />
              <S label="Team" field="team" />
              <S label="Opp" field="opponent" />
              <S label="Own%" field="ownership" />
              <S label="xP" field="xp" />
              <S label="Diff Val" field="differential_value" />
              <S label="2×xP" field="captain_xp" />
              <S label="Capt Diff" field="captain_diff" />
              <S label="P(Haul)" field="p_haul" />
              <S label="Capt Value" field="captain_value" />
            </tr>
          </thead>
          <tbody>
            {rows.map((p, i) => (
              <tr key={p.player_id} className={i < 3 ? 'top-pick' : ''}>
                <td>{i + 1}</td>
                <td className="player-name clickable" onClick={() => setSelectedPlayer(p)}>{p.web_name}</td>
                <td>{p.position}</td>
                <td>{p.team}</td>
                <td>{p.opponent}{p.opponent ? (p.is_home ? ' (H)' : ' (A)') : ''}</td>
                <td className={p.ownership >= 50 ? 'own-high' : p.ownership <= 10 ? 'own-low' : ''}>
                  {(p.ownership || 0).toFixed(1)}%
                </td>
                <td>{p.xp.toFixed(2)}</td>
                <td className={p.differential_value >= 3 ? 'diff-high' : p.differential_value >= 1.5 ? 'diff-mid' : ''}>{(p.differential_value || 0).toFixed(2)}</td>
                <td>{p.captain_xp.toFixed(2)}</td>
                <td className={p.captain_diff >= 5 ? 'diff-high' : p.captain_diff >= 2.5 ? 'diff-mid' : ''}>{(p.captain_diff || 0).toFixed(2)}</td>
                <td className={p.p_haul >= 0.25 ? 'haul-high' : p.p_haul >= 0.15 ? 'haul-mid' : ''}>
                  {(p.p_haul * 100).toFixed(1)}%
                </td>
                <td className="captain-value">{p.captain_value.toFixed(2)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {selectedPlayer && <PlayerDetailModal player={selectedPlayer} onClose={() => setSelectedPlayer(null)} allPlayers={data} />}
    </div>
  )
}


function TransfersView({ data, managerId, freeTransfers, setFreeTransfers, onFetch }) {
  if (!managerId) return <div className="view transfers-view"><p className="no-manager-msg">Link your FPL account in the top-right menu to find transfers.</p></div>
  return (
    <div className="view transfers-view">
      <div className="manager-input">
        <label className="ft-input">
          <span>Free Transfers</span>
          <select value={freeTransfers} onChange={e => setFreeTransfers(Number(e.target.value))}>
            {[0,1,2,3,4,5].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <button onClick={onFetch}>Find Transfers</button>
      </div>

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data && !data.error && data.suggestions && (
        <>
          <div className="squad-summary">
            <div className="stat-card">
              <span className="stat-label">GW</span>
              <span className="stat-value">{data.gameweek}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">ITB</span>
              <span className="stat-value">{formatCost(data.bank)}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Free Transfers</span>
              <span className="stat-value">{data.free_transfers}</span>
            </div>
          </div>

          {data.package?.length > 0 && (
            <>
              <h3>Recommended Moves ({data.free_transfers} FT{data.free_transfers !== 1 ? 's' : ''})</h3>
              <div className="transfer-package">
                {data.package.map((t, i) => (
                  <div key={i} className="transfer-swap">
                    <div className="transfer-out">
                      <span className="transfer-direction">OUT</span>
                      <span className="transfer-player-name">{t.out_name} <TransferEnrBadges t={t} side="out" /></span>
                      <span className="transfer-player-meta">{t.out_team} · {t.out_xp} xP</span>
                    </div>
                    <ArrowLeftRight size={14} strokeWidth={1.5} className="transfer-arrow" />
                    <div className="transfer-in">
                      <span className="transfer-direction">IN</span>
                      <span className="transfer-player-name">{t.in_name} <TransferEnrBadges t={t} side="in" /></span>
                      <span className="transfer-player-meta">{t.in_team} · {t.in_xp} xP · {formatCost(t.in_cost)}</span>
                    </div>
                    <div className="transfer-uplift-col">
                      <span className={`transfer-net ${t.net_uplift > 0 ? 'positive' : 'negative'}`}>
                        {t.net_uplift > 0 ? '+' : ''}{t.net_uplift.toFixed(1)} xP
                      </span>
                      {t.is_free ? <span className="transfer-free-badge">Free</span> : <span className="transfer-hit-badge">-4 hit</span>}
                    </div>
                  </div>
                ))}
                <div className="transfer-package-total">
                  <span>Total: {data.package_uplift > 0 ? '+' : ''}{data.package_uplift?.toFixed(1)} xP</span>
                  {data.package_hit > 0 && <span className="transfer-hit-badge">-{data.package_hit} hits</span>}
                </div>
              </div>
            </>
          )}

          <h3>All Options</h3>
          <table className="data-table transfers-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Out</th>
                <th>Team</th>
                <th>xP</th>
                <th>Cost</th>
                <th></th>
                <th>In</th>
                <th>Team</th>
                <th>xP</th>
                <th>Cost</th>
                <th>Flags</th>
                <th>xP Uplift</th>
                <th>Hit</th>
                <th>Net</th>
              </tr>
            </thead>
            <tbody>
              {data.suggestions.map((s, i) => (
                <tr key={i} className={s.net_uplift > 0 ? 'positive-row' : ''}>
                  <td>{i + 1}</td>
                  <td className="name out-player">{s.out_name}</td>
                  <td>{s.out_team}</td>
                  <td>{s.out_xp.toFixed(1)}</td>
                  <td>{formatCost(s.out_cost)}</td>
                  <td className="arrow-cell">&rarr;</td>
                  <td className="name in-player">{s.in_name}</td>
                  <td>{s.in_team}</td>
                  <td className="xp">{s.in_xp.toFixed(1)}</td>
                  <td>{formatCost(s.in_cost)}</td>
                  <td className="enr-cell"><TransferEnrBadges t={s} side="in" /></td>
                  <td className={s.xp_uplift > 0 ? 'positive' : 'negative'}>
                    {s.xp_uplift > 0 ? '+' : ''}{s.xp_uplift.toFixed(1)}
                  </td>
                  <td className={s.hit_cost > 0 ? 'negative' : ''}>{s.hit_cost > 0 ? `-${s.hit_cost}` : 'Free'}</td>
                  <td className={`xp ${s.net_uplift > 0 ? 'positive' : 'negative'}`}>
                    {s.net_uplift > 0 ? '+' : ''}{s.net_uplift.toFixed(1)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}

function PlannerView({ data, managerId, freeTransfers, setFreeTransfers, horizon, setHorizon, onFetch }) {
  if (!managerId) return <div className="view transfers-view"><p className="no-manager-msg">Link your FPL account in the top-right menu to plan transfers.</p></div>
  return (
    <div className="view transfers-view">
      <div className="manager-input">
        <label className="ft-input">
          <span>Free Transfers</span>
          <select value={freeTransfers} onChange={e => setFreeTransfers(Number(e.target.value))}>
            {[0,1,2,3,4,5].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <label className="ft-input">
          <span>Horizon (GWs)</span>
          <select value={horizon} onChange={e => setHorizon(Number(e.target.value))}>
            {[1,2,3,4,5,6,7,8,9,10].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <button onClick={onFetch}>Plan Transfers</button>
      </div>

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data?.suggestions && (
        <>
          {data.package?.length > 0 && (
            <>
              <h3>Recommended Moves ({data.free_transfers} FT{data.free_transfers !== 1 ? 's' : ''}, {data.horizon} GW horizon)</h3>
              <div className="transfer-package">
                {data.package.map((t, i) => (
                  <div key={i} className="transfer-swap">
                    <div className="transfer-out">
                      <span className="transfer-direction">OUT</span>
                      <span className="transfer-player-name">{t.out_name}</span>
                      <span className="transfer-player-meta">{t.out_team} · {t.out_xp} xP/{data.horizon}GW</span>
                    </div>
                    <ArrowLeftRight size={14} strokeWidth={1.5} className="transfer-arrow" />
                    <div className="transfer-in">
                      <span className="transfer-direction">IN</span>
                      <span className="transfer-player-name">{t.in_name}</span>
                      <span className="transfer-player-meta">{t.in_team} · {t.in_xp} xP/{data.horizon}GW · {formatCost(t.in_cost)}</span>
                    </div>
                    <div className="transfer-uplift-col">
                      <span className={`transfer-net ${t.net_uplift > 0 ? 'positive' : 'negative'}`}>
                        {t.net_uplift > 0 ? '+' : ''}{t.net_uplift.toFixed(1)} xP
                      </span>
                      {t.is_free ? <span className="transfer-free-badge">Free</span> : <span className="transfer-hit-badge">-4 hit</span>}
                    </div>
                  </div>
                ))}
                <div className="transfer-package-total">
                  <span>Total: {data.package_uplift > 0 ? '+' : ''}{data.package_uplift?.toFixed(1)} xP over {data.horizon} GWs</span>
                  {data.package_hit > 0 && <span className="transfer-hit-badge">-{data.package_hit} hits</span>}
                </div>
              </div>
            </>
          )}

          <h3>All Options</h3>
          <p style={{ color: 'var(--text-muted)', fontSize: 13, marginBottom: 8 }}>
            Cumulative xP uplift over next {data.horizon} GWs. Considers future opponents, not just next week.
          </p>
          <table className="data-table transfers-table">
            <thead>
              <tr>
                <th>#</th>
                <th>Out</th>
                <th></th>
                <th>In</th>
                <th>Out {data.horizon}GW xP</th>
                <th>In {data.horizon}GW xP</th>
                <th>Uplift</th>
                <th>Hit</th>
                <th>Net</th>
                <th>Fixtures</th>
              </tr>
            </thead>
            <tbody>
              {data.suggestions.map((s, i) => (
                <tr key={i} className={s.net_uplift > 0 ? 'positive-row' : ''}>
                  <td>{i + 1}</td>
                  <td className="out-player">{s.out_name} ({s.out_team})</td>
                  <td className="arrow-cell">→</td>
                  <td className="in-player">{s.in_name} ({s.in_team})</td>
                  <td>{s.out_horizon_xp.toFixed(1)}</td>
                  <td>{s.in_horizon_xp.toFixed(1)}</td>
                  <td style={{ color: s.horizon_uplift > 0 ? 'var(--green)' : 'var(--red)' }}>
                    {s.horizon_uplift > 0 ? '+' : ''}{s.horizon_uplift.toFixed(1)}
                  </td>
                  <td>{s.hit_cost > 0 ? `-${s.hit_cost}` : 'Free'}</td>
                  <td style={{ fontWeight: 'bold', color: s.net_uplift > 0 ? 'var(--green)' : 'var(--red)' }}>
                    {s.net_uplift > 0 ? '+' : ''}{s.net_uplift.toFixed(1)}
                  </td>
                  <td className="fixture-sparkline">
                    {(s.in_fixtures || []).map((f, fi) => (
                      <span key={fi} className={`spark-gw ${f.is_home ? 'spark-home' : 'spark-away'}`}
                        title={`GW${f.event}: ${f.opponent} ${f.is_home ? '(H)' : '(A)'} — ${f.xp.toFixed(1)} xP`}>
                        {f.xp.toFixed(1)}
                      </span>
                    ))}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </>
      )}
    </div>
  )
}


const CHIP_ICON_MAP = {
  triple_captain: Crown,
  bench_boost: ClipboardList,
  free_hit: Bolt,
  wildcard_1: Shuffle,
  wildcard_2: Shuffle,
}

function MiniPitch({ xi, bench, captain, showBench = false }) {
  if (!xi || xi.length === 0) return null
  const byPos = { GK: [], DEF: [], MID: [], FWD: [] }
  xi.forEach(p => { if (byPos[p.pos]) byPos[p.pos].push(p) })

  const PlayerPill = ({ p, isBench }) => (
    <div className={`mp-player ${p.is_captain ? 'mp-captain' : ''} ${isBench ? 'mp-bench' : ''}`}>
      <span className="mp-name">
        {p.name}
        {p.is_captain && <span className="mp-c">C</span>}
        {p.is_vice && <span className="mp-v">V</span>}
      </span>
      <span className="mp-xp">{p.xp}</span>
      {p.has_dgw && <span className="mp-dgw">DGW</span>}
    </div>
  )

  return (
    <div className="mini-pitch">
      {['GK', 'DEF', 'MID', 'FWD'].map(pos => (
        <div key={pos} className="mp-row">
          {byPos[pos].map(p => <PlayerPill key={p.id} p={p} />)}
        </div>
      ))}
      {showBench && bench && bench.length > 0 && (
        <div className="mp-bench-row">
          <span className="mp-bench-label">Bench</span>
          <div className="mp-bench-players">
            {bench.map(p => <PlayerPill key={p.id} p={p} isBench />)}
          </div>
        </div>
      )}
    </div>
  )
}

function NecessityMeter({ value, label }) {
  const color = value >= 70 ? 'var(--green)' : value >= 40 ? 'var(--accent)' : 'var(--text-muted)'
  const urgencyLabel = value >= 70 ? 'Play now' : value >= 40 ? 'Soon' : 'Wait'
  return (
    <div className="necessity-meter">
      {label && <span className="necessity-label">{label}</span>}
      <div className="necessity-track">
        <div className="necessity-fill" style={{ width: `${value}%`, background: color }} />
        <div className="necessity-markers">
          <span className="necessity-marker" style={{ left: '40%' }} />
          <span className="necessity-marker" style={{ left: '70%' }} />
        </div>
      </div>
      <div className="necessity-footer">
        <span className="necessity-score" style={{ color }}>{value}</span>
        <span className="necessity-urgency" style={{ color }}>{urgencyLabel}</span>
      </div>
    </div>
  )
}

function DecisionFlow({ factors }) {
  if (!factors?.length) return null
  return (
    <div className="decision-flow">
      {factors.map((f, i) => (
        <div key={i} className="df-step">
          <div className={`df-dot ${f.passed ? 'df-dot-yes' : 'df-dot-no'}`} />
          {i < factors.length - 1 && <div className="df-line" />}
          <div className="df-content">
            <span className="df-check">{f.check}</span>
            <span className={`df-result ${f.passed ? 'df-result-yes' : 'df-result-no'}`}>{f.result}</span>
          </div>
        </div>
      ))}
    </div>
  )
}

function ChipMath({ chip, math }) {
  if (!math) return null
  const tw = math.this_week || {}
  const bw = math.best_week || {}
  const hasBoth = tw.gw && bw.gw

  if (chip === 'triple_captain') {
    return (
      <div className="chip-math">
        {tw.gw && (
          <div className="cm-row">
            <span className="cm-label">GW{tw.gw} {tw.has_dgw ? '(DGW)' : ''}</span>
            <span className="cm-detail">{tw.captain} — {tw.captain_xp} xP captain</span>
            <span className="cm-value">TC value: <strong>{tw.tc_value} xP</strong></span>
          </div>
        )}
        {bw.gw && (
          <div className="cm-row cm-row-best">
            <span className="cm-label">GW{bw.gw} {bw.has_dgw ? '(DGW)' : ''}</span>
            <span className="cm-detail">{bw.captain} — {bw.captain_xp} xP captain</span>
            <span className="cm-value">TC value: <strong>{bw.tc_value} xP</strong></span>
          </div>
        )}
        {hasBoth && (
          <div className="cm-delta">
            Waiting gains <strong>{(bw.tc_value - tw.tc_value).toFixed(1)} xP</strong>
          </div>
        )}
      </div>
    )
  }
  if (chip === 'bench_boost') {
    return (
      <div className="chip-math">
        {tw.gw && (
          <div className="cm-row">
            <span className="cm-label">GW{tw.gw}</span>
            <span className="cm-detail">Bench: {tw.bench_xp} xP ({tw.bench_dgw} doubling)</span>
            <span className="cm-value">BB value: <strong>{tw.bench_xp} xP</strong></span>
          </div>
        )}
        {bw.gw && (
          <div className="cm-row cm-row-best">
            <span className="cm-label">GW{bw.gw}</span>
            <span className="cm-detail">Bench: {bw.bench_xp} xP ({bw.bench_dgw} doubling)</span>
            <span className="cm-value">BB value: <strong>{bw.bench_xp} xP</strong></span>
          </div>
        )}
        {hasBoth && (
          <div className="cm-delta">
            Waiting gains <strong>{(bw.bench_xp - tw.bench_xp).toFixed(1)} xP</strong>
          </div>
        )}
      </div>
    )
  }
  if (chip === 'free_hit') {
    return (
      <div className="chip-math">
        {tw.gw && (
          <div className="cm-row">
            <span className="cm-label">GW{tw.gw}</span>
            <span className="cm-detail">Your XI: {tw.current_xi_xp} xP → FH XI: {tw.fh_xi_xp} xP ({tw.squad_blanks} blanking)</span>
            <span className="cm-value">FH uplift: <strong>+{tw.uplift} xP</strong></span>
          </div>
        )}
        {bw.gw && (
          <div className="cm-row cm-row-best">
            <span className="cm-label">GW{bw.gw}</span>
            <span className="cm-detail">Your XI: {bw.current_xi_xp} xP → FH XI: {bw.fh_xi_xp} xP ({bw.squad_blanks} blanking)</span>
            <span className="cm-value">FH uplift: <strong>+{bw.uplift} xP</strong></span>
          </div>
        )}
        {hasBoth && (
          <div className="cm-delta">
            Waiting gains <strong>{(bw.uplift - tw.uplift).toFixed(1)} xP</strong> uplift
          </div>
        )}
      </div>
    )
  }
  return null
}

function ChipStrategyView({ data, managerId, onFetch }) {
  const [expandedChip, setExpandedChip] = useState(null)
  const [expandedSection, setExpandedSection] = useState({})
  const [expandedEnabler, setExpandedEnabler] = useState(null)

  if (!managerId) return <div className="view"><p className="no-manager-msg">Link your FPL account in the top-right menu to view chip strategy.</p></div>
  if (!data) return <div className="view"><p className="no-manager-msg">Loading chip strategy...</p></div>
  if (data.error) return <div className="view"><div className="error-msg">{data.error}</div></div>

  const ChipIcon = ({ chip, size = 16 }) => {
    const Icon = CHIP_ICON_MAP[chip] || Target
    return <Icon size={size} strokeWidth={1.5} />
  }

  const toggleSection = (chipKey, section) => {
    const key = `${chipKey}-${section}`
    setExpandedSection(prev => ({ ...prev, [key]: !prev[key] }))
  }
  const isSectionOpen = (chipKey, section) => expandedSection[`${chipKey}-${section}`]

  return (
    <div className="view chips-view">
      <div className="manager-input">
        <button onClick={onFetch}>Refresh</button>
      </div>

      {/* This Week — the first thing a player wants to know */}
      {data.this_week && (
        <div className={`chip-this-week ${data.this_week.action === 'play' ? 'chip-this-week-play' : ''}`}>
          <div className="chip-this-week-gw">GW{data.current_gw}</div>
          {data.this_week.action === 'play' ? (
            <div className="chip-this-week-content">
              <span className="chip-this-week-action">
                <ChipIcon chip={data.this_week.chip} size={18} />
                Play {data.this_week.label}
              </span>
              <span className="chip-this-week-reason">{data.this_week.reason}</span>
            </div>
          ) : (
            <div className="chip-this-week-content">
              <span className="chip-this-week-action">No chip this week</span>
              <span className="chip-this-week-reason">{data.this_week.reason}</span>
            </div>
          )}
        </div>
      )}

      {/* Chips used + reset info */}
      {data.chips_used?.length > 0 && (
        <div className="chips-used-section">
          <div className="chips-used-row">
            {data.chips_used.map((c, i) => (
              <span key={i} className="chip-used-badge">
                {c.name} <span className="chip-gw">GW{c.event}</span>
              </span>
            ))}
          </div>
          {data.first_half && data.second_half_resets?.length > 0 && (
            <div className="chip-reset-note">
              <Shuffle size={14} strokeWidth={1.5} />
              <span>Resets at GW{data.reset_gw}: {data.second_half_resets.join(', ')} available again</span>
            </div>
          )}
        </div>
      )}

      {/* DGW/BGW status */}
      {!data.has_dgw_scheduled && !data.has_bgw_scheduled && (
        <div className="chip-dgw-status">
          <CalendarDays size={16} strokeWidth={1.5} />
          <span>No DGWs or BGWs scheduled yet — typically announced Feb-April</span>
        </div>
      )}
      {data.dgw_gameweeks?.length > 0 && (
        <div className="chip-dgw-status chip-dgw-status-active">
          <CalendarDays size={16} strokeWidth={1.5} />
          <span>DGWs confirmed: {data.dgw_gameweeks.map(g => `GW${g}`).join(', ')}</span>
        </div>
      )}
      {data.bgw_gameweeks?.length > 0 && (
        <div className="chip-dgw-status chip-bgw-status-active">
          <CalendarDays size={16} strokeWidth={1.5} />
          <span>BGWs confirmed: {data.bgw_gameweeks.map(g => `GW${g}`).join(', ')}</span>
        </div>
      )}

      {/* Per-chip learnable cards */}
      {data.chips?.length > 0 && (
        <div className="chip-learnable-cards">
          {data.chips.map(c => (
            <div key={c.chip} className={`chip-learn-card chip-learn-${c.verdict}`}>
              <div className="clc-header">
                <div className="clc-title-row">
                  <ChipIcon chip={c.chip} size={20} />
                  <span className="clc-name">{c.label}</span>
                  <span className={`chip-verdict chip-verdict-${c.verdict}`}>{c.verdict}</span>
                </div>
                <div className="clc-reason">{c.reason}</div>
              </div>

              <NecessityMeter value={c.necessity} />

              {/* Expandable: Learn */}
              {c.explainer && (
                <div className="clc-section">
                  <button className="clc-section-btn" onClick={() => toggleSection(c.chip, 'learn')}>
                    {isSectionOpen(c.chip, 'learn') ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                    Learn
                  </button>
                  {isSectionOpen(c.chip, 'learn') && (
                    <div className="clc-explainer">
                      <div className="clc-exp-row"><span className="clc-exp-label">What it does</span><span>{c.explainer.what}</span></div>
                      <div className="clc-exp-row"><span className="clc-exp-label">Best use</span><span>{c.explainer.when_best}</span></div>
                      <div className="clc-exp-row clc-exp-warn"><span className="clc-exp-label">Common mistake</span><span>{c.explainer.common_mistake}</span></div>
                      <div className="clc-exp-row"><span className="clc-exp-label">Edge case</span><span>{c.explainer.edge_case}</span></div>
                    </div>
                  )}
                </div>
              )}

              {/* Expandable: Why this verdict */}
              {c.decision_factors?.length > 0 && (
                <div className="clc-section">
                  <button className="clc-section-btn" onClick={() => toggleSection(c.chip, 'why')}>
                    {isSectionOpen(c.chip, 'why') ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                    Why this verdict
                  </button>
                  {isSectionOpen(c.chip, 'why') && (
                    <DecisionFlow factors={c.decision_factors} />
                  )}
                </div>
              )}

              {/* Expandable: The math */}
              {c.math && (
                <div className="clc-section">
                  <button className="clc-section-btn" onClick={() => toggleSection(c.chip, 'math')}>
                    {isSectionOpen(c.chip, 'math') ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                    The numbers
                  </button>
                  {isSectionOpen(c.chip, 'math') && (
                    <ChipMath chip={c.chip} math={c.math} />
                  )}
                </div>
              )}

              {/* Show squad for play verdict */}
              {c.verdict === 'play' && c.next_gw?.xi && (
                <div className="clc-section">
                  <button className="clc-section-btn" onClick={() => toggleSection(c.chip, 'squad')}>
                    {isSectionOpen(c.chip, 'squad') ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                    Your squad this week
                  </button>
                  {isSectionOpen(c.chip, 'squad') && (
                    <MiniPitch xi={c.next_gw.xi} bench={c.next_gw.bench} captain={c.next_gw.captain} showBench={c.chip === 'bench_boost'} />
                  )}
                </div>
              )}
            </div>
          ))}
        </div>
      )}

      {/* Wildcard as enabler */}
      {data.wildcard && (
        <div className={`chip-learn-card chip-learn-wc chip-learn-${data.wildcard.urgency === 'high' ? 'use_before' : 'hold'}`}>
          <div className="clc-header">
            <div className="clc-title-row">
              <ChipIcon chip={data.wildcard.chip} size={20} />
              <span className="clc-name">{data.wildcard.label}</span>
              <span className={`wc-urgency wc-urgency-${data.wildcard.urgency}`}>
                {data.wildcard.urgency} urgency
              </span>
            </div>
            <div className="clc-reason">{data.wildcard.transfers_needed} transfers to optimal squad</div>
          </div>

          <NecessityMeter value={data.wildcard.necessity} />

          {/* Learn */}
          {data.wildcard.explainer && (
            <div className="clc-section">
              <button className="clc-section-btn" onClick={() => toggleSection('wc', 'learn')}>
                {isSectionOpen('wc', 'learn') ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                Learn
              </button>
              {isSectionOpen('wc', 'learn') && (
                <div className="clc-explainer">
                  <div className="clc-exp-row"><span className="clc-exp-label">What it does</span><span>{data.wildcard.explainer.what}</span></div>
                  <div className="clc-exp-row"><span className="clc-exp-label">Best use</span><span>{data.wildcard.explainer.when_best}</span></div>
                  <div className="clc-exp-row clc-exp-warn"><span className="clc-exp-label">Common mistake</span><span>{data.wildcard.explainer.common_mistake}</span></div>
                  <div className="clc-exp-row"><span className="clc-exp-label">Edge case</span><span>{data.wildcard.explainer.edge_case}</span></div>
                </div>
              )}
            </div>
          )}

          {/* What WC unlocks */}
          {data.wildcard.enables?.length > 0 && (
            <div className="clc-section">
              <button className="clc-section-btn" onClick={() => toggleSection('wc', 'enables')}>
                {isSectionOpen('wc', 'enables') ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                What wildcard unlocks
              </button>
              {isSectionOpen('wc', 'enables') && (
                <div className="wc-enables">
                  {data.wildcard.enables.map((e, idx) => {
                    const isExp = expandedEnabler === idx
                    return (
                      <div key={idx} className="wc-enable-row">
                        <div className="wc-enable-header" onClick={() => setExpandedEnabler(isExp ? null : idx)}>
                          <Link2 size={14} strokeWidth={1.5} />
                          <span className="wc-enable-chip">{e.target_label} GW{e.target_gw}</span>
                          <span className="wc-enable-compare">
                            {e.without_wc} → {e.with_wc} xP
                          </span>
                          <span className="wc-enable-uplift" style={{ color: e.uplift > 0 ? 'var(--green)' : 'var(--text-muted)' }}>
                            +{e.uplift} xP
                          </span>
                          {e.xi && (isExp ? <ChevronUp size={14} strokeWidth={1.5} /> : <ChevronDown size={14} strokeWidth={1.5} />)}
                        </div>
                        {isExp && e.xi && (
                          <MiniPitch xi={e.xi} bench={e.bench} captain={e.captain} showBench />
                        )}
                      </div>
                    )
                  })}
                </div>
              )}
            </div>
          )}

          {/* Transfers in/out */}
          {data.wildcard.transfers_out?.length > 0 && (
            <div className="clc-section">
              <button className="clc-section-btn" onClick={() => setExpandedChip(expandedChip === 'wc-transfers' ? null : 'wc-transfers')}>
                {expandedChip === 'wc-transfers' ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
                {data.wildcard.transfers_needed} transfers needed
              </button>
              {expandedChip === 'wc-transfers' && (
                <div className="wc-transfer-lists">
                  <div className="wc-transfer-col">
                    <span className="wc-transfer-heading wc-transfer-out-heading">Sell</span>
                    {data.wildcard.transfers_out.map(t => (
                      <div key={t.id} className="wc-transfer-row wc-transfer-out">
                        <span className="wc-transfer-name">{t.name}</span>
                        <span className="wc-transfer-meta">{t.pos} · {t.team}</span>
                        <span className="wc-transfer-xp">{t.xp_next_5} xP</span>
                      </div>
                    ))}
                  </div>
                  <div className="wc-transfer-col">
                    <span className="wc-transfer-heading wc-transfer-in-heading">Buy</span>
                    {data.wildcard.transfers_in.map(t => (
                      <div key={t.id} className="wc-transfer-row wc-transfer-in">
                        <span className="wc-transfer-name">{t.name}</span>
                        <span className="wc-transfer-meta">{t.pos} · {t.team} · £{t.price}m</span>
                        <span className="wc-transfer-xp">{t.xp_next_5} xP</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          {/* Optimal squad */}
          <div className="clc-section">
            <button className="clc-section-btn" onClick={() => setExpandedChip(expandedChip === 'wc' ? null : 'wc')}>
              {expandedChip === 'wc' ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
              Optimal squad
            </button>
            {expandedChip === 'wc' && (
              <MiniPitch xi={data.wildcard.xi} bench={data.wildcard.bench} captain={data.wildcard.captain} showBench />
            )}
          </div>
        </div>
      )}

      {/* Fixture schedule */}
      {data.schedule?.length > 0 && (
        <div className="chip-schedule-section">
          <button className="chip-expand-btn" onClick={() => setExpandedChip(expandedChip === 'schedule' ? null : 'schedule')}>
            {expandedChip === 'schedule' ? <ChevronUp size={14} strokeWidth={1.5} /> : <ChevronDown size={14} strokeWidth={1.5} />}
            {expandedChip === 'schedule' ? 'Hide fixture schedule' : 'Show fixture schedule'}
          </button>
          {expandedChip === 'schedule' && (
            <div className="chip-schedule">
              {data.schedule.map(s => (
                <div key={s.event} className={`sched-gw ${s.is_dgw ? 'sched-dgw' : ''} ${s.is_bgw ? 'sched-bgw' : ''}`}>
                  <span className="sched-num">GW{s.event}</span>
                  {s.teams_dgw > 0 && <span className="sched-tag sched-tag-dgw">{s.teams_dgw} DGW</span>}
                  {s.teams_blank > 0 && <span className="sched-tag sched-tag-blank">{s.teams_blank} blank</span>}
                  {s.squad_dgw > 0 && <span className="sched-squad-note">{s.squad_dgw} in your squad</span>}
                  {s.squad_blank > 0 && <span className="sched-squad-note sched-squad-warn">{s.squad_blank} blanking</span>}
                </div>
              ))}
            </div>
          )}
        </div>
      )}
    </div>
  )
}


function ProbabilitiesView({ data }) {
  const [view, setView] = useState('cs')
  if (data?.error) return <div className="card">{data.error}</div>

  const events = data.events || []
  const csData = data.clean_sheets || []
  const goalData = data.goal_scorers || []

  const probBar = (val) => {
    const pct = Math.round(val * 100)
    const color = pct >= 30 ? 'var(--green)' : pct >= 15 ? 'var(--accent)' : 'var(--text-muted)'
    return (
      <div className="prob-bar-wrap">
        <div className="prob-bar-fill" style={{ width: `${pct}%`, background: color }} />
        <span className="prob-bar-label">{pct}%</span>
      </div>
    )
  }

  return (
    <div className="view probabilities-view">
      <div className="prob-toggle">
        <button className={view === 'cs' ? 'active' : ''} onClick={() => setView('cs')}>Clean Sheets</button>
        <button className={view === 'goals' ? 'active' : ''} onClick={() => setView('goals')}>Goal Scorers</button>
      </div>

      {view === 'cs' && (
        <>
          <p className="view-subtitle">Average CS probability across each team's DEF/GK per fixture</p>
          {events.map(ev => {
            const evData = csData.filter(c => c.event === ev)
            if (!evData.length) return null
            return (
              <div key={ev} className="prob-gw-section">
                <h3>GW {ev}</h3>
                <table className="data-table">
                  <thead>
                    <tr><th>Team</th><th>Opponent</th><th>H/A</th><th>CS Probability</th></tr>
                  </thead>
                  <tbody>
                    {evData.map((c, i) => (
                      <tr key={i}>
                        <td className="name">{c.team}</td>
                        <td>{c.opponent}</td>
                        <td>{c.is_home ? 'H' : 'A'}</td>
                        <td>{probBar(c.cs_probability)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          })}
        </>
      )}

      {view === 'goals' && (
        <>
          <p className="view-subtitle">P(at least 1 goal) per fixture — Poisson approximation from expected goals</p>
          {events.map(ev => {
            const evData = goalData.filter(g => g.event === ev).slice(0, 20)
            if (!evData.length) return null
            return (
              <div key={ev} className="prob-gw-section">
                <h3>GW {ev}</h3>
                <table className="data-table">
                  <thead>
                    <tr><th>Player</th><th>Team</th><th>Opp</th><th>Pos</th><th>xG</th><th>P(Goal)</th></tr>
                  </thead>
                  <tbody>
                    {evData.map((g, i) => (
                      <tr key={i}>
                        <td className="name">{g.web_name}</td>
                        <td>{g.team}</td>
                        <td>{g.opponent} {g.is_home ? '(H)' : '(A)'}</td>
                        <td><span className={`pos pos-${g.pos}`}>{g.pos}</span></td>
                        <td>{g.expected_goals.toFixed(2)}</td>
                        <td>{probBar(g.goal_probability)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )
          })}
        </>
      )}
    </div>
  )
}

function AccuracyView({ data }) {
  const [showWhy, setShowWhy] = useState(false)
  if (data?.error) return <div className="card">{data.error}</div>
  const fdrColor = (rmse, baseline) => rmse < baseline ? 'var(--green)' : 'var(--red)'
  const ident = data.identification
  const pct = (v) => v == null ? '—' : `${(v * 100).toFixed(1)}%`

  return (
    <div className="accuracy-view">
      {data.walk_forward && (
        <div className="acc-method-note">
          <span className="acc-method-badge">walk-forward</span>
          <span>
            Each gameweek is predicted by models trained only on earlier gameweeks.
            Population: <strong>{data.population}</strong> · {data.total_predictions?.toLocaleString()} rows
            {data.dropped_no_baseline ? ` · ${data.dropped_no_baseline.toLocaleString()} rows excluded (no baseline history)` : ''}
          </span>
        </div>
      )}

      <div className="stat-row">
        <div className="stat-card">
          <span className="stat-label">Model RMSE</span>
          <span className="stat-value">{data.overall_rmse}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Baseline RMSE</span>
          <span className="stat-value">{data.baseline_rmse}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Improvement</span>
          <span className="stat-value" style={{ color: data.improvement_pct > 0 ? 'var(--green)' : 'var(--red)' }}>
            {data.improvement_pct > 0 ? '+' : ''}{data.improvement_pct}%
          </span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Predictions</span>
          <span className="stat-value">{data.total_predictions?.toLocaleString()}</span>
        </div>
      </div>

      {/* Identification — the metric that actually matters for rank */}
      {ident?.model && (
        <div className="card">
          <h3>Identification — can it pick the returns?</h3>
          <p className="view-subtitle">
            Haul = 5+ points. Base rate this season is {pct(ident.haul_base_rate)},
            so that is what picking at random gets you.
          </p>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr><th>Metric</th><th>Model</th><th>Baseline</th><th>Random</th></tr>
              </thead>
              <tbody>
                <tr>
                  <td>Rank correlation</td>
                  <td style={{ color: 'var(--green)' }}>{ident.model.spearman?.toFixed(3)}</td>
                  <td>{ident.baseline.spearman?.toFixed(3)}</td>
                  <td className="meta">0.000</td>
                </tr>
                {Object.keys(ident.model.precision_at || {})
                  .sort((a, b) => Number(a) - Number(b))
                  .map(n => {
                    const m = ident.model.precision_at[n]
                    const b = ident.baseline.precision_at?.[n]
                    return (
                      <tr key={`p${n}`}>
                        <td>Haul rate in top {n}</td>
                        <td style={{ color: m > b ? 'var(--green)' : 'var(--red)' }}>{pct(m)}</td>
                        <td>{pct(b)}</td>
                        <td className="meta">{pct(ident.haul_base_rate)}</td>
                      </tr>
                    )
                  })}
                {Object.keys(ident.model.mean_actual_at || {})
                  .sort((a, b) => Number(a) - Number(b))
                  .map(n => {
                    const m = ident.model.mean_actual_at[n]
                    const b = ident.baseline.mean_actual_at?.[n]
                    return (
                      <tr key={`m${n}`}>
                        <td>Avg points, top {n}</td>
                        <td style={{ color: m > b ? 'var(--green)' : 'var(--red)' }}>{m?.toFixed(2)}</td>
                        <td>{b?.toFixed(2)}</td>
                        <td className="meta">—</td>
                      </tr>
                    )
                  })}
              </tbody>
            </table>
          </div>

          <button className="chip-expand-btn" onClick={() => setShowWhy(!showWhy)}>
            {showWhy ? <ChevronUp size={13} strokeWidth={1.5} /> : <ChevronDown size={13} strokeWidth={1.5} />}
            Why these metrics and not hauler RMSE
          </button>
          {showWhy && (
            <div className="clc-explainer">
              <div className="clc-exp-row">
                <span className="clc-exp-label">The trap</span>
                <span>
                  The hauler row in the bucket table below says the model is worse than the
                  baseline. That reading is misleading. A model that predicts the true average
                  minimises RMSE by definition — and then scores badly on any bucket you select
                  by its outcome, because you have deliberately kept only the surprises.
                </span>
              </div>
              <div className="clc-exp-row">
                <span className="clc-exp-label">Why the baseline "wins" it</span>
                <span>
                  A last-5 average is noisy. It sometimes guesses high, so it occasionally lands
                  near a haul. That is variance, not skill, and you can only copy it by making
                  your own predictions wilder — which costs accuracy everywhere else.
                </span>
              </div>
              <div className="clc-exp-row">
                <span className="clc-exp-label">What to read instead</span>
                <span>
                  Identifying haulers is a ranking problem. Rank correlation asks whether the
                  ordering is right; haul rate in the top N asks the practical question — if I
                  captain your best pick, how often does it return? Those can improve without
                  any loss elsewhere.
                </span>
              </div>
            </div>
          )}
        </div>
      )}

      {/* Calibration */}
      {data.calibration?.length > 0 && (
        <div className="card">
          <h3>Calibration — is xP honest at face value?</h3>
          <p className="view-subtitle">
            Rows are grouped by predicted xP. If 5 xP means 5 points, the gap column sits near
            zero. A negative gap means the model promised more than it delivered.
          </p>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead>
                <tr><th>xP range</th><th>Rows</th><th>Predicted</th><th>Actual</th><th>Gap</th><th>Haul rate</th></tr>
              </thead>
              <tbody>
                {data.calibration.map((b, i) => (
                  <tr key={i}>
                    <td>{b.pred_lo.toFixed(1)} – {b.pred_hi.toFixed(1)}</td>
                    <td className="meta">{b.n}</td>
                    <td>{b.mean_pred.toFixed(2)}</td>
                    <td>{b.mean_actual.toFixed(2)}</td>
                    <td style={{ color: Math.abs(b.gap) < 0.25 ? 'var(--green)' : Math.abs(b.gap) < 0.6 ? 'var(--accent)' : 'var(--red)' }}>
                      {b.gap > 0 ? '+' : ''}{b.gap.toFixed(2)}
                    </td>
                    <td className="meta">{pct(b.haul_rate)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="card">
        <h3>Per Gameweek</h3>
        <div className="data-table-wrap">
          <table className="data-table">
            <thead><tr><th>GW</th><th>Model RMSE</th><th>Baseline</th><th>Better?</th><th>Players</th></tr></thead>
            <tbody>
              {data.by_gw?.map(gw => (
                <tr key={gw.event}>
                  <td>{gw.event}</td>
                  <td style={{ color: fdrColor(gw.rmse, gw.baseline_rmse) }}>{gw.rmse}</td>
                  <td>{gw.baseline_rmse}</td>
                  <td style={{ color: gw.rmse < gw.baseline_rmse ? 'var(--green)' : 'var(--red)' }}>
                    {gw.rmse < gw.baseline_rmse ? 'Yes' : 'No'}
                  </td>
                  <td>{gw.n_players}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="accuracy-grid">
        <div className="card">
          <h3>By Position</h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead><tr><th>Pos</th><th>RMSE</th><th>N</th></tr></thead>
              <tbody>
                {Object.entries(data.by_position || {}).map(([pos, d]) => (
                  <tr key={pos}><td>{pos}</td><td>{d.rmse}</td><td>{d.n}</td></tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="card">
          <h3>By Return Bucket</h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead><tr><th>Bucket</th><th>Model</th><th>Baseline</th><th>N</th></tr></thead>
              <tbody>
                {Object.entries(data.by_bucket || {}).map(([b, d]) => (
                  <tr key={b}>
                    <td style={{ textTransform: 'capitalize' }}>{b}</td>
                    <td style={{ color: fdrColor(d.model_rmse, d.baseline_rmse) }}>{d.model_rmse}</td>
                    <td>{d.baseline_rmse}</td>
                    <td>{d.n}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>

      {data.recent_calls && (
        <div className="accuracy-grid">
          <div className="card">
            <h3>Biggest Misses (GW{data.recent_calls.event})</h3>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead><tr><th>Player</th><th>Pred</th><th>Actual</th><th>Miss</th></tr></thead>
                <tbody>
                  {data.recent_calls.biggest_misses?.map((c, i) => (
                    <tr key={i}>
                      <td>{c.player} <span className="meta">{c.pos} · {c.team}</span></td>
                      <td>{c.predicted}</td>
                      <td>{c.actual}</td>
                      <td style={{ color: 'var(--red)' }}>{c.diff}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          <div className="card">
            <h3>Best Calls (GW{data.recent_calls.event})</h3>
            <div className="data-table-wrap">
              <table className="data-table">
                <thead><tr><th>Player</th><th>Pred</th><th>Actual</th><th>Diff</th></tr></thead>
                <tbody>
                  {data.recent_calls.best_calls?.map((c, i) => (
                    <tr key={i}>
                      <td>{c.player} <span className="meta">{c.pos} · {c.team}</span></td>
                      <td>{c.predicted}</td>
                      <td>{c.actual}</td>
                      <td style={{ color: 'var(--green)' }}>{c.diff}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </div>
      )}
    </div>
  )
}

function FixtureTickerView({ data }) {
  if (!data || data.length === 0) return <div className="card">No fixture ticker data</div>
  const items = Array.isArray(data) ? data : []
  const fdrClass = d => d <= 2 ? 'fdr-easy' : d >= 4 ? 'fdr-hard' : 'fdr-mid'
  return (
    <div className="ticker-view">
      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Player</th>
              <th>Team</th>
              <th>Pos</th>
              {items[0]?.fixtures?.map((_, i) => <th key={i}>GW{items[0].fixtures[i]?.event}</th>)}
              <th>Total xP</th>
              <th>Avg xP</th>
            </tr>
          </thead>
          <tbody>
            {items.map(p => (
              <tr key={p.player_id}>
                <td className="player-name-cell">{p.web_name}</td>
                <td>{p.team}</td>
                <td><span className={`pos-badge pos-${p.pos}`}>{p.pos}</span></td>
                {p.fixtures.map((f, i) => (
                  <td key={i} className={`ticker-cell ${fdrClass(f.difficulty)}`}>
                    <span className="ticker-opp">{f.is_home ? '' : '@'}{f.opponent}</span>
                    <span className="ticker-xp">{f.xp.toFixed(1)}</span>
                  </td>
                ))}
                <td className="ticker-total">{p.total_xp.toFixed(1)}</td>
                <td>{p.avg_xp.toFixed(1)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function PriceWatchView({ data }) {
  if (!data) return <div className="card">No price data</div>
  return (
    <div className="price-watch-view">
      <div className="price-watch-grid">
        <div className="card">
          <h3 style={{ color: 'var(--green)' }}>Likely Risers</h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead><tr><th>Player</th><th>Price</th><th>Own%</th><th>Net In</th><th>xP</th><th>Conf</th></tr></thead>
              <tbody>
                {data.risers?.map(p => (
                  <tr key={p.player_id}>
                    <td>{p.web_name} <span className="meta">{p.pos} · {p.team}</span></td>
                    <td>{p.price_display}</td>
                    <td>{p.ownership}%</td>
                    <td style={{ color: 'var(--green)' }}>+{p.net_transfers?.toLocaleString()}</td>
                    <td>{p.xp?.toFixed(1)}</td>
                    <td><span className={`conf-badge conf-${p.confidence}`}>{p.confidence}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
        <div className="card">
          <h3 style={{ color: 'var(--red)' }}>Likely Fallers</h3>
          <div className="data-table-wrap">
            <table className="data-table">
              <thead><tr><th>Player</th><th>Price</th><th>Own%</th><th>Net Out</th><th>xP</th><th>Conf</th></tr></thead>
              <tbody>
                {data.fallers?.map(p => (
                  <tr key={p.player_id}>
                    <td>{p.web_name} <span className="meta">{p.pos} · {p.team}</span></td>
                    <td>{p.price_display}</td>
                    <td>{p.ownership}%</td>
                    <td style={{ color: 'var(--red)' }}>{p.net_transfers?.toLocaleString()}</td>
                    <td>{p.xp?.toFixed(1)}</td>
                    <td><span className={`conf-badge conf-${p.confidence}`}>{p.confidence}</span></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  )
}

function SetPieceView({ data }) {
  if (!data || data.length === 0) return <div className="card">No set piece data</div>
  return (
    <div className="setpiece-view">
      <div className="data-table-wrap">
        <table className="data-table">
          <thead>
            <tr><th>Player</th><th>Team</th><th>Pos</th><th>Pens</th><th>Corners</th><th>FKs</th><th>xP</th><th>Own%</th></tr>
          </thead>
          <tbody>
            {data.map(p => (
              <tr key={p.player_id}>
                <td className="player-name-cell">{p.web_name}</td>
                <td>{p.team}</td>
                <td><span className={`pos-badge pos-${p.pos}`}>{p.pos}</span></td>
                <td>{p.penalties ? <span className="sp-yes">1st</span> : <span className="sp-no">-</span>}</td>
                <td>{p.corners ? <span className="sp-yes">Yes</span> : <span className="sp-no">-</span>}</td>
                <td>{p.free_kicks ? <span className="sp-yes">Yes</span> : <span className="sp-no">-</span>}</td>
                <td>{p.xp?.toFixed(2)}</td>
                <td>{p.ownership}%</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  )
}

function PlayerRiskView({ data, managerId, onFetch }) {
  if (!managerId) return <div className="card">Link your FPL account to see squad risk analysis</div>
  if (!data) return <div className="card"><button className="btn-primary" onClick={onFetch}>Load Squad Risk</button></div>
  if (data.length === 0) return <div className="card">No risk data available</div>
  return (
    <div className="risk-view">
      {data.map(p => (
        <div key={p.player_id} className={`risk-card risk-${p.risk_score >= 50 ? 'high' : p.risk_score >= 25 ? 'med' : 'low'}`}>
          <div className="risk-header">
            <span className="risk-player">{p.web_name}</span>
            <span className="risk-meta">{p.pos} · {p.team}</span>
            <span className="risk-score">{p.risk_score}</span>
          </div>
          <div className="risk-bars">
            <div className="risk-bar-fill" style={{ width: `${Math.min(p.risk_score, 100)}%` }} />
          </div>
          <div className="risk-details">
            {p.risks?.map((r, i) => (
              <div key={i} className={`risk-item risk-severity-${r.severity}`}>
                <span className="risk-type">{r.type.replace('_', ' ')}</span>
                <span className="risk-detail">{r.detail}</span>
              </div>
            ))}
          </div>
        </div>
      ))}
    </div>
  )
}

function RankMoverView({ data, managerId, onFetch }) {
  const [lens, setLens] = useState('chase')
  if (!managerId) return <div className="card">Link your FPL account to see rank-movement analysis</div>
  if (!data) return <div className="card"><button className="btn-primary" onClick={onFetch}>Load Rank Mover</button></div>
  if (data.error) return <div className="card">{data.error}</div>

  const board = [...(data.captain_board || [])].sort((a, b) =>
    lens === 'chase' ? b.chase - a.chase : b.protect - a.protect)
  const lensCaptain = lens === 'chase' ? data.chase_captain : data.protect_captain

  const mc = data.mc && !data.mc.error ? data.mc : null
  const mcBoard = mc ? [...(mc.captain_board || [])].sort((a, b) =>
    lens === 'chase' ? b.chase - a.chase : b.protect - a.protect) : []
  const mcLensCaptain = mc ? (lens === 'chase' ? mc.mc_chase_captain : mc.mc_protect_captain) : null
  const pct = v => `${(v * 100).toFixed(0)}%`

  const capCard = (label, name, sub, cls) => (
    <div className={`rm-cap-card ${cls}`}>
      <span className="rm-cap-label">{label}</span>
      <span className="rm-cap-name">{name || '—'}</span>
      <span className="rm-cap-sub">{sub}</span>
    </div>
  )

  return (
    <div className="view rank-mover-view">
      <div className="rm-header card">
        <div className="rm-stat"><span className="rm-stat-val">#{data.overall_rank?.toLocaleString()}</span><span className="rm-stat-lbl">Overall rank</span></div>
        <div className="rm-stat"><span className="rm-stat-val">{data.net_swing > 0 ? '+' : ''}{data.net_swing}</span><span className="rm-stat-lbl">Expected pts vs field (E[D])</span></div>
        <div className="rm-stat"><span className="rm-stat-val">±{data.rank_sigma}</span><span className="rm-stat-lbl">Rank volatility (σ)</span></div>
        <div className="rm-stat"><span className="rm-stat-val">{data.n_mine_loaded}/{data.n_elite_loaded}</span><span className="rm-stat-lbl">Teams sampled (mine/elite)</span></div>
      </div>
      <p className="view-subtitle">
        EO sampled from GW{data.eo_gw}; xP projects GW{data.xp_gw}. "Chasing" rank means taking
        differential variance (own what the field doesn't); "protecting" means tracking the template.
        EO only changes a decision through variance — the expected-value pick is always max xP.
      </p>

      <div className="rm-caps">
        {capCard('Expected-value captain', data.ev_captain, 'highest xP', 'rm-ev')}
        {capCard('Chase captain', data.chase_captain, 'best upside', 'rm-chase')}
        {capCard('Protect captain', data.protect_captain, 'best floor', 'rm-protect')}
      </div>

      <div className="rm-section-head">
        <h3>Captaincy board</h3>
        <div className="prob-toggle">
          <button className={lens === 'chase' ? 'active' : ''} onClick={() => setLens('chase')}>Chase</button>
          <button className={lens === 'protect' ? 'active' : ''} onClick={() => setLens('protect')}>Protect</button>
        </div>
      </div>
      <table className="data-table">
        <thead>
          <tr><th>Player</th><th>Pos</th><th>xP</th><th>σ</th><th>EO mine</th><th>EO elite</th><th>E[D]</th><th>Chase (μ+σ)</th><th>Protect (μ−σ)</th></tr>
        </thead>
        <tbody>
          {board.map(r => (
            <tr key={r.player_id} className={r.web_name === lensCaptain ? 'rm-row-pick' : ''}>
              <td className="name">{r.web_name}</td>
              <td><span className={`pos pos-${r.pos}`}>{r.pos}</span></td>
              <td>{r.xp.toFixed(2)}</td>
              <td className="rm-muted">{r.std.toFixed(1)}</td>
              <td>{r.eo_mine.toFixed(0)}%</td>
              <td className="rm-muted">{r.eo_elite.toFixed(0)}%</td>
              <td className="rm-muted">{r.mu_D.toFixed(1)}</td>
              <td className={lens === 'chase' ? 'rm-hot' : ''}>{r.chase.toFixed(2)}</td>
              <td className={lens === 'protect' ? 'rm-hot' : ''}>{r.protect.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>

      {mc && (
        <div className="rm-mc">
          <div className="rm-section-head">
            <h3>Monte Carlo rank distribution <span className="rm-sub">— {mc.n_draws.toLocaleString()} simulated gameweeks vs your {data.n_mine_loaded}-team bracket</span></h3>
          </div>
          <p className="view-subtitle">
            The analytic view above only knows the gap to the field <em>average</em>. This scores you against
            the {data.n_mine_loaded} real teams on every simulated outcome — using each player's full haul-tail
            shape — and reads off where you land. Captain picks are compared paired on identical draws, so
            P(beats current) is a true head-to-head.
          </p>
          <div className="rm-header card">
            <div className="rm-stat"><span className="rm-stat-val">{pct(mc.e_beat)}</span><span className="rm-stat-lbl">Field you beat (expected)</span></div>
            <div className="rm-stat"><span className="rm-stat-val">{pct(mc.chase)}</span><span className="rm-stat-lbl">Good week (p90)</span></div>
            <div className="rm-stat"><span className="rm-stat-val">{pct(mc.protect)}</span><span className="rm-stat-lbl">Bad-week floor (p10)</span></div>
          </div>
          <div className="rm-caps">
            {capCard('MC EV captain', mc.mc_ev_captain, 'best expected position', 'rm-ev')}
            {capCard('MC chase captain', mc.mc_chase_captain, 'best good-week upside', 'rm-chase')}
            {capCard('MC protect captain', mc.mc_protect_captain, 'best floor', 'rm-protect')}
          </div>
          <table className="data-table">
            <thead>
              <tr><th>Captain</th><th>Pos</th><th>xP</th><th>Beat field</th><th>Good (p90)</th><th>Floor (p10)</th><th>P(beats current)</th></tr>
            </thead>
            <tbody>
              {mcBoard.map(r => (
                <tr key={r.player_id} className={r.web_name === mcLensCaptain ? 'rm-row-pick' : ''}>
                  <td className="name">{r.web_name}</td>
                  <td><span className={`pos pos-${r.pos}`}>{r.pos}</span></td>
                  <td>{r.xp.toFixed(2)}</td>
                  <td>{(r.e_beat * 100).toFixed(1)}%</td>
                  <td className={lens === 'chase' ? 'rm-hot' : ''}>{pct(r.chase)}</td>
                  <td className={lens === 'protect' ? 'rm-hot' : ''}>{pct(r.protect)}</td>
                  <td className={r.p_improve > 0.5 ? 'rm-hot' : 'rm-muted'}>{pct(r.p_improve)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {data.mc && data.mc.error && (
        <p className="view-subtitle rm-muted">Monte Carlo unavailable: {data.mc.error}</p>
      )}

      <div className="rm-cols">
        <div className="rm-col">
          <h3>Chase targets <span className="rm-sub">— differentials to climb with</span></h3>
          <table className="data-table">
            <thead><tr><th>Player</th><th>Pos</th><th>xP</th><th>σ</th><th>EO</th><th>Chase gain</th></tr></thead>
            <tbody>
              {(data.chase_targets || []).map(r => (
                <tr key={r.player_id}>
                  <td className="name">{r.web_name}</td>
                  <td><span className={`pos pos-${r.pos}`}>{r.pos}</span></td>
                  <td>{r.xp.toFixed(2)}</td>
                  <td className="rm-muted">{r.std.toFixed(1)}</td>
                  <td>{r.eo_mine.toFixed(0)}%</td>
                  <td className="rm-hot">+{r.chase_gain.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <div className="rm-col">
          <h3>Protect gaps <span className="rm-sub">— template you don't own</span></h3>
          <table className="data-table">
            <thead><tr><th>Player</th><th>Pos</th><th>xP</th><th>EO mine</th><th>Rank bleed</th></tr></thead>
            <tbody>
              {(data.protect_gaps || []).map(r => (
                <tr key={r.player_id}>
                  <td className="name">{r.web_name}</td>
                  <td><span className={`pos pos-${r.pos}`}>{r.pos}</span></td>
                  <td>{r.xp.toFixed(2)}</td>
                  <td>{r.eo_mine.toFixed(0)}%</td>
                  <td className="rm-cold">{r.bleed.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  )
}

function AdvisorChat({ managerId }) {
  const [messages, setMessages] = useState([])   // {role:'user'|'assistant', content, tools?, error?}
  const [input, setInput] = useState('')
  const [busy, setBusy] = useState(false)
  const [meta, setMeta] = useState(null)          // {provider, model} from the last reply
  const scrollRef = useRef(null)

  const SUGGESTIONS = [
    'Who should I captain this week, and why?',
    'Should I make a transfer, or hold?',
    'Which midfielders under £7.0m have the best xP?',
    'Is my current lineup optimal?',
  ]

  useEffect(() => {
    if (scrollRef.current) scrollRef.current.scrollTop = scrollRef.current.scrollHeight
  }, [messages, busy])

  const send = async (text) => {
    const msg = (text ?? input).trim()
    if (!msg || busy) return
    setInput('')
    const history = messages
      .filter(m => !m.error)
      .map(m => ({ role: m.role, content: m.content }))
    const next = [...messages, { role: 'user', content: msg }]
    setMessages(next)
    setBusy(true)
    try {
      const r = await fetch(`${API}/advisor/chat`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ message: msg, history }),
      })
      const data = await r.json()
      if (data.provider) setMeta({ provider: data.provider, model: data.model })
      if (data.error) {
        setMessages(m => [...m, { role: 'assistant', content: data.error, error: true }])
      } else {
        setMessages(m => [...m, { role: 'assistant', content: data.reply || '(no answer)', tools: data.tool_calls || [] }])
      }
    } catch (e) {
      setMessages(m => [...m, { role: 'assistant', content: 'Could not reach the advisor. Is the backend running?', error: true }])
    } finally {
      setBusy(false)
    }
  }

  const onKey = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send() } }

  return (
    <div className="advisor">
      <div className="advisor-head">
        <div className="advisor-title"><Sparkles size={16} strokeWidth={1.5} /> AI Advisor</div>
        <div className="advisor-sub">
          {meta
            ? (meta.provider === 'groq'
                ? `Grounded in your xP model · ${meta.model} via Groq`
                : `Grounded in your xP model · local ${meta.model} (slow on CPU)`)
            : 'Grounded in your xP model · for the upcoming gameweek'}
        </div>
      </div>

      <div className="advisor-thread" ref={scrollRef}>
        {messages.length === 0 && (
          <div className="advisor-empty">
            <p>Ask about captaincy, transfers, your lineup, or any player. Every answer is grounded in the model's projections for the upcoming gameweek — it won't guess.</p>
            <div className="advisor-chips">
              {SUGGESTIONS.map(s => (
                <button key={s} className="advisor-chip" onClick={() => send(s)}>{s}</button>
              ))}
            </div>
          </div>
        )}
        {messages.map((m, i) => (
          <div key={i} className={`advisor-msg advisor-${m.role}${m.error ? ' advisor-err' : ''}`}>
            {m.tools && m.tools.length > 0 && (
              <div className="advisor-tools">
                {m.tools.map((t, j) => <span key={j} className="advisor-tool">⚙ {t.tool}</span>)}
              </div>
            )}
            <div className="advisor-bubble">{m.content}</div>
          </div>
        ))}
        {busy && (
          <div className="advisor-msg advisor-assistant">
            <div className="advisor-bubble advisor-thinking">Thinking… <span className="advisor-dots"><i></i><i></i><i></i></span></div>
          </div>
        )}
      </div>

      <div className="advisor-input">
        <textarea
          value={input}
          onChange={e => setInput(e.target.value)}
          onKeyDown={onKey}
          placeholder="Ask the advisor…  (Enter to send)"
          rows={1}
          disabled={busy}
        />
        <button className="advisor-send" onClick={() => send()} disabled={busy || !input.trim()} title="Send">
          <Send size={16} strokeWidth={1.75} />
        </button>
      </div>
    </div>
  )
}

export default App
