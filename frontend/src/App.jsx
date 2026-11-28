import { useState, useEffect, useMemo, useRef, useCallback, useLayoutEffect } from 'react'
import { ScatterChart, Scatter, XAxis, YAxis, CartesianGrid, Tooltip as RTooltip, ResponsiveContainer, BarChart, Bar, Cell, LineChart, Line } from 'recharts'
import './App.css'

const API = 'http://localhost:8002/api'
const POS_MAP = { 1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD' }
const POS_COLORS = { GK: '#f0a030', DEF: '#00d68f', MID: '#4dabf7', FWD: '#ff6b6b' }

const NAV_ICONS = {
  xp: '⟐', captaincy: '♛', squad: '⬡', form: '◎', risers: '↗',
  momentum: '⇡', live: '●', pickteam: '⊞', myteam: '♟', transfers: '⇄',
  planner: '◈', allfix: '◧', fixtures: '▦',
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

  return { sortKey, sortDir, toggle, sorted }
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

function EmptyState({ icon = '📊', title, message, action, onAction }) {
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

function PlayerDetailModal({ player, onClose, allPlayers }) {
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

  const barColors = ['#6c5ce7', '#4dabf7', '#00d68f', '#f0a030', '#ff6b6b', '#ffc048']

  return (
    <div className="modal-backdrop">
      <div className="player-detail-modal" ref={ref}>
        <button className="modal-close" onClick={onClose}>×</button>

        <div className="pd-header">
          <div className="pd-name-row">
            <span className={`pos pos-${player.position || POS_MAP[player.element_type]}`}>
              {player.position || POS_MAP[player.element_type]}
            </span>
            <h2>{player.web_name}</h2>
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
                <XAxis type="number" tick={{ fill: '#5c6478', fontSize: 11 }} axisLine={false} tickLine={false} />
                <YAxis type="category" dataKey="label" tick={{ fill: '#b4bcd0', fontSize: 12 }} axisLine={false} tickLine={false} width={50} />
                <Bar dataKey="value" radius={[0, 4, 4, 0]} barSize={20}>
                  {components.map((_, i) => (
                    <Cell key={i} fill={barColors[i % barColors.length]} />
                  ))}
                </Bar>
                <RTooltip
                  contentStyle={{ background: '#1a1e2a', border: '1px solid #1e2233', borderRadius: 8, color: '#e4e8f0', fontSize: 12 }}
                  formatter={(v) => [v.toFixed(2), 'Points']}
                />
              </BarChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </div>
  )
}

function App() {
  const [tab, setTab] = useState('xp')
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
  const [pickTeamData, setPickTeamData] = useState(null)
  const [captaincyData, setCaptaincyData] = useState([])
  const [liveData, setLiveData] = useState(null)
  const [livePolling, setLivePolling] = useState(false)
  const [freeTransfers, setFreeTransfers] = useState(1)
  const [plannerHorizon, setPlannerHorizon] = useState(5)
  const [managerId, setManagerId] = useState(localStorage.getItem('fpl_manager_id') || '')
  const [loading, setLoading] = useState(false)
  const [posFilter, setPosFilter] = useState('ALL')

  const [minOwnership, setMinOwnership] = useState(1.0)
  const [minStartRate, setMinStartRate] = useState(0.3)
  const [minAppearances, setMinAppearances] = useState(3)
  const { toasts, show: showToast } = useToast()

  const fetchData = async (endpoint, setter) => {
    setLoading(true)
    try {
      const r = await fetch(`${API}/analytics/${endpoint}`)
      const data = await r.json()
      setter(data)
      showToast(`${endpoint.replace(/-/g, ' ')} loaded`, 'success')
    } catch (e) {
      console.error(e)
      showToast('Failed to load data', 'error')
    }
    setLoading(false)
  }

  const fetchFiltered = async (endpoint, setter) => {
    setLoading(true)
    try {
      const params = new URLSearchParams({
        min_ownership: minOwnership,
        min_start_rate: minStartRate,
        min_appearances: minAppearances,
      })
      const r = await fetch(`${API}/analytics/${endpoint}?${params}`)
      const data = await r.json()
      setter(data)
    } catch (e) {
      console.error(e)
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
  }, [tab, minOwnership, minStartRate, minAppearances])

  const sections = [
    {
      title: 'Model',
      items: [
        { id: 'xp', label: 'Expected Points' },
        { id: 'captaincy', label: 'Captaincy' },
        { id: 'squad', label: 'Optimal Squad' },
      ],
    },
    {
      title: 'Signals',
      items: [
        { id: 'form', label: 'Form vs Luck' },
        { id: 'risers', label: 'Risers' },
        { id: 'momentum', label: 'Team Momentum' },
      ],
    },
    {
      title: 'My FPL',
      items: [
        { id: 'live', label: 'Live GW' },
        { id: 'pickteam', label: 'Pick Team' },
        { id: 'myteam', label: 'My Team' },
        { id: 'transfers', label: 'Transfers' },
        { id: 'planner', label: 'Transfer Planner' },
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
      <aside className={`sidebar ${sidebarOpen ? 'open' : 'collapsed'}`}>
        <div className="sidebar-header">
          <div className="sidebar-brand">
            <span className="brand-icon">⚡</span>
            {sidebarOpen && <span className="brand-text">FPL Analytics</span>}
          </div>
          <button className="sidebar-toggle" onClick={() => setSidebarOpen(o => !o)}>
            {sidebarOpen ? '◀' : '▶'}
          </button>
        </div>

        <nav className="sidebar-nav">
          {sections.map(section => (
            <div key={section.title} className="nav-section">
              {sidebarOpen && <div className="nav-section-title">{section.title}</div>}
              {section.items.map(item => (
                <button
                  key={item.id}
                  className={`nav-item ${tab === item.id ? 'active' : ''}`}
                  onClick={() => setTab(item.id)}
                  title={item.label}
                >
                  <span className="nav-icon">{NAV_ICONS[item.id] || '·'}</span>
                  {sidebarOpen && <span className="nav-label">{item.label}</span>}
                </button>
              ))}
            </div>
          ))}
        </nav>
      </aside>

      <div className="main-area">
        <header className="topbar">
          <div className="topbar-left">
            <button className="sidebar-toggle-mobile" onClick={() => setSidebarOpen(o => !o)}>☰</button>
            <h1 className="page-title">
              {sections.flatMap(s => s.items).find(i => i.id === tab)?.label}
            </h1>
            {currentSection && <span className="page-breadcrumb">{currentSection.title}</span>}
          </div>
        </header>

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
              setManagerId={setManagerId}
              polling={livePolling}
              setPolling={setLivePolling}
              onFetch={fetchLiveTeam}
            />
          )}
          {tab === 'pickteam' && (
            <PickTeamView
              data={pickTeamData}
              managerId={managerId}
              setManagerId={setManagerId}
              freeTransfers={freeTransfers}
              setFreeTransfers={setFreeTransfers}
              onFetch={fetchPickTeam}
            />
          )}
          {tab === 'myteam' && (
            <MyTeamView
              data={myTeamData}
              managerId={managerId}
              setManagerId={setManagerId}
              onFetch={fetchMyTeam}
            />
          )}
          {tab === 'transfers' && (
            <TransfersView
              data={transfersData}
              managerId={managerId}
              setManagerId={setManagerId}
              freeTransfers={freeTransfers}
              setFreeTransfers={setFreeTransfers}
              onFetch={fetchTransfers}
            />
          )}
          {tab === 'planner' && (
            <PlannerView
              data={plannerData}
              managerId={managerId}
              setManagerId={setManagerId}
              freeTransfers={freeTransfers}
              setFreeTransfers={setFreeTransfers}
              horizon={plannerHorizon}
              setHorizon={setPlannerHorizon}
              onFetch={fetchPlanner}
            />
          )}
        </main>
      </div>

      <nav className="mobile-bottom-nav">
        {[
          { id: 'xp', label: 'xP', icon: '⟐' },
          { id: 'captaincy', label: 'Captain', icon: '♛' },
          { id: 'live', label: 'Live', icon: '●' },
          { id: 'pickteam', label: 'Pick', icon: '⊞' },
          { id: 'transfers', label: 'Transfers', icon: '⇄' },
        ].map(item => (
          <button
            key={item.id}
            className={`bottom-nav-item ${tab === item.id ? 'active' : ''}`}
            onClick={() => setTab(item.id)}
          >
            <span className="bottom-nav-icon">{item.icon}</span>
            <span className="bottom-nav-label">{item.label}</span>
          </button>
        ))}
      </nav>

      <ToastContainer toasts={toasts} />
    </div>
  )
}

const FDR_BG = {
  1: '#375523', 2: '#01fc7a', 3: '#e7e7e7', 4: '#ff1751', 5: '#80072d',
}
const FDR_TEXT = {
  1: '#c8e6c9', 2: '#1a1d27', 3: '#1a1d27', 4: '#fff', 5: '#fca5a5',
}

function FdrCell({ fdr, label }) {
  return (
    <td className="fdr-cell" style={{
      background: FDR_BG[fdr] || FDR_BG[3],
      color: FDR_TEXT[fdr] || FDR_TEXT[3],
    }}>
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
            <span key={n} className="fdr-key-item" style={{ background: FDR_BG[n], color: FDR_TEXT[n] }}>{n}</span>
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
                    <span className="fixture-fdr" style={{ background: FDR_BG[f.fdr_home], color: FDR_TEXT[f.fdr_home] }}>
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
                    <span className="fixture-fdr" style={{ background: FDR_BG[f.fdr_away], color: FDR_TEXT[f.fdr_away] }}>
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

  // Build FDR grid: team -> [{event, opponent, home/away, fdr}]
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
    return evts.slice(0, 5)
  }, [fdr])

  const teamNames = useMemo(() =>
    Object.keys(teamFixtures).sort((a, b) => a.localeCompare(b)),
    [teamFixtures]
  )

  return (
    <div className="fixtures-view">
      <div className="fdr-key">
        <span className="fdr-key-label">FDR Key:</span>
        {[1,2,3,4,5].map(n => (
          <span key={n} className="fdr-key-item" style={{ background: FDR_BG[n], color: FDR_TEXT[n] }}>{n}</span>
        ))}
        <span className="fdr-key-desc">1=easy, 5=hard</span>
      </div>

      <h3>Fixture Difficulty — Next {allEvents.length} GWs</h3>
      <div className="fdr-grid-wrapper">
        <table className="fdr-grid">
          <thead>
            <tr>
              <th>Team</th>
              {allEvents.map(gw => <th key={gw}>GW{gw}</th>)}
            </tr>
          </thead>
          <tbody>
            {teamNames.map(name => {
              const tf = teamFixtures[name]
              return (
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
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>

      <h3>Team Rankings</h3>
      <table>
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

function PitchView({ squad, showCaptain = false }) {
  const starters = squad.filter(p => p.starting)
  const bench = squad.filter(p => !p.starting)

  const gk = starters.filter(p => p.element_type === 1)
  const def_ = starters.filter(p => p.element_type === 2)
  const mid = starters.filter(p => p.element_type === 3)
  const fwd = starters.filter(p => p.element_type === 4)

  const PlayerCard = ({ p }) => (
    <div className={`pitch-player pos-bg-${p.position || POS_MAP[p.element_type]}`}>
      <div className="pitch-shirt">
        {showCaptain && p.is_captain && <span className="captain-badge">C</span>}
        {showCaptain && p.is_vice_captain && <span className="captain-badge vc">V</span>}
      </div>
      <div className="pitch-name">{p.web_name}</div>
      <div className="pitch-info">
        <span className="pitch-xp">{p.xp.toFixed(1)}</span>
        <span className="pitch-cost">{formatCost(p.cost)}</span>
      </div>
      {p.ownership != null && (
        <div className="pitch-eo">
          <span className={`pitch-own ${p.ownership <= 10 ? 'own-low' : p.ownership >= 50 ? 'own-high' : ''}`}>{p.ownership.toFixed(0)}%</span>
          <span className={`pitch-diff ${p.differential_value >= 3 ? 'diff-high' : p.differential_value >= 1.5 ? 'diff-mid' : ''}`}>D:{p.differential_value.toFixed(1)}</span>
        </div>
      )}
    </div>
  )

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
          <CartesianGrid strokeDasharray="3 3" stroke="#1e2233" />
          <XAxis dataKey="ownership" name="Ownership" unit="%" tick={{ fill: '#5c6478', fontSize: 11 }} axisLine={{ stroke: '#1e2233' }} />
          <YAxis dataKey="xp" name="xP" tick={{ fill: '#5c6478', fontSize: 11 }} axisLine={{ stroke: '#1e2233' }} />
          <RTooltip
            contentStyle={{ background: '#1a1e2a', border: '1px solid #1e2233', borderRadius: 8, color: '#e4e8f0', fontSize: 12 }}
            formatter={(v, name) => [typeof v === 'number' ? v.toFixed(2) : v, name]}
            labelFormatter={() => ''}
            content={({ payload }) => {
              if (!payload?.length) return null
              const d = payload[0]?.payload
              if (!d) return null
              return (
                <div style={{ background: '#1a1e2a', border: '1px solid #1e2233', borderRadius: 8, padding: '8px 12px', color: '#e4e8f0', fontSize: 12 }}>
                  <div style={{ fontWeight: 600, marginBottom: 4 }}>{d.name}</div>
                  <div>xP: {d.xp.toFixed(2)} · Own: {d.ownership.toFixed(1)}%</div>
                  <div style={{ color: '#00d68f' }}>Diff: {d.diff.toFixed(2)}</div>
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

function XPTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('ownership')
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
    { label: 'Diff Val', get: p => p.differential_value.toFixed(2) },
    { label: 'Mins', get: p => p.breakdown.minutes.toFixed(1) },
    { label: 'Goals', get: p => p.breakdown.goals.toFixed(1) },
    { label: 'Assists', get: p => p.breakdown.assists.toFixed(1) },
  ]

  if (!data.length && !rows.length) return <EmptyState icon="📊" title="No xP data" message="Expected points will appear once the model runs for the current gameweek." />

  return (
    <>
      <div className="view-toolbar">
        <SearchInput value={search} onChange={setSearch} />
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

      {showChart && <DifferentialScatter data={filtered} />}

      <div className="table-scroll">
        <table className="sticky-header">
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

      {selectedPlayer && <PlayerDetailModal player={selectedPlayer} onClose={() => setSelectedPlayer(null)} />}
      {showCompare && comparePlayers.length >= 2 && <CompareModal players={comparePlayers} onClose={() => setShowCompare(false)} />}
    </>
  )
}

function FormTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('overperformance_p90')

  const filtered = data.filter(d => d.element_type !== 1)
  const rows = sorted(filtered).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="🎯" title="No form data" message="Adjust filters or wait for enough fixtures to calculate form vs luck." />

  const flagged = rows.filter(p => (p.value_signal || p.signal) === 'overperforming').slice(0, 3)

  return (
    <>
      {flagged.length > 0 && (
        <div className="alert-banner alert-warn">
          <span className="alert-icon">⚠</span>
          <span>Regression risk: {flagged.map(p => p.web_name).join(', ')} significantly overperforming xG — returns may decline.</span>
        </div>
      )}
      <div className="table-scroll">
        <table>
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
  const rows = sorted(data).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="📈" title="No risers data" message="Adjust filters or wait for enough gameweeks to detect rising players." />

  const hotRisers = rows.filter(p => p.signal === 'rising').slice(0, 3)

  return (
    <>
      {hotRisers.length > 0 && (
        <div className="alert-banner alert-info">
          <span className="alert-icon">🔥</span>
          <span>Rising: {hotRisers.map(p => p.web_name).join(', ')} — increasing minutes share and shot involvement.</span>
        </div>
      )}
      <div className="table-scroll">
        <table>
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
  const rows = sorted(data)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <EmptyState icon="📊" title="No momentum data" message="Team momentum is calculated from recent xG data." />

  return (
    <div className="table-scroll">
    <table>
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

function LiveGWView({ data, managerId, setManagerId, polling, setPolling, onFetch }) {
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
        </div>
        <div className="pitch-name">{p.web_name}</div>
        <div className="live-points-row">
          <span className="live-pts-badge">{p.effective_points}</span>
          <span className={`live-delta ${delta > 0 ? 'positive' : delta < 0 ? 'negative' : ''}`}>
            {delta > 0 ? '+' : ''}{delta.toFixed(1)}
          </span>
        </div>
        <div className="live-stats-mini">
          {p.live_stats.goals > 0 && <span title="Goals">⚽{p.live_stats.goals}</span>}
          {p.live_stats.assists > 0 && <span title="Assists">🅰️{p.live_stats.assists}</span>}
          {p.live_stats.clean_sheet > 0 && <span title="Clean Sheet">🛡️</span>}
          {p.live_stats.bonus > 0 && <span title="Bonus" className="live-bonus">+{p.live_stats.bonus}</span>}
          {p.live_stats.yellow_cards > 0 && <span title="Yellow Card">🟨</span>}
          {p.live_stats.red_cards > 0 && <span title="Red Card">🟥</span>}
        </div>
        <div className="live-fixture-info">
          {p.opponent} {p.is_home ? '(H)' : '(A)'}
          {p.match_score && <span className="live-score-mini"> {p.match_score}</span>}
        </div>
        {p.ownership != null && (
          <div className="pitch-eo">
            <span className={`pitch-own ${p.ownership <= 10 ? 'own-low' : p.ownership >= 50 ? 'own-high' : ''}`}>{p.ownership.toFixed(0)}%</span>
            <span className={`pitch-diff ${p.differential_value >= 3 ? 'diff-high' : p.differential_value >= 1.5 ? 'diff-mid' : ''}`}>D:{p.differential_value.toFixed(1)}</span>
          </div>
        )}
      </div>
    )
  }

  return (
    <div className="live-view">
      <div className="manager-input">
        <input
          type="text"
          placeholder="Enter FPL Manager ID"
          value={managerId}
          onChange={e => setManagerId(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && onFetch()}
        />
        <button onClick={() => { onFetch(); setPolling(true); }}>Go Live</button>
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
                <span className="stat-value" style={{ fontSize: 16 }}>{data.manager_name}</span>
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
                  <span className="stat-value" style={{ fontSize: 16 }}>{formatRank(data.overall_rank)}</span>
                </div>
              )}
              {data.gw_rank && (
                <div className="stat-card">
                  <span className="stat-label">GW Rank</span>
                  <span className="stat-value" style={{ fontSize: 16 }}>{formatRank(data.gw_rank)}</span>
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
                <span className={`stat-value live-status ${data.is_live ? 'is-live' : ''}`} style={{ fontSize: 14 }}>
                  {data.is_live ? '● LIVE' : data.all_finished ? 'Finished' : 'Upcoming'}
                </span>
              </div>
            </div>
          </div>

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


function PickTeamView({ data, managerId, setManagerId, freeTransfers, setFreeTransfers, onFetch }) {
  return (
    <div className="myteam-view">
      <div className="manager-input">
        <input
          type="text"
          placeholder="Enter FPL Manager ID"
          value={managerId}
          onChange={e => setManagerId(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && onFetch()}
        />
        <label style={{ marginLeft: 12 }}>
          FTs: <select value={freeTransfers} onChange={e => setFreeTransfers(Number(e.target.value))}>
            {[0,1,2,3,4,5].map(n => <option key={n} value={n}>{n}</option>)}
          </select>
        </label>
        <button onClick={onFetch}>Load</button>
      </div>

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data && !data.error && (
        <>
          <div className="squad-summary">
            <div className="stat-card">
              <span className="stat-label">Manager</span>
              <span className="stat-value" style={{ fontSize: 16 }}>{data.manager_name}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">GW {data.gameweek}</span>
              <span className="stat-value">{data.starting_xp.toFixed(1)} xP</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Captain</span>
              <span className="stat-value" style={{ fontSize: 16 }}>{data.captain}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Vice</span>
              <span className="stat-value" style={{ fontSize: 16 }}>{data.vice_captain}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">ITB</span>
              <span className="stat-value">{formatCost(data.bank)}</span>
            </div>
          </div>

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
          <PitchView squad={data.squad.filter(s => s.recommended_starting).map(s => ({
            ...s, is_captain: s.recommended_captain, is_vice_captain: s.recommended_vice, starting: true
          }))} showCaptain={true} />

          <h3>Bench</h3>
          <table>
            <thead>
              <tr><th>#</th><th>Player</th><th>Pos</th><th>Team</th><th>xP</th></tr>
            </thead>
            <tbody>
              {data.squad.filter(s => !s.recommended_starting).map((s, i) => (
                <tr key={s.player_id}>
                  <td>{i + 1}</td>
                  <td className="name">{s.web_name}</td>
                  <td><span className={`pos pos-${s.position}`}>{s.position}</span></td>
                  <td>{s.team}</td>
                  <td>{s.xp.toFixed(2)}</td>
                </tr>
              ))}
            </tbody>
          </table>

          {data.transfers.length > 0 && (
            <>
              <h3>Top Transfer Suggestions {data.free_transfers > 0 ? `(${data.free_transfers} FT)` : '(-4 hit)'}</h3>
              <table>
                <thead>
                  <tr><th>Out</th><th>Out xP</th><th>In</th><th>Team</th><th>In xP</th><th>Uplift</th><th>Net</th></tr>
                </thead>
                <tbody>
                  {data.transfers.map((t, i) => (
                    <tr key={i} className={t.net_uplift > 0 ? 'positive' : ''}>
                      <td>{t.out_name}</td>
                      <td>{t.out_xp.toFixed(2)}</td>
                      <td className="name">{t.in_name}</td>
                      <td>{t.in_team}</td>
                      <td>{t.in_xp.toFixed(2)}</td>
                      <td className="positive">+{t.xp_uplift.toFixed(2)}</td>
                      <td className={t.net_uplift > 0 ? 'positive' : 'negative'}>{t.net_uplift > 0 ? '+' : ''}{t.net_uplift.toFixed(2)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </>
          )}
        </>
      )}
    </div>
  )
}


function MyTeamView({ data, managerId, setManagerId, onFetch }) {
  return (
    <div className="myteam-view">
      <div className="manager-input">
        <input
          type="text"
          placeholder="Enter FPL Manager ID"
          value={managerId}
          onChange={e => setManagerId(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && onFetch()}
        />
        <button onClick={onFetch}>Load Team</button>
      </div>

      {data?.error && <div className="error-msg">{data.error}</div>}

      {data && !data.error && (
        <>
          <div className="squad-summary">
            <div className="stat-card">
              <span className="stat-label">Manager</span>
              <span className="stat-value" style={{ fontSize: 16 }}>{data.manager_name}</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">Team</span>
              <span className="stat-value" style={{ fontSize: 16 }}>{data.team_name}</span>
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
              <span className="stat-label">GW {data.gameweek} xP</span>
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
          <PitchView squad={data.squad} showCaptain={true} />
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

  if (!data.length) return <EmptyState icon="👑" title="Loading captaincy picks" message="Computing haul probabilities and captain values..." />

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
      {selectedPlayer && <PlayerDetailModal player={selectedPlayer} onClose={() => setSelectedPlayer(null)} />}
    </div>
  )
}


function TransfersView({ data, managerId, setManagerId, freeTransfers, setFreeTransfers, onFetch }) {
  return (
    <div className="transfers-view">
      <div className="manager-input">
        <input
          type="text"
          placeholder="Enter FPL Manager ID"
          value={managerId}
          onChange={e => setManagerId(e.target.value)}
          onKeyDown={e => e.key === 'Enter' && onFetch()}
        />
        <label className="ft-input">
          <span>Free Transfers</span>
          <input
            type="number"
            min="0"
            max="5"
            value={freeTransfers}
            onChange={e => setFreeTransfers(parseInt(e.target.value) || 0)}
          />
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

          <table className="transfers-table">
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

function PlannerView({ data, managerId, setManagerId, freeTransfers, setFreeTransfers, horizon, setHorizon, onFetch }) {
  return (
    <div className="transfers-view">
      <div style={{ display: 'flex', gap: 12, alignItems: 'center', marginBottom: 16, flexWrap: 'wrap' }}>
        <label className="ft-input">
          <span>Manager ID</span>
          <input value={managerId} onChange={e => setManagerId(e.target.value)}
            style={{ width: 100 }} placeholder="e.g. 123456" />
        </label>
        <label className="ft-input">
          <span>Free Transfers</span>
          <input type="number" value={freeTransfers} min={0} max={5}
            onChange={e => setFreeTransfers(parseInt(e.target.value) || 0)} />
        </label>
        <label className="ft-input">
          <span>Horizon (GWs)</span>
          <input type="number" value={horizon} min={1} max={10}
            onChange={e => setHorizon(parseInt(e.target.value) || 5)} />
        </label>
        <button onClick={onFetch} disabled={!managerId}>Plan Transfers</button>
      </div>

      {data?.error && <div className="error">{data.error}</div>}

      {data?.suggestions && (
        <>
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


export default App
