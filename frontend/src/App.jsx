import { useState, useEffect, useMemo } from 'react'
import './App.css'

const API = 'http://localhost:8000/api'
const POS_MAP = { 1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD' }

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
  return (
    <th onClick={() => onSort(field)} style={{ cursor: 'pointer', userSelect: 'none' }}>
      {label} {active ? (sortDir === 'desc' ? '▼' : '▲') : ''}
    </th>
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
  const [freeTransfers, setFreeTransfers] = useState(1)
  const [plannerHorizon, setPlannerHorizon] = useState(5)
  const [managerId, setManagerId] = useState(localStorage.getItem('fpl_manager_id') || '')
  const [loading, setLoading] = useState(false)
  const [posFilter, setPosFilter] = useState('ALL')

  const [minOwnership, setMinOwnership] = useState(1.0)
  const [minStartRate, setMinStartRate] = useState(0.3)
  const [minAppearances, setMinAppearances] = useState(3)

  const fetchData = async (endpoint, setter) => {
    setLoading(true)
    try {
      const r = await fetch(`${API}/analytics/${endpoint}`)
      const data = await r.json()
      setter(data)
    } catch (e) {
      console.error(e)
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
                  {sidebarOpen ? item.label : item.label.charAt(0)}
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

          {loading && <div className="loading">Loading...</div>}

          {tab === 'xp' && <XPTable data={filterByPos(xpData)} />}
          {tab === 'allfix' && <AllFixturesView fixtures={allFixtures} />}
          {tab === 'fixtures' && <FixturesView fdr={fdrData} rankings={rankingsData} />}
          {tab === 'form' && <FormTable data={filterByPos(formData)} />}
          {tab === 'risers' && <RisersTable data={filterByPos(risersData)} />}
          {tab === 'momentum' && <MomentumTable data={momentumData} />}
          {tab === 'captaincy' && <CaptaincyView data={filterByPos(captaincyData)} />}
          {tab === 'squad' && squadData && <SquadView data={squadData} />}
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
        <span className="pitch-cost">{(p.cost / 10).toFixed(1)}m</span>
      </div>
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

function XPTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('ownership')

  const accessor = (d, k) => {
    if (k.startsWith('breakdown.')) return d.breakdown?.[k.slice(10)]
    return d[k]
  }

  const rows = sorted(data, accessor).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  return (
    <table>
      <thead>
        <tr>
          <th>#</th>
          <S label="Player" field="web_name" />
          <S label="Pos" field="position" />
          <S label="Team" field="team" />
          <S label="Opp" field="opponent" />
          <S label="Cost" field="now_cost" />
          <S label="Own%" field="ownership" />
          <S label="xP" field="xp" />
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
          <tr key={p.player_id}>
            <td>{i + 1}</td>
            <td className="name">{p.web_name}</td>
            <td><span className={`pos pos-${p.position}`}>{p.position}</span></td>
            <td>{p.team}</td>
            <td className={p.is_home ? 'positive' : ''}>{p.opponent}{p.opponent ? (p.is_home ? ' (H)' : ' (A)') : ''}</td>
            <td>{(p.now_cost / 10).toFixed(1)}</td>
            <td>{p.ownership.toFixed(1)}%</td>
            <td className="xp">{p.xp.toFixed(2)}</td>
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
  )
}

function FormTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('overperformance_p90')

  const filtered = data.filter(d => d.element_type !== 1)
  const rows = sorted(filtered).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  return (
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
  )
}

function RisersTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('adjusted_score')
  const rows = sorted(data).slice(0, 50)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  return (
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
  )
}

function MomentumTable({ data }) {
  const { sortKey, sortDir, toggle, sorted } = useSort('overall_momentum')
  const rows = sorted(data)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  return (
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
          <span className="stat-value">{data.starting_xp.toFixed(1)}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Formation</span>
          <span className="stat-value">{formation}</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">Budget Used</span>
          <span className="stat-value">{(data.total_cost / 10).toFixed(1)}m</span>
        </div>
        <div className="stat-card">
          <span className="stat-label">ITB</span>
          <span className="stat-value">{(data.budget_remaining / 10).toFixed(1)}m</span>
        </div>
      </div>
      <PitchView squad={data.squad} />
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
              <span className="stat-value">{(data.bank / 10).toFixed(1)}m</span>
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
              <span className="stat-value">{data.overall_rank?.toLocaleString() ?? '-'}</span>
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
              <span className="stat-value">{(data.total_value / 10).toFixed(1)}m</span>
            </div>
            <div className="stat-card">
              <span className="stat-label">ITB</span>
              <span className="stat-value">{(data.bank / 10).toFixed(1)}m</span>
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
  const rows = sorted(data)
  const S = (props) => <SortTh {...props} sortKey={sortKey} sortDir={sortDir} onSort={toggle} />

  if (!data.length) return <div className="empty">Loading captaincy picks...</div>

  return (
    <div>
      <p className="captaincy-explainer">
        Captain Value = 2×xP + 3×P(haul) + 1.5×(1 − ownership%). Rewards haul upside and low-ownership differentials.
      </p>
      <table className="data-table">
        <thead>
          <tr>
            <th>#</th>
            <S label="Player" field="web_name" />
            <S label="Pos" field="position" />
            <S label="Team" field="team" />
            <S label="Opp" field="opponent" />
            <S label="Own%" field="ownership" />
            <S label="xP" field="xp" />
            <S label="2×xP" field="captain_xp" />
            <S label="P(Haul)" field="p_haul" />
            <S label="Capt Value" field="captain_value" />
          </tr>
        </thead>
        <tbody>
          {rows.map((p, i) => (
            <tr key={p.player_id} className={i < 3 ? 'top-pick' : ''}>
              <td>{i + 1}</td>
              <td className="player-name">{p.web_name}</td>
              <td>{p.position}</td>
              <td>{p.team}</td>
              <td>{p.opponent}{p.opponent ? (p.is_home ? ' (H)' : ' (A)') : ''}</td>
              <td className={p.ownership >= 50 ? 'own-high' : p.ownership <= 10 ? 'own-low' : ''}>
                {(p.ownership || 0).toFixed(1)}%
              </td>
              <td>{p.xp.toFixed(2)}</td>
              <td>{p.captain_xp.toFixed(2)}</td>
              <td className={p.p_haul >= 0.25 ? 'haul-high' : p.p_haul >= 0.15 ? 'haul-mid' : ''}>
                {(p.p_haul * 100).toFixed(1)}%
              </td>
              <td className="captain-value">{p.captain_value.toFixed(2)}</td>
            </tr>
          ))}
        </tbody>
      </table>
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
              <span className="stat-value">{(data.bank / 10).toFixed(1)}m</span>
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
                  <td>{(s.out_cost / 10).toFixed(1)}</td>
                  <td className="arrow-cell">&rarr;</td>
                  <td className="name in-player">{s.in_name}</td>
                  <td>{s.in_team}</td>
                  <td className="xp">{s.in_xp.toFixed(1)}</td>
                  <td>{(s.in_cost / 10).toFixed(1)}</td>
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
