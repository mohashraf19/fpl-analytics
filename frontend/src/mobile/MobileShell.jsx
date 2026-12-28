import { useState, useEffect, useRef } from 'react'
import { LayoutDashboard, Target, Crown, User, Menu, Sun, Moon, UserCircle, Trophy, LogOut } from 'lucide-react'
import './mobile.css'
import { formatRank } from '../lib'
import MDashboard from './views/MDashboard'
import MXP from './views/MXP'
import MCaptaincy from './views/MCaptaincy'
import { MForm, MRisers, MMomentum, MPriceWatch, MSetPieces, MRisk } from './views/MPlayers'
import { MMyTeam, MPickTeam, MOptimalSquad } from './views/MSquad'
import { MAllFixtures, MTicker, MRankings, MProbabilities } from './views/MFixtures'
import { MTransfers, MPlanner, MChips, MRankMover } from './views/MDecisions'

// Tabs with a phone-native view. The rest (advisor — already chat-shaped; live; accuracy)
// fall back to the desktop view inside the mobile shell via app.renderDesktopView.
const MOBILE_VIEWS = {
  dashboard: MDashboard,
  xp: MXP,
  captaincy: MCaptaincy,
  form: MForm,
  risers: MRisers,
  momentum: MMomentum,
  pricewatch: MPriceWatch,
  setpieces: MSetPieces,
  risk: MRisk,
  myteam: MMyTeam,
  pickteam: MPickTeam,
  squad: MOptimalSquad,
  allfix: MAllFixtures,
  ticker: MTicker,
  fixtures: MRankings,
  probabilities: MProbabilities,
  transfers: MTransfers,
  planner: MPlanner,
  chips: MChips,
  rankmover: MRankMover,
}

const BOTTOM = [
  { id: 'dashboard', label: 'Home', Icon: LayoutDashboard },
  { id: 'xp', label: 'xP', Icon: Target },
  { id: 'captaincy', label: 'Captain', Icon: Crown },
  { id: 'myteam', label: 'My Team', Icon: User },
]

export default function MobileShell({ app }) {
  const { tab, setTab, sections, theme, setTheme } = app
  const [moreOpen, setMoreOpen] = useState(false)

  const title = sections.flatMap(s => s.items).find(i => i.id === tab)?.label || 'FPL'
  const MobileView = MOBILE_VIEWS[tab]

  const go = (id) => { setTab(id); setMoreOpen(false) }

  // Swipe: from the left edge → open drawer; swipe left → close it.
  const touch = useRef(null)
  const onTouchStart = (e) => {
    const t = e.touches[0]
    touch.current = { x: t.clientX, y: t.clientY, edge: t.clientX < 40 }
  }
  const onTouchEnd = (e) => {
    if (!touch.current) return
    const t = e.changedTouches[0]
    const dx = t.clientX - touch.current.x
    const dy = t.clientY - touch.current.y
    if (Math.abs(dx) > 55 && Math.abs(dx) > Math.abs(dy) * 1.4) {
      if (dx > 0 && touch.current.edge && !moreOpen) setMoreOpen(true)
      else if (dx < 0 && moreOpen) setMoreOpen(false)
    }
    touch.current = null
  }

  useEffect(() => {
    if (!moreOpen) return
    const onKey = (e) => { if (e.key === 'Escape') setMoreOpen(false) }
    document.addEventListener('keydown', onKey)
    document.body.style.overflow = 'hidden'
    return () => { document.removeEventListener('keydown', onKey); document.body.style.overflow = '' }
  }, [moreOpen])

  return (
    <div className="m-app" onTouchStart={onTouchStart} onTouchEnd={onTouchEnd}>
      <header className="m-header">
        <button className="m-header-brand" onClick={() => setMoreOpen(true)} aria-label="Open menu">
          <Menu size={20} strokeWidth={1.75} />
          <span className="m-logo-mark m-logo-mark-sm">xP</span>
          <span className="m-header-title">{title}</span>
        </button>
        <div className="m-header-actions">
          <button className="m-iconbtn" onClick={() => setTheme(t => t === 'dark' ? 'light' : 'dark')} aria-label="Toggle theme">
            {theme === 'dark' ? <Sun size={20} strokeWidth={1.5} /> : <Moon size={20} strokeWidth={1.5} />}
          </button>
          <button className="m-iconbtn" onClick={() => setMoreOpen(true)} aria-label="Account and menu">
            {app.managerProfile
              ? <span className="m-avatar">{app.managerProfile.manager_name.charAt(0).toUpperCase()}</span>
              : <UserCircle size={22} strokeWidth={1.5} />}
          </button>
        </div>
      </header>

      <main className="m-content">
        {MobileView ? <MobileView app={app} /> : (app.renderDesktopView() ?? <div className="m-empty">Loading…</div>)}
      </main>

      <nav className="m-bottomnav">
        {BOTTOM.map(({ id, label, Icon }) => (
          <button key={id} className={`m-navitem ${tab === id ? 'active' : ''}`} onClick={() => go(id)}>
            <Icon size={20} strokeWidth={1.5} />
            <span>{label}</span>
          </button>
        ))}
      </nav>

      {moreOpen && (
        <>
          <div className="m-drawer-backdrop" onClick={() => setMoreOpen(false)} />
          <aside className="m-drawer" role="dialog" aria-label="Menu" aria-modal="true">
            <div className="m-drawer-head">
              <span className="m-logo-mark">xP</span>
              <span className="m-logo-word">FPL&nbsp;xP</span>
            </div>
            <div className="m-drawer-body">
              <AccountBlock app={app} />
              {app.sections.map(section => (
                <div key={section.title} className="m-more-section">
                  <div className="m-more-title">{section.title}</div>
                  {section.items.map(item => (
                    <button key={item.id} className={`m-more-item ${tab === item.id ? 'active' : ''}`} onClick={() => go(item.id)}>
                      {item.label}
                    </button>
                  ))}
                </div>
              ))}
            </div>
          </aside>
        </>
      )}
    </div>
  )
}

function AccountBlock({ app }) {
  const { managerProfile, accountIdInput, setAccountIdInput, linkAccount, unlinkAccount } = app
  if (managerProfile) {
    return (
      <div className="m-card" style={{ marginBottom: 6 }}>
        <div style={{ fontSize: 16, fontWeight: 700, color: 'var(--text-h)' }}>{managerProfile.manager_name}</div>
        <div className="m-stat-sub" style={{ marginTop: 2 }}>{managerProfile.team_name}</div>
        <div className="m-stat-sub" style={{ marginTop: 6, display: 'flex', gap: 14 }}>
          <span><Trophy size={12} strokeWidth={1.5} /> {managerProfile.overall_points} pts</span>
          <span>Rank {formatRank(managerProfile.overall_rank)}</span>
        </div>
        <button className="m-more-item" style={{ marginTop: 8, color: 'var(--red)' }} onClick={unlinkAccount}>
          <LogOut size={15} strokeWidth={1.5} /> Unlink account
        </button>
      </div>
    )
  }
  return (
    <div className="m-card" style={{ marginBottom: 6 }}>
      <div style={{ fontSize: 14, fontWeight: 600, color: 'var(--text-h)', marginBottom: 8 }}>Link your FPL team</div>
      <div style={{ display: 'flex', gap: 8 }}>
        <input
          className="m-input"
          value={accountIdInput}
          onChange={e => setAccountIdInput(e.target.value)}
          placeholder="Manager ID, e.g. 123456"
          inputMode="numeric"
          onKeyDown={e => e.key === 'Enter' && linkAccount()}
        />
        <button className="m-btn" onClick={linkAccount}>Link</button>
      </div>
    </div>
  )
}
