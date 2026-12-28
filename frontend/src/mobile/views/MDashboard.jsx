import { useMemo } from 'react'

const FDR_WORD = { 1: 'very easy', 2: 'easy', 3: 'average', 4: 'hard', 5: 'very hard' }

export default function MDashboard({ app }) {
  const { xpData, captaincyData, risersData, allFixtures, currentGw, setTab } = app

  const topXp = xpData[0]
  const topCaptain = captaincyData[0]
  const topRiser = risersData[0]
  const topDiff = useMemo(() => {
    let best = null
    for (const p of xpData) {
      if (best == null || (p.differential_value || 0) > (best.differential_value || 0)) best = p
    }
    return best
  }, [xpData])

  const gwFixtures = useMemo(
    () => (currentGw ? allFixtures.filter(f => f.event === currentGw) : []),
    [allFixtures, currentGw]
  )

  const cards = [
    topXp && { label: 'Top xP', value: topXp.web_name, sub: `${(topXp.xp ?? 0).toFixed(2)} xP · ${topXp.opponent || ''}`, tab: 'xp' },
    topCaptain && { label: 'Best Captain', value: topCaptain.web_name, sub: `${(topCaptain.captain_value ?? 0).toFixed(1)} CV · upside ${(topCaptain.p_haul ?? 0).toFixed(2)}`, tab: 'captaincy' },
    topDiff && { label: 'Top Differential', value: topDiff.web_name, sub: `${(topDiff.differential_value ?? 0).toFixed(2)} diff · ${(topDiff.ownership ?? 0).toFixed(0)}% owned`, tab: 'xp' },
    topRiser && { label: 'Top Riser', value: topRiser.web_name, sub: `${(topRiser.adjusted_score ?? 0).toFixed(3)} adj · rising`, tab: 'risers' },
  ].filter(Boolean)

  return (
    <div>
      {cards.length > 0 && (
        <div className="m-card-grid">
          {cards.map(c => (
            <div key={c.label} className="m-card m-stat-card" onClick={() => setTab(c.tab)} role="button">
              <span className="m-stat-label">{c.label}</span>
              <span className="m-stat-value">{c.value}</span>
              <span className="m-stat-sub">{c.sub}</span>
            </div>
          ))}
        </div>
      )}

      {gwFixtures.length > 0 && (
        <>
          <div className="m-h2">GW{currentGw} Fixtures</div>
          <div className="m-list">
            {gwFixtures.map(f => {
              const dh = f.fdr_home || 3, da = f.fdr_away || 3
              return (
                <div key={f.id} className="m-fix">
                  <span className="m-fix-side">
                    <span className={`m-fdr fdr-${dh}`} title={`${f.team_h} difficulty ${dh} (${FDR_WORD[dh]})`}>{dh}</span>
                    {f.team_h}
                  </span>
                  <span className="m-fix-vs">{f.finished ? `${f.team_h_score}-${f.team_a_score}` : 'vs'}</span>
                  <span className="m-fix-side">
                    {f.team_a}
                    <span className={`m-fdr fdr-${da}`} title={`${f.team_a} difficulty ${da} (${FDR_WORD[da]})`}>{da}</span>
                  </span>
                </div>
              )
            })}
          </div>
        </>
      )}

      {cards.length === 0 && gwFixtures.length === 0 && (
        <div className="m-empty">Loading…</div>
      )}
    </div>
  )
}
