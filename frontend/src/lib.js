// Reusable hooks and pure helpers, extracted from App.jsx to reduce the monolith.
// No logic change — moved verbatim. (The larger view/component split remains a
// follow-up; these are the safe, widely-reused leaves.)
import { useState, useCallback, useEffect } from 'react'

// True on phones/touch tablets in any orientation (an iPhone in landscape is wider than
// 768px, so width alone would wrongly flip it to desktop — we also match a touch-only
// device via pointer:coarse + hover:none). A wide desktop with a mouse stays false.
const MOBILE_MQ = '(max-width: 768px), (pointer: coarse) and (hover: none)'

export function useIsMobile() {
  const [isMobile, setIsMobile] = useState(
    () => typeof window !== 'undefined' && window.matchMedia(MOBILE_MQ).matches
  )
  useEffect(() => {
    const mql = window.matchMedia(MOBILE_MQ)
    const onChange = () => setIsMobile(mql.matches)
    mql.addEventListener('change', onChange)
    return () => mql.removeEventListener('change', onChange)
  }, [])
  return isMobile
}

export function formatCost(tenths) {
  return `£${(tenths / 10).toFixed(1)}m`
}

export function formatRank(n) {
  if (n == null) return '-'
  if (n >= 1_000_000) return `${(n / 1_000_000).toFixed(1)}M`
  if (n >= 1_000) return `${(n / 1_000).toFixed(1)}k`
  return n.toLocaleString()
}

export function exportCSV(rows, columns, filename) {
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

export function useSort(defaultKey, defaultDir = 'desc') {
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

export function useToast() {
  const [toasts, setToasts] = useState([])
  const show = useCallback((message, type = 'info') => {
    const id = Date.now()
    setToasts(t => [...t, { id, message, type }])
    setTimeout(() => setToasts(t => t.filter(x => x.id !== id)), 3500)
  }, [])
  return { toasts, show }
}
