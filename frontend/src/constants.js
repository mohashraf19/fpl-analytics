// Shared constants used by both App.jsx and the lazy-loaded charts.jsx.
// Kept in their own module so charts.jsx doesn't have to import from App.jsx
// (which would pull the whole app into the charts chunk and defeat code-splitting).

export const POS_MAP = { 1: 'GK', 2: 'DEF', 3: 'MID', 4: 'FWD' }
export const POSITIONS = ['ALL', 'GK', 'DEF', 'MID', 'FWD']
export const POS_COLORS = { GK: '#d4a017', DEF: '#16a34a', MID: '#2563eb', FWD: '#dc2626' }
export const SHIRT_COLORS = { GK: '#d4a017', DEF: '#16a34a', MID: '#2563eb', FWD: '#dc2626' }
