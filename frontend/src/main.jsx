import { StrictMode, Component } from 'react'
import { createRoot } from 'react-dom/client'
import './index.css'
import App from './App.jsx'

class ErrorBoundary extends Component {
  constructor(props) { super(props); this.state = { error: null } }
  static getDerivedStateFromError(error) { return { error } }
  render() {
    if (this.state.error) return <pre style={{ color: 'red', padding: 20, whiteSpace: 'pre-wrap' }}>{this.state.error.toString()}{'\n'}{this.state.error.stack}</pre>
    return this.props.children
  }
}

// A new build deletes old hashed chunks. If an app that's still open tries to lazy-load
// one that no longer exists, reload once to pick up the fresh index (no-cache). The
// sessionStorage flag prevents a reload loop if the failure is something else.
window.addEventListener('vite:preloadError', () => {
  if (!sessionStorage.getItem('reloadedForChunk')) {
    sessionStorage.setItem('reloadedForChunk', '1')
    window.location.reload()
  }
})
window.addEventListener('load', () => sessionStorage.removeItem('reloadedForChunk'))

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <ErrorBoundary>
      <App />
    </ErrorBoundary>
  </StrictMode>,
)
