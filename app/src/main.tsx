import { createRoot } from 'react-dom/client'
import { App, Locked } from './App'
import { httpTransport } from './http'
import { storage } from './storage'
import './styles.css'

const TOKEN = 'pulse.token'

/** The private link carries the token after the #, which never reaches a server log. */
function token(): string | null {
  const given = new URLSearchParams(location.hash.slice(1)).get('token')
  if (given) {
    storage.set(TOKEN, given)
    history.replaceState(null, '', location.pathname)
  }
  return given ?? storage.get(TOKEN)
}

const root = createRoot(document.getElementById('root')!)
if (import.meta.env.MODE === 'demo') {
  const { demoTransport } = await import('./demo')
  root.render(<App transport={demoTransport()} />)
} else {
  const saved = token()
  // Opening a new link in a tab that's already here only changes the hash
  addEventListener('hashchange', () => { if (token()) location.reload() })
  root.render(saved ? <App transport={httpTransport(saved)} /> : <Locked />)
}
