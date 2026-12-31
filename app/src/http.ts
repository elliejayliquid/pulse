import { Refused, type StreamItem, type Transport } from './types'

const SILENCE_MS = 45_000 // the server writes at least every 20 s

/** Talks to channels/app.py. base is empty when the page comes from Pulse itself. */
export function httpTransport(token: string, base = ''): Transport {
  const call = async (path: string, init: RequestInit = {}) => {
    const response = await fetch(`${base}/api/${path}`, {
      ...init,
      headers: { ...init.headers, Authorization: `Bearer ${token}` },
    })
    if (!response.ok) {
      const body = await response.json().catch(() => null)
      if (response.status >= 500) throw new Error(body?.error ?? 'Pulse had a problem.')
      throw new Refused(body?.error ?? 'Pulse refused that.', response.status)
    }
    return response
  }
  const get = async (path: string) => (await call(path)).json()
  const post = async (path: string, body: unknown) =>
    (await call(path, { method: 'POST', body: JSON.stringify(body) })).json()

  return {
    info: () => get('info'),
    page: (before) => get(`events?limit=40${before ? `&before=${before}` : ''}`),
    send: async (message) => (await post('messages', message)).event,
    command: (text) => post('commands', { text }),
    settings: (change) => post('settings', change),
    media: async (name) => (await call(`media/${name}`)).blob(),
    async stream(after, onItem, signal) {
      const quiet = new AbortController()
      let timer = setTimeout(() => quiet.abort(), SILENCE_MS)
      try {
        const response = await call(`stream?after=${after}`, { signal: AbortSignal.any([signal, quiet.signal]) })
        const reader = response.body!.pipeThrough(new TextDecoderStream()).getReader()
        let buffer = ''
        for (;;) {
          const { done, value } = await reader.read()
          if (done) return
          clearTimeout(timer)
          timer = setTimeout(() => quiet.abort(), SILENCE_MS)
          const lines = (buffer + value).split('\n')
          buffer = lines.pop()!
          for (const line of lines) if (line) onItem(JSON.parse(line) as StreamItem)
        }
      } finally {
        clearTimeout(timer)
      }
    },
  }
}
