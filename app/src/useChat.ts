import { useCallback, useEffect, useReducer, useRef } from 'react'
import { storage } from './storage'
import { Refused, type ChatEvent, type Info, type Outgoing, type Status, type Transport } from './types'

export interface Waiting extends Outgoing {
  error?: string
}

export interface Note {
  id: number
  command: string
  text: string
  media?: string
  after: number // the newest event when it appeared
}

interface State {
  info: Info | null
  events: ChatEvent[]
  more: boolean
  loaded: boolean
  typing: boolean
  status: Status | null
  connected: boolean
  waiting: Waiting[]
  notes: Note[]
  refused: boolean
}

type Action = Partial<State> | ((state: State) => Partial<State>)

const reduce = (state: State, action: Action): State => ({
  ...state,
  ...(typeof action === 'function' ? action(state) : action),
})

function merge(events: ChatEvent[], extra: ChatEvent[]): ChatEvent[] {
  const byId = new Map(events.map((e) => [e.id, e]))
  for (const event of extra) byId.set(event.id, event)
  return [...byId.values()].sort((a, b) => a.id - b.id)
}

const OUTBOX = 'pulse.outbox'
const savedOutbox = (): Waiting[] => {
  try {
    return JSON.parse(storage.get(OUTBOX) ?? '[]')
  } catch {
    return []
  }
}

/** The conversation: history, live events, and messages still on their way. */
export function useChat(transport: Transport) {
  const [state, update] = useReducer(reduce, null, () => ({
    info: null, events: [], more: false, loaded: false, typing: false, status: null,
    connected: false, waiting: savedOutbox(), notes: [], refused: false,
  } as State))
  const latest = useRef(state)
  latest.current = state

  const newest = useRef(0) // where the stream picks up; can't wait for a render
  const received = useCallback((events: ChatEvent[]) => {
    const sent = new Set(events.map((e) => e.client_id))
    update((s) => ({ events: merge(s.events, events), waiting: s.waiting.filter((w) => !sent.has(w.client_id)) }))
  }, [])

  // Load once, then follow the stream for as long as the page is open
  useEffect(() => {
    const stop = new AbortController()
    const run = async () => {
      let pause = 1000
      let loaded = false
      while (!stop.signal.aborted) {
        try {
          if (!loaded) {
            const [info, page] = await Promise.all([transport.info(), transport.page()])
            if (stop.signal.aborted) return
            update({ info, more: page.more, loaded: true })
            received(page.events)
            newest.current = page.events.at(-1)?.id ?? 0
            loaded = true
          }
          await transport.stream(newest.current, (item) => {
            pause = 1000
            if (item.event) {
              newest.current = item.event.id
              received([item.event])
            }
            update({
              connected: true,
              ...(item.typing !== undefined && { typing: item.typing }),
              ...(item.status && { status: item.status }),
            })
          }, stop.signal)
        } catch (error) {
          if (stop.signal.aborted) return
          if (error instanceof Refused && error.status === 401) return update({ refused: true })
        }
        if (stop.signal.aborted) return
        update({ connected: false, typing: false })
        await new Promise((done) => {
          const timer = setTimeout(done, pause)
          addEventListener('online', () => { clearTimeout(timer); done(null) }, { once: true })
        })
        pause = Math.min(pause * 2, 20_000)
      }
    }
    run()
    return () => stop.abort()
  }, [transport, received])

  // Send what's waiting, one at a time and in order
  useEffect(() => {
    // A big picture can fill the storage; it's still sent, just not kept over a reload
    storage.set(OUTBOX, JSON.stringify(state.waiting))
  }, [state.waiting])

  const sending = useRef(false)
  useEffect(() => {
    const next = state.waiting.find((w) => !w.error)
    if (!next || !state.connected || sending.current) return
    sending.current = true
    const { client_id, text, image } = next
    transport.send({ client_id, text, image }).then(
      (event) => received([event]),
      (error) => {
        if (error instanceof Refused) {
          update((s) => ({ waiting: s.waiting.map((w) => (w === next ? { ...w, error: error.message } : w)) }))
        } else {
          // Lost on the way: have another go in a moment. The id stops doubles.
          setTimeout(() => update((s) => ({ waiting: [...s.waiting] })), 3000)
          return new Promise((done) => setTimeout(done, 2500))
        }
      },
    ).finally(() => {
      sending.current = false
      update((s) => ({ waiting: [...s.waiting] }))
    })
  }, [state.waiting, state.connected, transport, received])

  const noteId = useRef(0)
  const run = useCallback(async (command: string) => {
    const note = (text: string, media?: string) => update((s) => ({
      notes: [...s.notes, { id: ++noteId.current, command, text, media, after: s.events.at(-1)?.id ?? 0 }],
    }))
    try {
      const result = await transport.command(command)
      if (result.text) note(result.text, result.media)
    } catch (error) {
      note(error instanceof Refused ? error.message : "Couldn't reach Pulse, so that command didn't run.")
    }
  }, [transport])

  const send = useCallback((text: string, image?: string) => {
    if (text.startsWith('/') && !image) return void run(text)
    const message = { client_id: crypto.getRandomValues(new Uint32Array(4)).join('-'), text, image }
    update((s) => ({ waiting: [...s.waiting, message] }))
  }, [run])

  const loading = useRef(false)
  const loadOlder = useCallback(async () => {
    const { events, more } = latest.current
    if (loading.current || !more || !events.length) return
    loading.current = true
    try {
      const page = await transport.page(events[0].id)
      update((s) => ({ events: merge(s.events, page.events), more: page.more }))
    } catch {
      // Scrolling up again retries
    } finally {
      loading.current = false
    }
  }, [transport])

  const change = useCallback(async (settings: Parameters<Transport['settings']>[0]) => {
    update({ status: await transport.settings(settings) })
  }, [transport])

  return {
    ...state, send, run, loadOlder, change,
    dismissNote: useCallback((id: number) => update((s) => ({ notes: s.notes.filter((n) => n.id !== id) })), []),
    dropWaiting: useCallback((id: string) => update((s) => ({ waiting: s.waiting.filter((w) => w.client_id !== id) })), []),
  }
}

export type Chat = ReturnType<typeof useChat>
