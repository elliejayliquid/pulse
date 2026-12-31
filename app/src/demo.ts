import { Refused, type ChatEvent, type Part, type Status, type StreamItem, type Transport } from './types'

/** Sample data for trying the page without a companion (`npm run demo`). */

const COMMANDS: [string, string, string][] = [
  ['status', '', 'Pulse status, heartbeats and reminders'],
  ['heartbeat', '', 'Run one now, or set how heartbeats behave while you’re away'],
  ['quiet', '', 'Turn quiet mode on or off'],
  ['remind', 'what in 2 hours', 'Set a quick reminder'],
  ['tasks', '', 'Show the task list'],
  ['garden', '', 'Show the garden'],
]

const text = (value: string): Part => ({ type: 'text', text: value })
type Line = [minutesAgo: number, author: 'user' | 'companion', origin: string, ...parts: Part[]]

const RECENT: Line[] = [
  [1530, 'user', 'telegram', text('Heron again on the river loop. Same rock as last week, I swear')],
  [1528, 'companion', 'telegram', text('Same rock, same expression, I assume. That bird has *tenure*.\n\nDid you say hello this time?')],
  [1525, 'user', 'telegram', text('I nodded. We’re not there yet')],
  [1190, 'companion', 'heartbeat', text('I looked up herons in a quiet moment. They can stand still for over an hour waiting for a fish. I don’t think it’s ignoring you. I think you caught it at work.')],
  [240, 'user', 'app', text('Can you compare the two boots I sent? Short version')],
  [239, 'companion', 'app', text('Short version: **the second pair**, because your river loop is wet half the year.\n\n| | First pair | Second pair |\n|---|---|---|\n| Weight | Lighter | A bit heavier |\n| Wet ground | Soaks through | Stays dry |\n| Heron approval | Unknown | Likely |\n\nWant me to remind you to try them on?'), { type: 'tools', names: ['web_search'] }],
  [60, 'companion', 'reminder', text('You asked me to nudge you about the dentist. This is the nudge. It’s a gentle one.')],
]

const TOPICS = ['the blue mug', 'your river loop', 'that lighthouse story', 'tomorrow’s weather', 'the tomato seedlings']

function history(): ChatEvent[] {
  const at = (minutes: number) => new Date(Date.now() - minutes * 60_000).toISOString()
  const events: ChatEvent[] = []
  for (let i = 0; i < 90; i++) {
    const topic = TOPICS[i % TOPICS.length]
    const when = 3000 + (90 - i) * 400
    events.push({ id: events.length + 1, author: 'user', origin: 'telegram', created_at: at(when), parts: [text(`Older message ${i + 1}, about ${topic}`)] })
    events.push({ id: events.length + 1, author: 'companion', origin: 'telegram', created_at: at(when - 2), parts: [text(`I remember ${topic}. This is sample reply ${i + 1}, here so you have something to scroll through.`)] })
  }
  for (const [minutes, author, origin, ...parts] of RECENT) {
    events.push({ id: events.length + 1, author, origin, created_at: at(minutes), parts })
  }
  return events
}

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms))

export function demoTransport(): Transport {
  const events = history()
  const listeners = new Set<(item: StreamItem) => void>()
  const tell = (item: StreamItem) => listeners.forEach((listener) => listener(item))
  let status: Status = {
    llm_available: true, next_heartbeat_in: 24 * 60, away_mode: 'taper', telegram_connected: true,
    scheduled_tasks: 2, quiet: false, heartbeat: 'every 30m', heartbeat_running: false,
  }
  const set = (change: Partial<Status>) => { tell({ status: (status = { ...status, ...change }) }); return status }
  const add = (author: ChatEvent['author'], origin: string, parts: Part[], client_id?: string) => {
    const event: ChatEvent = { id: events.length + 1, author, origin, parts, client_id, created_at: new Date().toISOString() }
    events.push(event)
    tell({ event })
    return event
  }
  let turn = Promise.resolve()

  return {
    async info() {
      return {
        companion: { id: 'demo', name: 'Mossling', accent: '#7fc8a0', avatar: null },
        user_name: 'You',
        commands: COMMANDS.map(([name, args, about]) => ({ name, args, about })),
      }
    },
    async page(before = Infinity) {
      if (before !== Infinity) await wait(350)
      const older = events.filter((e) => e.id < before)
      return { events: older.slice(-40), more: older.length > 40 }
    },
    stream(after, onItem, signal) {
      listeners.add(onItem)
      events.filter((e) => e.id > after).forEach((event) => onItem({ event }))
      onItem({ typing: false, status })
      return new Promise((_, reject) => signal.addEventListener('abort', () => { listeners.delete(onItem); reject(new Error('closed')) }))
    },
    async send({ text: words, image, client_id }) {
      const event = add('user', 'app', [...(image ? [{ type: 'image' } as Part] : []), ...(words ? [text(words)] : [])], client_id)
      turn = turn.then(async () => {
        tell({ typing: true })
        await wait(1600)
        tell({ typing: false })
        add('companion', 'app', [text('I’m sample data, so I can’t really answer yet. When this page is connected to Pulse, your companion’s reply arrives right here.')])
      })
      return event
    },
    async command(line) {
      const [name, arg] = line.slice(1).split(/\s+/, 2)
      await wait(300)
      if (name === 'quiet') return { text: set({ quiet: !status.quiet }).quiet ? 'Quiet mode on. Send /quiet again to turn it back off.' : 'Quiet mode off, heartbeats resumed!' }
      if (name === 'heartbeat' && !arg) {
        set({ heartbeat_running: true })
        await wait(1800)
        set({ heartbeat_running: false, next_heartbeat_in: 30 * 60 })
        add('companion', 'heartbeat', [text('Nothing urgent. I just wondered whether the heron got its fish.')])
        return { text: null }
      }
      if (name === 'status') return { text: 'Pulse status (sample):\n  Heartbeat: every 30m\n  Model: connected\n  Active reminders: 2' }
      if (name === 'tasks') return { text: '📋 Tasks:\n  ☐ 1. Pick a frame for the painting\n  ✅ 2. Water the tomatoes' }
      if (COMMANDS.some(([known]) => known === name)) return { text: `/${name} works once this page is connected to Pulse.` }
      throw new Refused(`I don’t know /${name}. Type / to see the commands.`, 400)
    },
    async settings(change) { return set(change) },
    async media() { throw new Error('no files in the sample') },
  }
}
