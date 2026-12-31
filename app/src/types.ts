// The shapes channels/app.py sends

export type Part =
  | { type: 'text'; text: string }
  | { type: 'image'; media?: string; url?: string }
  | { type: 'voice'; text: string; media?: string }
  | { type: 'sources'; items: { title: string; url: string }[] }
  | { type: 'sticker'; id: string }
  | { type: 'draft'; title: string; version: number; filename?: string; media?: string }
  | { type: 'tools'; names: string[] }

export interface ChatEvent {
  id: number
  author: 'user' | 'companion' | 'system'
  origin: string
  parts: Part[]
  created_at: string
  client_id?: string | null
}

export interface Command {
  name: string
  args: string
  about: string
}

export interface Info {
  companion: { id: string; name: string; accent: string | null; avatar: string | null }
  user_name: string
  commands: Command[]
}

export type AwayMode = 'always' | 'taper' | 'once'

export interface Status {
  llm_available: boolean | null
  next_heartbeat_in: number | null
  away_mode: AwayMode
  telegram_connected: boolean | null
  scheduled_tasks: number
  quiet: boolean
  heartbeat: string
  heartbeat_running: boolean
}

export interface StreamItem {
  event?: ChatEvent
  typing?: boolean
  status?: Status
}

export interface Outgoing {
  client_id: string
  text: string
  image?: string
}

export interface CommandResult {
  text: string | null
  media?: string
}

/** Everything the page needs from a companion, wherever it runs. */
export interface Transport {
  info(): Promise<Info>
  page(before?: number): Promise<{ events: ChatEvent[]; more: boolean }>
  /** Calls onItem until the connection ends, then resolves or rejects. */
  stream(after: number, onItem: (item: StreamItem) => void, signal: AbortSignal): Promise<void>
  send(message: Outgoing): Promise<ChatEvent>
  command(text: string): Promise<CommandResult>
  settings(change: { quiet?: boolean; away_mode?: AwayMode }): Promise<Status>
  media(name: string): Promise<Blob>
}

/** The companion answered, and said no. Trying again won't help. */
export class Refused extends Error {
  constructor(message: string, readonly status: number) {
    super(message)
  }
}
