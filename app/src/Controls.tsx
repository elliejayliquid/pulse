import { useEffect, useRef, useState } from 'react'
import { Icon } from './icons'
import type { AwayMode, Status } from './types'
import type { Chat } from './useChat'

const MODES: [AwayMode, string, string][] = [
  ['always', 'Keep going', 'Heartbeats keep their usual rhythm while you’re away.'],
  ['taper', 'Slow down', 'Each unanswered heartbeat waits twice as long as the last.'],
  ['once', 'Just once', 'One heartbeat after you go quiet, then none until you write.'],
]

/** "Next heartbeat in 12 min", in the words the header and panel share. */
export function heartbeatText(status: Status | null): string {
  if (!status) return ''
  if (status.heartbeat_running) return 'Heartbeat running now'
  if (status.quiet) return 'Quiet mode is on'
  if (status.heartbeat.startsWith('waiting')) return 'Next heartbeat after you write'
  if (status.next_heartbeat_in === null) return `Heartbeat ${status.heartbeat}`
  const minutes = Math.round(status.next_heartbeat_in / 60)
  return minutes < 1 ? 'Next heartbeat any moment' : `Next heartbeat in ${minutes} min`
}

export function Controls({ chat, close }: { chat: Chat; close: () => void }) {
  const { status, info, connected } = chat
  const [problem, setProblem] = useState('')
  const panel = useRef<HTMLDialogElement>(null)
  useEffect(() => { panel.current?.showModal() }, [])

  const change = async (settings: Parameters<Chat['change']>[0]) => {
    setProblem('')
    try {
      await chat.change(settings)
    } catch {
      setProblem('That didn’t reach Pulse. Try again once you’re connected.')
    }
  }
  const run = (command: string) => { close(); chat.run(command) }

  return (
    <dialog ref={panel} className="controls" onClose={close} onClick={(e) => { if (e.target === panel.current) close() }} aria-labelledby="controls-title">
      <div className="inner">
        <header><h2 id="controls-title">{info?.companion.name}’s heartbeats</h2>
          <button className="round" aria-label="Close" onClick={close}><Icon name="close" /></button></header>
        {!status || !connected ? <p>Pulse can’t be reached right now, so the controls are resting too.</p> : <>
          <p className="next">{heartbeatText(status)}</p>
          <button className="main" disabled={status.heartbeat_running} onClick={() => run('/heartbeat')}>Run one now</button>
          <label className="switch">
            <span><b>Quiet mode</b><small>No messages unless you write first. Reminders still arrive.</small></span>
            <input type="checkbox" role="switch" checked={status.quiet} onChange={(e) => change({ quiet: e.target.checked })} />
          </label>
          <fieldset><legend>While you’re away</legend>
            {MODES.map(([mode, name, about]) => (
              <label key={mode}>
                <input type="radio" name="away" checked={status.away_mode === mode} onChange={() => change({ away_mode: mode })} />
                <span><b>{name}</b><small>{about}</small></span>
              </label>
            ))}
          </fieldset>
          {problem && <p className="problem" role="alert">{problem}</p>}
          <dl>
            <dt>Model</dt><dd>{status.llm_available === false ? 'Not reachable' : 'Connected'}</dd>
            <dt>Telegram</dt><dd>{status.telegram_connected === null ? 'Not set up' : status.telegram_connected ? 'Connected' : 'Disconnected'}</dd>
            <dt>Reminders</dt><dd>{status.scheduled_tasks} active</dd>
          </dl>
        </>}
      </div>
    </dialog>
  )
}
