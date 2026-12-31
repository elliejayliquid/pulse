import { Fragment, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react'
import { Composer } from './Composer'
import { Controls, heartbeatText } from './Controls'
import { Icon } from './icons'
import { Message, Picture, Rich } from './Message'
import type { Transport } from './types'
import { useChat, type Chat } from './useChat'

const dayOf = (iso: string) => new Date(iso).toDateString()

function dayName(iso: string): string {
  const date = new Date(iso)
  const now = new Date()
  const yesterday = new Date(now)
  yesterday.setDate(now.getDate() - 1)
  if (date.toDateString() === now.toDateString()) return 'Today'
  if (date.toDateString() === yesterday.toDateString()) return 'Yesterday'
  return date.toLocaleDateString([], {
    weekday: 'long', day: 'numeric', month: 'long',
    ...(date.getFullYear() !== now.getFullYear() && { year: 'numeric' }),
  })
}

/** Stays at the newest message unless you've scrolled up, and keeps your
 *  place when older messages load above it. */
function useScroll(chat: Chat) {
  const log = useRef<HTMLDivElement>(null)
  const atEnd = useRef(true)
  const before = useRef({ first: 0, height: 0 })
  const [away, setAway] = useState(false)
  const [unread, setUnread] = useState(false)
  const first = chat.events[0]?.id ?? 0
  const last = chat.events.at(-1)?.id ?? 0

  const toEnd = useCallback(() => {
    log.current!.scrollTop = log.current!.scrollHeight
  }, [])

  useLayoutEffect(() => {
    const el = log.current
    if (!el) return
    if (atEnd.current) toEnd()
    else if (before.current.first && first < before.current.first) el.scrollTop += el.scrollHeight - before.current.height
    before.current = { first, height: el.scrollHeight }
  })

  useEffect(() => {
    if (!atEnd.current) setUnread(true)
  }, [last])

  // Pictures finishing, or the keyboard opening, mustn't push the end out of view
  useEffect(() => {
    const el = log.current
    if (!el) return
    const watch = new ResizeObserver(() => { if (atEnd.current) toEnd() })
    watch.observe(el)
    watch.observe(el.firstElementChild!)
    return () => watch.disconnect()
  }, [chat.loaded, toEnd])

  const onScroll = () => {
    const el = log.current!
    atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80
    before.current.height = el.scrollHeight
    setAway(!atEnd.current)
    if (atEnd.current) setUnread(false)
    if (el.scrollTop < 600) chat.loadOlder()
  }
  return { log, onScroll, away, unread, toEnd, follow: () => { atEnd.current = true } }
}

export function App({ transport }: { transport: Transport }) {
  const chat = useChat(transport)
  const { info, events, notes, waiting } = chat
  const [big, setBig] = useState(false)
  const [controls, setControls] = useState(false)
  const scroll = useScroll(chat)

  useEffect(() => {
    if (!info) return
    document.title = info.companion.name
    if (/^#[0-9a-f]{6}$/i.test(info.companion.accent ?? '')) {
      document.documentElement.style.setProperty('--accent', info.companion.accent)
    }
  }, [info])

  // A long conversation may not fill a tall window with its first page
  useEffect(() => {
    const el = scroll.log.current
    if (el && chat.more && el.scrollHeight <= el.clientHeight) chat.loadOlder()
  }, [events.length, chat, scroll.log])

  if (chat.refused) return <Locked />
  if (!info) return <div className="empty">{chat.loaded ? '' : 'Looking for your companion…'}</div>

  const { name, avatar } = info.companion
  const notesAfter = (from: number, to: number) => notes.filter((n) => n.after >= from && n.after < to).map((note) => (
    <div key={note.id} className="note wide">
      <header><b>{note.command}</b><button className="round" aria-label="Dismiss" onClick={() => chat.dismissNote(note.id)}><Icon name="close" /></button></header>
      <p>{note.text}</p>
      {note.media && <Picture transport={transport} name={note.media} />}
    </div>
  ))

  return (
    <div className={big ? 'app big' : 'app'}>
      <header className="top">
        {avatar ? <img className="avatar" src={avatar} alt="" /> : <span className="avatar" aria-hidden="true">{name.slice(0, 1)}</span>}
        <h1>{name}</h1>
        <button className={chat.status?.quiet ? 'beat quiet' : 'beat'} onClick={() => setControls(true)}>
          <span>{chat.connected ? heartbeatText(chat.status) : 'Reconnecting…'}</span><Icon name="heart" />
        </button>
      </header>

      <div className="log" ref={scroll.log} onScroll={scroll.onScroll}>
        <div>
          {chat.more ? <p className="day">Loading older messages…</p>
            : events.length > 0 && <p className="day">This is where it all began</p>}
          {!events.length && !waiting.length && <p className="empty">Say hello to {name}.</p>}
          {events.map((event, i) => (
            <Fragment key={event.id}>
              {(i === 0 || dayOf(events[i - 1].created_at) !== dayOf(event.created_at)) && <h2 className="day">{dayName(event.created_at)}</h2>}
              <Message event={event} info={info} transport={transport} />
              {notesAfter(event.id, events[i + 1]?.id ?? Infinity)}
            </Fragment>
          ))}
          {!events.length && notesAfter(0, Infinity)}
          {waiting.map((message) => (
            <article key={message.client_id} className="message mine waiting"><div className="wide">
              <header><b>{info.user_name || 'You'}</b>
                <span className="origin"><Icon name="clock" />{message.error ?? (chat.connected ? 'Sending' : 'Will send when Pulse is back')}</span>
                {message.error && <button onClick={() => chat.dropWaiting(message.client_id)}>Remove</button>}
              </header>
              {message.image && <img className="picture" src={message.image} alt="Picture to send" />}
              <Rich text={message.text} />
            </div></article>
          ))}
          <div role="status">{chat.typing && <p className="typing wide">{name} is thinking<i /><i /><i /></p>}</div>
        </div>
      </div>

      {scroll.away && !big && (
        <div className="jump"><button onClick={scroll.toEnd}><Icon name="down" />{scroll.unread ? 'New messages' : 'Latest'}</button></div>
      )}
      <Composer name={name} commands={info.commands} big={big} setBig={setBig}
        send={(text, image) => { scroll.follow(); chat.send(text, image) }} />
      {controls && <Controls chat={chat} close={() => setControls(false)} />}
    </div>
  )
}

export function Locked() {
  return (
    <div className="empty">
      <h1>This page needs your private link</h1>
      <p>Pulse saves it as <code>app_link.txt</code> in your companion’s data folder. Open that link once and this browser will remember it.</p>
    </div>
  )
}
