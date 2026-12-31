import { memo, useEffect, useState } from 'react'
import Markdown from 'react-markdown'
import remarkBreaks from 'remark-breaks'
import remarkGfm from 'remark-gfm'
import { Icon } from './icons'
import type { ChatEvent, Info, Part, Transport } from './types'

const ORIGINS: Record<string, string> = {
  telegram: 'via Telegram', heartbeat: 'Heartbeat', reminder: 'Reminder', dev_tick: 'Dev session',
}

export const Rich = ({ text }: { text: string }) => (
  <Markdown
    remarkPlugins={[remarkGfm, remarkBreaks]}
    components={{
      a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer">{children}</a>,
      // Loading a remote picture would tell its host that you read this
      img: ({ src, alt }) => <a href={typeof src === 'string' ? src : undefined} target="_blank" rel="noreferrer">{alt || 'Picture'}</a>,
      table: ({ children }) => <div className="scroll"><table>{children}</table></div>,
    }}
  >
    {text}
  </Markdown>
)

/** A stored file as an object URL; null while loading, '' if it's gone. */
function useMedia(transport: Transport, name?: string) {
  const [url, setUrl] = useState<string | null>(name ? null : '')
  useEffect(() => {
    if (!name) return
    let made = ''
    let live = true
    transport.media(name).then(
      (blob) => { if (live) setUrl((made = URL.createObjectURL(blob))) },
      () => { if (live) setUrl('') },
    )
    return () => { live = false; URL.revokeObjectURL(made) }
  }, [transport, name])
  return url
}

export function Picture({ transport, name }: { transport: Transport; name?: string }) {
  const url = useMedia(transport, name)
  if (url === null) return <div className="picture loading" />
  if (!url) return <p className="aside">A picture that wasn’t kept for the app</p>
  return <a href={url} target="_blank" rel="noreferrer"><img className="picture" src={url} alt="Shared picture" /></a>
}

function Voice({ transport, part }: { transport: Transport; part: Extract<Part, { type: 'voice' }> }) {
  const url = useMedia(transport, part.media)
  return (
    <div className="voice">
      {url && <audio controls preload="metadata" src={url} />}
      <p>{part.text}</p>
    </div>
  )
}

function Draft({ transport, part }: { transport: Transport; part: Extract<Part, { type: 'draft' }> }) {
  const url = useMedia(transport, part.media)
  const label = <><Icon name="file" /><span><b>{part.title}</b><small>Draft, version {part.version}</small></span></>
  return url ? <a className="draft" href={url} download={part.filename}>{label}</a> : <div className="draft">{label}</div>
}

function PartView({ part, transport }: { part: Part; transport: Transport }) {
  switch (part.type) {
    case 'text': return <Rich text={part.text} />
    case 'voice': return <Voice transport={transport} part={part} />
    case 'draft': return <Draft transport={transport} part={part} />
    case 'image':
      return part.url && /^https?:/.test(part.url)
        ? <p><a href={part.url} target="_blank" rel="noreferrer">Picture from the web</a></p>
        : <Picture transport={transport} name={part.media} />
    case 'sources': {
      const links = part.items.filter((s) => /^https?:/.test(s.url))
      return links.length > 0 && (
        <details>
          <summary>{links.length} {links.length === 1 ? 'source' : 'sources'}</summary>
          <ul>{links.map((s) => (
            <li key={s.url}><a href={s.url} target="_blank" rel="noreferrer">{s.title || s.url}</a></li>
          ))}</ul>
        </details>
      )
    }
    case 'sticker': return <p className="aside">A sticker, which only Telegram can show</p>
    case 'tools':
      return <details><summary>Used {part.names.length === 1 ? part.names[0] : `${part.names.length} tools`}</summary>{part.names.length > 1 && part.names.join(', ')}</details>
  }
}

export const clock = (iso: string) => new Date(iso).toLocaleTimeString([], { hour: 'numeric', minute: '2-digit' })

export const Message = memo(({ event, info, transport }: { event: ChatEvent; info: Info; transport: Transport }) => {
  const [copied, setCopied] = useState(false)
  const text = event.parts.flatMap((p) => (p.type === 'text' ? [p.text] : [])).join('\n')
  if (event.author === 'system') return <div className="system wide"><Rich text={text} /></div>
  const mine = event.author === 'user'
  const copy = async () => {
    await navigator.clipboard.writeText(text)
    setCopied(true)
    setTimeout(() => setCopied(false), 1500)
  }
  return (
    <article className={mine ? 'message mine' : 'message'}>
      <div className="wide">
        <header>
          <b>{mine ? info.user_name || 'You' : info.companion.name}</b>
          <time dateTime={event.created_at}>{clock(event.created_at)}</time>
          {ORIGINS[event.origin] && <span className={`origin ${event.origin}`}>{ORIGINS[event.origin]}</span>}
        </header>
        {event.parts.map((part, i) => <PartView key={i} part={part} transport={transport} />)}
        {!mine && text && navigator.clipboard && (
          <button className="copy" onClick={copy}><Icon name="copy" />{copied ? 'Copied' : 'Copy'}</button>
        )}
      </div>
    </article>
  )
})
