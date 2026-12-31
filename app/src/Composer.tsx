import { useEffect, useMemo, useRef, useState } from 'react'
import { Icon } from './icons'
import { storage } from './storage'
import type { Command } from './types'

const DRAFT = 'pulse.draft'
const MAX_SIDE = 1568

/** Phone photos are huge; the model sees no more than this anyway. */
async function shrink(file: File): Promise<string> {
  const bitmap = await createImageBitmap(file)
  const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height))
  const canvas = document.createElement('canvas')
  canvas.width = Math.round(bitmap.width * scale)
  canvas.height = Math.round(bitmap.height * scale)
  const context = canvas.getContext('2d')!
  context.fillStyle = '#fff' // JPEG has no transparency
  context.fillRect(0, 0, canvas.width, canvas.height)
  context.drawImage(bitmap, 0, 0, canvas.width, canvas.height)
  bitmap.close()
  return canvas.toDataURL('image/jpeg', 0.88)
}

interface Props {
  name: string
  commands: Command[]
  big: boolean
  setBig: (big: boolean) => void
  send: (text: string, image?: string) => void
}

export function Composer({ name, commands, big, setBig, send }: Props) {
  const [text, setText] = useState(() => storage.get(DRAFT) ?? '')
  const [image, setImage] = useState<string>()
  const [problem, setProblem] = useState('')
  const [picked, setPicked] = useState(0)
  const [hidden, setHidden] = useState(false)
  const box = useRef<HTMLTextAreaElement>(null)
  const files = useRef<HTMLInputElement>(null)

  useEffect(() => storage.set(DRAFT, text), [text])
  useEffect(() => {
    const el = box.current!
    el.style.height = 'auto'
    if (!big) el.style.height = `${el.scrollHeight}px`
  }, [text, big])

  const matches = useMemo(() => {
    const typed = /^\/(\w*)$/.exec(text)
    return typed && !hidden ? commands.filter((c) => c.name.startsWith(typed[1].toLowerCase())) : []
  }, [text, commands, hidden])
  useEffect(() => setPicked(0), [matches.length])

  const type = (value: string) => { setText(value); setHidden(false) }

  const submit = (value = text) => {
    if (!value.trim() && !image) return
    send(value.trim(), image)
    setText('')
    setImage(undefined)
    setProblem('')
    setBig(false)
    box.current?.focus()
  }

  const choose = (command: Command) => {
    // Commands that can't run without more words wait for them
    if (command.name === 'remind') { type('/remind '); box.current?.focus() } else submit(`/${command.name}`)
  }

  const attach = async (file?: File | null) => {
    if (!file) return
    setProblem('')
    try {
      setImage(await shrink(file))
    } catch {
      setProblem('That picture couldn’t be opened. JPEG and PNG work.')
    }
  }

  const keys = (e: React.KeyboardEvent) => {
    if (e.nativeEvent.isComposing) return
    if (matches.length) {
      const step = { ArrowDown: 1, ArrowUp: -1 }[e.key]
      if (step) { e.preventDefault(); return setPicked((picked + step + matches.length) % matches.length) }
      if (e.key === 'Tab') { e.preventDefault(); return type(`/${matches[picked].name} `) }
      if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); return choose(matches[picked]) }
      if (e.key === 'Escape') return setHidden(true)
    }
    // On a phone, and when writing full screen, Enter starts a new line
    const typing = big || matchMedia('(pointer: coarse)').matches
    if (e.key === 'Enter' && !e.shiftKey && (!typing || e.ctrlKey || e.metaKey)) { e.preventDefault(); submit() }
    if (e.key === 'Escape' && big) setBig(false)
  }

  return (
    <div className="dock">
      <div className="wide">
        {matches.length > 0 && (
          <div className="menu" role="listbox" aria-label="Commands">
            {matches.map((c, i) => (
              <button key={c.name} role="option" aria-selected={i === picked} onClick={() => choose(c)}>
                <b>/{c.name}</b><span>{c.about}</span>
              </button>
            ))}
          </div>
        )}
        {problem && <p className="problem" role="alert">{problem}</p>}
        <div className="box">
          {image && (
            <div className="attached">
              <img src={image} alt="Picture to send" />
              <button className="round" aria-label="Remove picture" onClick={() => setImage(undefined)}><Icon name="close" /></button>
            </div>
          )}
          <textarea
            ref={box}
            value={text}
            placeholder={`Write to ${name}`}
            aria-label={`Write to ${name}`}
            onChange={(e) => type(e.target.value)}
            onKeyDown={keys}
            onPaste={(e) => {
              const file = [...e.clipboardData.files].find((f) => f.type.startsWith('image/'))
              if (file) { e.preventDefault(); attach(file) }
            }}
          />
          <div className="tools">
            <button className="round" aria-label="Add a picture" onClick={() => files.current?.click()}><Icon name="image" /></button>
            <button className="round" aria-label="Commands" onClick={() => { type('/'); box.current?.focus() }} disabled={!!text}><Icon name="slash" /></button>
            <button className="round" aria-label={big ? 'Smaller writing box' : 'Write full screen'} onClick={() => { setBig(!big); box.current?.focus() }}>
              <Icon name={big ? 'shrink' : 'expand'} />
            </button>
            <button className="round send" aria-label="Send" onClick={() => submit()} disabled={!text.trim() && !image}><Icon name="send" /></button>
          </div>
          <input ref={files} type="file" accept="image/*" hidden onChange={(e) => { attach(e.target.files?.[0]); e.target.value = '' }} />
        </div>
      </div>
    </div>
  )
}
