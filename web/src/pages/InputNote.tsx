import { Activity, ArrowRight, ChevronsUpDown, Clipboard, Upload, User } from 'lucide-react'
import { useEffect, useMemo, useRef, useState } from 'react'
import type { Meta } from '../types'
import { ICON, cx, sha256, shortHash } from '../lib'
import { api } from '../api'
import { Button, Card, PageHeader, Spinner, Tabs } from '../components/ui'

type Src = 'demo' | 'paste' | 'upload'

export function InputNote({ meta, mode, busy, error, onAnalyze }: {
  meta: Meta; mode: string; busy: boolean; error: string | null
  onAnalyze: (text: string, label: string, source: string) => void
}) {
  const [src, setSrc] = useState<Src>('demo')
  const [demo, setDemo] = useState(meta.demos[0]?.id ?? '')
  const [pasted, setPasted] = useState('')
  const [upload, setUpload] = useState<{ name: string; text: string } | null>(null)
  const [hashEntry, setHashEntry] = useState<{ text: string; hash: string }>({ text: '', hash: '' })
  const [timer, setTimer] = useState<{ start: number; now: number } | null>(null)
  const [reading, setReading] = useState(false)
  const [fileError, setFileError] = useState<string | null>(null)
  const fileRef = useRef<HTMLInputElement>(null)

  async function readFile(f: File) {
    setFileError(null)
    const ext = f.name.toLowerCase().split('.').pop()
    if (ext !== 'txt' && ext !== 'docx' && ext !== 'pdf') {
      setFileError('Unsupported file type: upload a .txt, .docx or .pdf file.'); return
    }
    setReading(true)
    try { setUpload(await api.extract(f)) } catch (e) { setFileError((e as Error).message) } finally { setReading(false) }
  }
  const d = meta.demos.find(x => x.id === demo)

  const text = src === 'demo' ? d?.text ?? '' : src === 'paste' ? pasted : upload?.text ?? ''
  const label = src === 'demo' ? d?.name ?? 'Demo patient' : src === 'paste' ? 'Pasted note' : upload?.name ?? 'Uploaded note'
  const source = { demo: 'Synthetic demo patient', paste: 'Pasted note', upload: 'Uploaded file' }[src]
  const stats = useMemo(() => text ? `${text.split('\n').length} lines · ${text.length.toLocaleString()} chars` : 'No note yet', [text])
  const hash = text && hashEntry.text === text ? hashEntry.hash : ''
  const elapsed = busy && timer ? Math.max(0, Math.round((timer.now - timer.start) / 1000)) : 0

  useEffect(() => {
    if (!text) return
    let live = true
    sha256(text).then(h => { if (live) setHashEntry({ text, hash: h }) })
    return () => { live = false }
  }, [text])
  useEffect(() => {
    if (!busy) return
    const id = setInterval(() => {
      const now = Date.now()
      setTimer(t => (t ? { ...t, now } : { start: now, now }))
    }, 1000)
    return () => clearInterval(id)
  }, [busy])

  return (
    <div className="mx-auto max-w-[1320px]">
      <PageHeader title="Med Input" right={src === 'demo' && (
        <label className="relative flex h-11 items-center gap-2 rounded-md border border-line-strong bg-surface pl-3 pr-8 text-sm">
          <span className="text-muted">Patient:</span>
          <select value={demo} onChange={e => setDemo(e.target.value)} aria-label="Demo patient"
            className="appearance-none bg-transparent font-medium text-ink outline-none cursor-pointer">
            {meta.demos.map(x => <option key={x.id} value={x.id}>{x.name}</option>)}
          </select>
          <ChevronsUpDown size={14} className="pointer-events-none absolute right-2.5 text-muted" />
        </label>
      )} />
      <Tabs<Src> value={src} onChange={setSrc} items={[
        { id: 'demo', label: 'Demo Patient', icon: <User size={14} strokeWidth={1.75} /> },
        { id: 'paste', label: 'Paste Note', icon: <Clipboard size={14} strokeWidth={1.75} /> },
        { id: 'upload', label: 'Upload File', icon: <Upload size={14} strokeWidth={1.75} /> },
      ]} />

      <Card className="mt-6 overflow-hidden">
        <div className="flex items-center justify-between border-b border-line px-4 py-2.5">
          <div className="eyebrow flex items-center gap-2">
            <span className={cx('size-1.5 rounded-full', text ? 'bg-ok' : 'bg-faint')} />
            Source document · raw plaintext
            {src === 'demo' && <span className="normal-case tracking-normal text-faint">· synthetic, fictional patient</span>}
            {src === 'upload' && upload && <span className="normal-case tracking-normal text-faint">· {upload.name} · editable, check the text before analysis</span>}
          </div>
          <div className="flex items-center gap-4">
            <span className="meta">UTF-8</span>
            {src === 'paste' && pasted && <button onClick={() => setPasted('')} className="meta hover:text-ink cursor-pointer">Clear</button>}
            {src === 'upload' && upload && <button onClick={() => { setUpload(null); setFileError(null) }} className="meta hover:text-ink cursor-pointer">Clear</button>}
          </div>
        </div>

        {src === 'demo' && (
          <pre className="scroll-thin h-[400px] overflow-auto whitespace-pre-wrap px-4 py-4 font-sans text-sm leading-[1.75] text-ink-2">{text}</pre>
        )}
        {src === 'paste' && (
          <textarea aria-label="Discharge summary text" value={pasted} onChange={e => setPasted(e.target.value)} placeholder="Paste a discharge summary…"
            className="scroll-thin block h-[400px] w-full resize-y bg-transparent px-4 py-4 text-sm leading-[1.75] text-ink-2 outline-none placeholder:text-faint" />
        )}
        {src === 'upload' && (upload ? (
          <textarea aria-label={`Text read from ${upload.name} — check and correct before analysis`} value={upload.text}
            onChange={e => setUpload({ ...upload, text: e.target.value })}
            className="scroll-thin block h-[400px] w-full resize-y bg-transparent px-4 py-4 text-sm leading-[1.75] text-ink-2 outline-none" />
        ) : (
          <button onClick={() => fileRef.current?.click()}
            onDragOver={e => e.preventDefault()}
            onDrop={async e => {
              e.preventDefault()
              const f = e.dataTransfer.files[0]
              if (f) await readFile(f)
            }}
            className="flex h-[400px] w-full flex-col items-center justify-center gap-2 text-muted hover:text-ink cursor-pointer">
            {reading ? <Spinner /> : <Upload size={22} strokeWidth={1.5} />}
            <span className="text-sm">{reading ? 'Reading file…' : 'Drop a .txt, .docx or .pdf file or click to choose'}</span>
            <span className="meta">Read on this device · digital PDFs only (no scans yet)</span>
            {fileError && <span role="alert" className="mt-2 rounded-md border border-critical-line bg-critical-soft px-3 py-1.5 text-sm text-critical">{fileError}</span>}
          </button>
        ))}
        <input ref={fileRef} type="file" hidden
          accept=".txt,.docx,.pdf,text/plain,application/pdf,application/vnd.openxmlformats-officedocument.wordprocessingml.document"
          onChange={async e => {
            const f = e.target.files?.[0]
            if (f) await readFile(f)
            e.target.value = ''  // picking the same file again after Clear must work
          }} />

        <div className="flex items-center justify-between gap-4 border-t border-line px-4 py-3">
          <div className="meta flex flex-wrap items-center gap-x-2">
            <span>{stats}</span><span className="text-faint">·</span><span>Local analysis</span>
            <span className="text-faint">·</span><span className="text-faint">no network calls</span>
          </div>
          <Button kind="primary" className="h-11 px-5" disabled={!text.trim() || busy}
            onClick={() => { const now = Date.now(); setTimer({ start: now, now }); onAnalyze(text, label, source) }}
            icon={busy ? <Spinner /> : <Activity {...ICON} />}>
            {busy ? `Analyzing… ${elapsed}s` : <>Analyze Note <ArrowRight size={15} strokeWidth={1.75} /></>}
          </Button>
        </div>
      </Card>

      {busy && (
        <p className="mt-3 text-sm text-muted">
          Reading the note on this device and checking every medication pair against DrugBank and DDInter.
          {mode !== 'rules' && ' With the local LLM this takes about a minute.'}
        </p>
      )}
      {error && <p role="alert" className="mt-3 rounded-md border border-critical-line bg-critical-soft px-3 py-2 text-sm text-critical">{error}</p>}
      {!meta.llm_online && mode !== 'rules' && (
        <p className="mt-3 rounded-md border border-hold-line bg-hold-soft px-3 py-2 text-sm text-hold">
          Local LLM is offline — Athena will fall back to rules-only extraction. Start Ollama for hybrid mode.
        </p>
      )}

      <div className="mt-4 flex items-center justify-between px-1">
        <span className="meta">Engine: <span className="text-ink-2">Athena {meta.version} · {meta.modes[mode]}{mode !== 'rules' ? ` · ${meta.model}` : ''}</span></span>
        {hash && <span className="meta">Note SHA-256: <span className="font-mono text-ink-2">{shortHash(hash)}</span></span>}
      </div>
    </div>
  )
}
