import { FilePlus2, Printer } from 'lucide-react'
import { useCallback, useEffect, useRef, useState } from 'react'
import { api } from './api'
import { Sidebar } from './components/Sidebar'
import { CaseSummary } from './components/CaseSummary'
import { Button, Spinner } from './components/ui'
import { ACTIONABLE, RECON_TYPES, SIDEBAR_W, TRIAGE_TYPES, initials, type Page } from './lib'
import { Analytics } from './pages/Analytics'
import { AuditSystem } from './pages/AuditSystem'
import { InputNote } from './pages/InputNote'
import { MedDiff } from './pages/MedDiff'
import { Medications } from './pages/Medications'
import { Triage } from './pages/Triage'
import type { Analysis, Finding, Meta, Reviewer } from './types'

function stored<T>(key: string, fallback: T): T {
  try { const v = localStorage.getItem(key); return v ? (JSON.parse(v) as T) : fallback } catch { return fallback }
}
function store(key: string, v: unknown) { try { localStorage.setItem(key, JSON.stringify(v)) } catch { /* private mode */ } }

export default function App() {
  const [meta, setMeta] = useState<Meta | null>(null)
  const [metaError, setMetaError] = useState<string | null>(null)
  const [page, setPage] = useState<Page>('input')
  const pageRef = useRef(page)
  useEffect(() => { pageRef.current = page }, [page])
  const [theme, setTheme] = useState<'light' | 'dark'>(() => (document.documentElement.dataset.theme as 'light' | 'dark') || 'light')
  const [reviewer, setReviewerState] = useState<Reviewer>(() => stored('athena-reviewer', { name: '', role: '' }))
  const [mode, setModeState] = useState<string>(() => stored('athena-mode', 'hybrid'))
  const [analysis, setAnalysis] = useState<Analysis | null>(null)
  const [note, setNote] = useState<{ text: string; label: string; source: string; at: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const [correcting, setCorrecting] = useState(false)
  const [correctedHash, setCorrectedHash] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [llmOnline, setLlmOnline] = useState(false)
  const [auditKey, setAuditKey] = useState(0)
  const [inputKey, setInputKey] = useState(0)  // bumped to remount Med Input empty
  const [confirmNew, setConfirmNew] = useState(false)
  const [collapsed, setCollapsedState] = useState<boolean>(() => stored('athena-sidebar-collapsed', false))
  const setCollapsed = (c: boolean) => { setCollapsedState(c); store('athena-sidebar-collapsed', c) }

  useEffect(() => { api.meta().then(m => { setMeta(m); setLlmOnline(m.llm_online) }).catch(e => setMetaError(String(e.message ?? e))) }, [])
  useEffect(() => {
    const id = setInterval(() => api.status().then(s => setLlmOnline(s.llm_online)).catch(() => {}), 15000)
    return () => clearInterval(id)
  }, [])
  useEffect(() => {  // Cmd/Ctrl + B toggles the sidebar, as in Claude
    const h = (e: KeyboardEvent) => {
      const t = e.target as HTMLElement
      if (t.isContentEditable || t.closest('input,textarea,select')) return  // Ctrl+B moves the cursor in macOS fields
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault()
        setCollapsedState(c => { store('athena-sidebar-collapsed', !c); return !c })
      }
    }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [])
  useEffect(() => {
    document.documentElement.dataset.theme = theme
    try { localStorage.setItem('athena-theme', theme) } catch { /* ignore */ }
  }, [theme])

  const setReviewer = (r: Reviewer) => { setReviewerState(r); store('athena-reviewer', r) }
  const setMode = (m: string) => { setModeState(m); store('athena-mode', m) }

  const runAnalysis = useCallback(async (text: string, label: string, source: string, prior?: string) => {
    setBusy(true); setError(null); setCorrectedHash(null)
    try {
      const a = await api.analyze(text, mode, prior)
      setAnalysis(a)
      setNote({ text: a.text, label, source, at: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }) })
      if (!prior && pageRef.current === 'input') setPage('triage')  // don't pull the user off another page
    } catch (e) {
      setError(`Analysis failed: ${(e as Error).message}`)
    } finally { setBusy(false) }
  }, [mode])

  // Clears the loaded case and returns to an empty Med Input. Decisions are already in the audit log,
  // so re-analysing the same note restores them.
  const startNewNote = useCallback(() => {
    setConfirmNew(false)
    setAnalysis(null); setNote(null); setError(null); setCorrectedHash(null)
    setInputKey(k => k + 1)
    setPage('input')
  }, [])

  const decide = useCallback(async (f: Finding, action: 'confirm' | 'override', reason?: string, comment?: string) => {
    if (!analysis) return
    const hash = analysis.report.meta.report_hash
    // Throws on failure; the caller shows the error next to the buttons.
    const r = await api.decide({ report_hash: hash, finding_id: f.id, reviewer: reviewer.name, action,
      reason_code: reason ?? null, comment: comment ?? null })
    // Functional update guarded by the report hash: a late response never touches a newer analysis.
    setAnalysis(cur => (cur && cur.report.meta.report_hash === hash ? { ...cur, decisions: r.decisions } : cur))
    setAuditKey(k => k + 1)
  }, [analysis, reviewer.name])

  const correctMedications = useCallback(async (meds: any[], comment?: string) => {
    if (!analysis) return
    const hash = analysis.report.meta.report_hash
    setCorrecting(true)
    try {
      const updated = await api.correct({
        report_hash: hash,
        reviewer: reviewer.name,
        medications: meds,
        comment: comment ?? null,
        text: note?.text ?? null,
      })
      setAnalysis(cur => (cur && cur.report.meta.report_hash === hash ? updated : cur))
      setCorrectedHash(updated.report.meta.report_hash)
      setAuditKey(k => k + 1)
    } finally {
      setCorrecting(false)
    }
  }, [analysis, reviewer.name, note?.text])

  if (metaError) return (
    <div className="grid h-full place-items-center p-8 text-center">
      <div><div className="text-lg font-semibold text-ink">Cannot reach the local Athena server</div>
        <p className="mt-2 text-sm text-muted">Start it with <code className="font-mono">python app/server.py</code>, then reload. ({metaError})</p></div>
    </div>
  )
  if (!meta) return <div className="grid h-full place-items-center text-muted"><Spinner size={20} /></div>

  const pending = (types: Set<string>) =>
    analysis ? analysis.report.findings.filter(f => types.has(f.type) && ACTIONABLE(f) && !analysis.decisions[f.id]).length : 0
  const undecided = analysis ? analysis.report.findings.filter(f => ACTIONABLE(f) && !analysis.decisions[f.id]).length : 0
  const requestNewNote = () => (undecided > 0 ? setConfirmNew(true) : startNewNote())

  return (
    <>
    <div className="min-h-full print:hidden">
      <a href="#main" className="skip-link">Skip to content</a>
      <Sidebar collapsed={collapsed} setCollapsed={setCollapsed} page={page} setPage={setPage} version={meta.version} reviewer={reviewer} setReviewer={setReviewer}
        theme={theme} toggleTheme={() => setTheme(t => (t === 'dark' ? 'light' : 'dark'))} hasReport={!!analysis}
        badges={{ triage: pending(TRIAGE_TYPES), diff: pending(RECON_TYPES) }} />
      <div className="transition-[padding] duration-200" style={{ paddingLeft: collapsed ? SIDEBAR_W.closed : SIDEBAR_W.open }}>
        <header className="sticky top-0 z-10 flex h-[68px] items-center justify-between border-b border-line bg-surface/90 px-6 backdrop-blur lg:px-8">
          <div className="meta truncate">
            {note && page !== 'input' && page !== 'audit' ? <>{note.source} · <span className="text-ink-2">{note.label}</span> · analyzed {note.at}</> : null}
          </div>
          <div className="flex items-center gap-3">
          {analysis && (
            <Button onClick={requestNewNote} disabled={busy || correcting} title="Clear this case and start a new note"
              icon={<FilePlus2 size={15} strokeWidth={1.75} aria-hidden />}>New note</Button>
          )}
          {analysis && note && page !== 'input' && (
            <button onClick={() => window.print()} title="Print or save as PDF"
              className="inline-flex h-10 items-center gap-1.5 rounded-md border border-line-strong bg-surface px-3.5 text-sm font-medium text-ink hover:bg-surface-2 cursor-pointer">
              <Printer size={15} strokeWidth={1.75} aria-hidden />Print summary
            </button>
          )}
          <div role="img" aria-label={reviewer.name ? `Reviewer ${reviewer.name}` : 'No reviewer set'}
            title={reviewer.name ? `${reviewer.name} · ${reviewer.role}` : 'No reviewer set'}
            className="grid size-10 place-items-center rounded-full bg-accent text-sm font-semibold text-accent-ink">
            {reviewer.name ? initials(reviewer.name) : '?'}
          </div>
          </div>
        </header>
        <main id="main" tabIndex={-1} className="px-6 py-8 outline-none lg:px-8">
          {error && page !== 'input' && (
            <div role="alert" className="mx-auto mb-6 flex max-w-[1320px] items-start justify-between gap-4 rounded-md border border-critical-line bg-critical-soft px-4 py-3 text-sm text-critical">
              <span>{error}</span>
              <button onClick={() => setError(null)} className="font-medium underline cursor-pointer">Dismiss</button>
            </div>
          )}
          {analysis && analysis.report.meta.warnings.length > 0 && page !== 'input' && page !== 'audit' && page !== 'analytics' && (
            <div role="status" className="mx-auto mb-5 max-w-[1320px] rounded-md border border-hold-line bg-hold-soft px-4 py-2.5 text-sm text-hold">
              {analysis.report.meta.warnings.join(' · ')}
            </div>
          )}
          {page === 'input' && <InputNote key={inputKey} meta={{ ...meta, llm_online: llmOnline }} mode={mode} busy={busy} error={error}
            onAnalyze={(t, l, s) => runAnalysis(t, l, s)} />}
          {page === 'triage' && analysis && <Triage key={analysis.report.meta.report_hash} a={analysis} meta={meta} reviewer={reviewer.name} onDecide={decide} />}
          {page === 'diff' && analysis && note && <MedDiff key={analysis.report.meta.report_hash} a={analysis} meta={meta}
            reviewer={reviewer.name} busy={busy} onDecide={decide}
            onPriorList={p => runAnalysis(note.text, `${note.label} + prior list`, note.source, p)} />}
          {page === 'meds' && analysis && note && (
            <Medications key={analysis.report.meta.report_hash} a={analysis} analyzedAt={note.at} reviewer={reviewer.name}
              justCorrected={correctedHash === analysis.report.meta.report_hash}
              onDismissCorrected={() => setCorrectedHash(null)}
              onCorrect={correctMedications} />
          )}
          {page === 'analytics' && <Analytics a={analysis} meta={meta} refreshKey={auditKey} />}
          {page === 'audit' && <AuditSystem meta={meta} mode={mode} setMode={setMode} llmOnline={llmOnline} refreshKey={auditKey} />}
          {page !== 'input' && page !== 'audit' && page !== 'analytics' && !analysis && (
            <div className="mx-auto max-w-md pt-20 text-center text-sm text-muted">Analyze a note first.</div>
          )}
        </main>
      </div>
    </div>
    {confirmNew && <ConfirmNewNote count={undecided} onCancel={() => setConfirmNew(false)} onConfirm={startNewNote} />}
    {analysis && note && (
      <div className="hidden print:block">
        <CaseSummary a={analysis} meta={meta} note={note} reviewer={reviewer} />
      </div>
    )}
    </>
  )
}

function ConfirmNewNote({ count, onCancel, onConfirm }: { count: number; onCancel: () => void; onConfirm: () => void }) {
  const keep = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    keep.current?.focus()  // the safe choice gets focus, so Enter keeps the review going
    const h = (e: KeyboardEvent) => { if (e.key === 'Escape') onCancel() }
    window.addEventListener('keydown', h)
    return () => window.removeEventListener('keydown', h)
  }, [onCancel])
  return (
    <div className="fixed inset-0 z-50 grid place-items-center bg-ink/30 p-4 print:hidden" onClick={onCancel}>
      <div role="alertdialog" aria-modal="true" aria-labelledby="new-note-title" aria-describedby="new-note-desc"
        onClick={e => e.stopPropagation()} className="w-full max-w-md rounded-lg border border-line bg-surface p-6 shadow-xl">
        <h2 id="new-note-title" className="text-base font-semibold text-ink">Start a new note?</h2>
        <p id="new-note-desc" className="mt-2 text-sm text-muted">
          {count} {count === 1 ? 'alert has' : 'alerts have'} not been reviewed yet. Decisions you already made are saved in the
          audit log, but the unreviewed alerts will be closed without a decision.
        </p>
        <div className="mt-6 flex justify-end gap-2">
          <button onClick={onConfirm} className="h-10 rounded-md px-4 text-sm font-medium text-critical hover:bg-critical-soft cursor-pointer">Start new note</button>
          <Button kind="primary" ref={keep} onClick={onCancel}>Keep reviewing</Button>
        </div>
      </div>
    </div>
  )
}
