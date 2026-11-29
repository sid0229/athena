import { Check, ChevronsRight } from 'lucide-react'
import { useState } from 'react'
import type { Decision } from '../types'
import { fmtTs } from '../lib'
import { Button, Spinner } from './ui'

/** Confirm / Override actions with an inline override form (hook: returns buttons, status, panel). */
export function useDecision({ decision, reasons, reviewer, onDecide }: {
  decision?: Decision
  reasons: Record<string, string>
  reviewer: string
  onDecide: (action: 'confirm' | 'override', reason?: string, comment?: string) => Promise<void>
}) {
  const [open, setOpen] = useState(false)
  const [reason, setReason] = useState(Object.keys(reasons)[0] ?? 'other')
  const [comment, setComment] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const noReviewer = !reviewer.trim()
  const run = async (a: 'confirm' | 'override') => {
    setBusy(true); setError(null)
    try {
      await onDecide(a, a === 'override' ? reason : undefined, a === 'override' ? comment : undefined)
      setOpen(false); setComment('')
    } catch (e) {
      setError(`Not recorded: ${(e as Error).message}`)
    } finally { setBusy(false) }
  }
  const togglePanel = () => { setError(null); setOpen(o => !o) }
  const closePanel = () => { setError(null); setOpen(false) }
  return {
    buttons: (
      <div className="flex items-center gap-2" title={noReviewer ? 'Set your name in the sidebar first' : undefined}>
        {error && !open && <span role="alert" className="max-w-56 text-xs text-critical">{error}</span>}
        <Button disabled={noReviewer || busy} onClick={() => run('confirm')}
          icon={<Check size={15} strokeWidth={2} className="text-ok" />}
          className={decision?.action === 'confirm' ? 'border-ok-line bg-ok-soft' : ''}>
          {decision?.action === 'confirm' ? 'Confirmed' : 'Confirm'}
        </Button>
        <Button kind="ghost" disabled={noReviewer || busy} onClick={togglePanel} aria-expanded={open}
          icon={<ChevronsRight size={15} strokeWidth={1.75} />}
          className={decision?.action === 'override' ? 'text-review' : ''}>
          {decision?.action === 'override' ? 'Overridden' : 'Override'}
        </Button>
      </div>
    ),
    status: decision ? (
      <span className="meta">
        {decision.action === 'confirm' ? 'Confirmed' : `Overridden · ${reasons[decision.reason_code ?? ''] ?? ''}`}
        {decision.comment ? ` — “${decision.comment}”` : ''}
        {' · '}{decision.reviewer} · {fmtTs(decision.ts)}
      </span>
    ) : <span className="meta">Unreviewed</span>,
    panel: open ? (
      <div className="mt-3 rounded-md border border-line bg-surface-2 p-4">
        <div className="mb-3 text-sm font-medium text-ink">Override — a reason is required</div>
        <div className="grid gap-3 sm:grid-cols-[1fr_1.4fr]">
          <label className="block">
            <span className="eyebrow">Reason</span>
            <select value={reason} onChange={e => setReason(e.target.value)}
              className="mt-1 h-11 w-full rounded-md border border-line-strong bg-surface px-2 text-sm text-ink">
              {Object.entries(reasons).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
            </select>
          </label>
          <label className="block">
            <span className="eyebrow">Comment{reason === 'other' ? ' (required)' : ''}</span>
            <input value={comment} onChange={e => setComment(e.target.value)} placeholder="Clinical rationale…"
              className="mt-1 h-11 w-full rounded-md border border-line-strong bg-surface px-2.5 text-sm text-ink placeholder:text-faint" />
          </label>
        </div>
        <div className="mt-3 flex items-center justify-between gap-3">
          {error ? <span role="alert" className="text-xs text-critical">{error}</span>
            : <span className="meta">Recorded in the audit log with your name.</span>}
          <div className="flex gap-2">
            <Button kind="ghost" onClick={closePanel}>Cancel</Button>
            <Button kind="primary" disabled={busy || (reason === 'other' && !comment.trim())}
              onClick={() => run('override')}>{busy ? <Spinner /> : null}Record override</Button>
          </div>
        </div>
      </div>
    ) : null,
  }
}
