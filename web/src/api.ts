import type { Analysis, Decision, Meta } from './types'

async function readError(res: Response): Promise<string> {
  const fallback = `${res.status} ${res.statusText}`
  try {
    const body = await res.json()
    if (typeof body?.detail === 'string') return body.detail
    if (Array.isArray(body?.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg || JSON.stringify(d)).join('; ')
    }
    return fallback
  } catch {
    return fallback
  }
}

async function req<T>(path: string, body?: unknown): Promise<T> {
  const res = await fetch(path, body === undefined ? undefined : {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
  })
  if (!res.ok) throw new Error(await readError(res))
  return res.json()
}

export const api = {
  meta: () => req<Meta>('/api/meta'),
  status: () => req<{ llm_online: boolean }>('/api/status'),
  analyze: (text: string, mode: string, prior_list?: string) =>
    req<Analysis>('/api/analyze', { text, mode, prior_list }),
  decide: (body: { report_hash: string; finding_id: string; reviewer: string; action: string;
    reason_code?: string | null; comment?: string | null }) =>
    req<{ decisions: Record<string, Decision> }>('/api/decision', body),
  correct: (body: { report_hash: string; reviewer: string; medications: any[];
    comment?: string | null; text?: string | null }) =>
    req<Analysis>('/api/correct', body),
  extract: async (file: File) => {
    const res = await fetch(`/api/extract?filename=${encodeURIComponent(file.name)}`, { method: 'POST', body: file })
    if (!res.ok) throw new Error(await readError(res))
    return res.json() as Promise<{ name: string; text: string }>
  },
  audit: () => req<{ chain_ok: boolean; broken_at: number | null; entries: Decision[] }>('/api/audit'),
}
