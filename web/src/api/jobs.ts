import { api } from './core'

export type JobStatusName = 'queued' | 'running' | 'succeeded' | 'failed' | 'cancelled' | 'interrupted'

export type Job = {
  id: string
  kind: string
  resource: string
  params: Record<string, unknown>
  status: JobStatusName
  progress: { done: number; total: number; message: string }
  result: unknown
  error: string | null
  created_at: string
  started_at: string | null
  finished_at: string | null
  log: string[]
}

export const jobIsActive = (job: Pick<Job, 'status'> | null | undefined) =>
  job?.status === 'queued' || job?.status === 'running'

export const getJob = (id: string) => api<Job>(`/api/jobs/${id}`)
export const cancelJob = (id: string) => api<Job>(`/api/jobs/${id}/cancel`, { method: 'POST' })
