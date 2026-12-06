export type Tone = 'ok' | 'warn' | 'fail' | 'info'

export function statusLabel(status: string): string {
  switch (status) {
    case 'failed_kpi':
      return 'missed a target'
    case 'awaiting_judge':
      return 'awaiting judge'
    case 'passed':
      return 'passed'
    case 'created':
      return 'not scored'
    case 'installed':
      return 'on disk'
    case 'adapter-ready':
      return 'adapter ready'
    case 'base-ready':
      return 'base ready'
    case 'failed':
      return 'failed'
    case 'missing':
      return 'missing'
    case 'planned':
      return 'not installed'
    case 'optional':
      return 'optional'
    case 'spec':
      return 'spec only'
    default:
      return status.replaceAll('_', ' ')
  }
}

export function statusTone(status: string): Tone {
  if (status === 'installed' || status === 'adapter-ready' || status === 'passed') return 'ok'
  if (status === 'base-ready' || status === 'spec' || status === 'created' || status === 'awaiting_judge') return 'warn'
  if (status === 'planned' || status === 'optional') return 'info'
  if (status === 'missing' || status === 'failed' || status === 'failed_kpi') return 'fail'
  return 'info'
}
