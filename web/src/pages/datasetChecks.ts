import type { DatasetCheck, DatasetReport } from '../api'
import type { Tone } from '../lib/tone'

export function checkTone(check: DatasetCheck): Tone {
  if (!check.ok) return 'fail'
  return check.severity === 'warn' ? 'warn' : 'ok'
}

/** "split_leakage" shown as "Split leakage". */
export function checkLabel(name: string): string {
  const text = name.replaceAll('_', ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}

/** One dot for the whole report: worst check wins; the reasons go in the tooltip. */
export function summarizeChecks(report: DatasetReport | undefined): { tone: Tone; label: string; title: string } {
  if (!report) return { tone: 'info', label: 'Not checked', title: 'Build the dataset to run checks' }
  const failed = report.checks.filter((check) => !check.ok)
  const warned = report.checks.filter((check) => check.ok && check.severity === 'warn')
  const reasons = [...failed, ...warned].map((check) => `${checkLabel(check.name)}: ${check.detail}`).join('\n')
  if (failed.length) return { tone: 'fail', label: 'Fail', title: reasons }
  if (warned.length) return { tone: 'warn', label: 'Warn', title: reasons }
  return { tone: 'ok', label: 'Pass', title: 'All checks pass' }
}
