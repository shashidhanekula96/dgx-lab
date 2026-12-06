import { rulesLabel } from './util'

/** Which rules a match or leaderboard row ran under. */
export function RulesBadge({ sha, edited, scripted }: { sha?: string | null; edited?: boolean; scripted?: boolean }) {
  if (scripted) return <span className="muted" title="Scripted players ignore the rules">not used</span>
  return (
    <span className={`pill${edited ? ' warn' : ''}`} title={sha ? `Rules version ${sha}` : 'Default rules'}>
      {rulesLabel(sha, edited)}
    </span>
  )
}
