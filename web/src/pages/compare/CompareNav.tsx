import { NavLink } from 'react-router-dom'

const TABS = [
  { to: '/leaderboard', label: 'Model × dataset', end: true },
  { to: '/leaderboard/rankings', label: 'Rankings', end: false },
  { to: '/leaderboard/diff', label: 'Side by side', end: false },
] as const

/** Model × dataset · Rankings · Side by side, styled like the run detail tabs. */
export function CompareNav() {
  return (
    <nav className="run-tabs">
      {TABS.map((tab) => (
        <NavLink key={tab.to} to={tab.to} end={tab.end}>
          {tab.label}
        </NavLink>
      ))}
    </nav>
  )
}
