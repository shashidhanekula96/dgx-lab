import { useEffect, useState } from 'react'
import { NavLink, Navigate, Route, Routes, useLocation, useParams } from 'react-router-dom'
import { api } from './api'
import { LiveRunBanner, LiveRunChip, LiveRunProvider } from './components/LiveRun'
import { ArenasPage } from './pages/ArenasPage'
import { CompareDiff } from './pages/CompareDiff'
import { CompareLeaderboard } from './pages/CompareLeaderboard'
import { ComparePage } from './pages/ComparePage'
import { DatasetsPage } from './pages/DatasetsPage'
import { HomePage } from './pages/HomePage'
import { ModelsPage } from './pages/ModelsPage'
import { PromptsPage } from './pages/PromptsPage'
import { RunLayout } from './pages/RunLayout'
import { RunPage } from './pages/RunPage'
import { RunOverviewPage } from './pages/run/RunOverviewPage'
import { RunCasesPage } from './pages/run/RunCasesPage'
import { RunPromptPage } from './pages/run/RunPromptPage'
import { RunProvenancePage } from './pages/run/RunProvenancePage'
import { RunQualityPage } from './pages/run/RunQualityPage'
import { RunSpeedPage } from './pages/run/RunSpeedPage'
import { RunsPage } from './pages/RunsPage'
import { TrainPage } from './pages/TrainPage'
import { NewRunPage } from './pages/train/NewRunPage'
import { ProgressTab } from './pages/train/ProgressTab'
import { DataTab, ResultsTab, SettingsTab } from './pages/train/RunTabs'
import { TrainRunLayout } from './pages/train/TrainRunLayout'
import { ExperimentPage } from './pages/train/ExperimentPage'
import { TrainComparePage } from './pages/train/ComparePage'
import { VisionExperimentsPage } from './pages/VisionExperimentsPage'
import { EvalsPage } from './pages/evals/EvalsPage'
import { NewSuitePage } from './pages/evals/NewSuitePage'
import { SuitePage } from './pages/evals/SuitePage'
import './index.css'

/** The rail, in the order a new user works: set up, test, read results, then improve. */
const sections = [
  { title: null, links: [{ to: '/', label: 'Overview', end: true }] },
  {
    title: 'Set up',
    links: [
      { to: '/models', label: 'Models', end: false },
      { to: '/datasets', label: 'Datasets', end: false },
      { to: '/prompts', label: 'Prompts', end: false },
    ],
  },
  {
    title: 'Test',
    links: [
      { to: '/benchmark', label: 'Benchmarks', end: false },
      { to: '/run', label: 'Quick run', end: false },
      { to: '/arena', label: 'Arena', end: false },
    ],
  },
  {
    title: 'Results',
    links: [
      { to: '/leaderboard', label: 'Leaderboard', end: false },
      { to: '/runs', label: 'Runs', end: false },
    ],
  },
  { title: 'Improve', links: [{ to: '/train', label: 'Train', end: false }] },
] as const

/** Old links keep working: same query string, new path. */
function Redirect({ to }: { to: string }) {
  const { search } = useLocation()
  return <Navigate to={`${to}${search}`} replace />
}

/** /evals/:suiteId -> /benchmark/:suiteId */
function SuiteRedirect() {
  const { suiteId = '' } = useParams()
  return <Redirect to={`/benchmark/${suiteId}`} />
}

/** The machine the lab runs on, for the rail. */
function useHostname() {
  const [hostname, setHostname] = useState('')
  useEffect(() => {
    api<{ hostname?: string }>('/api/health')
      .then((res) => setHostname(res.hostname ?? ''))
      .catch(() => setHostname(''))
  }, [])
  return hostname
}

export default function App() {
  const hostname = useHostname()
  return (
    <LiveRunProvider>
      <div className="shell">
        <aside className="rail">
          <div className="brand">
            <strong>DGX Lab</strong>
            {hostname ? <span title="The machine this lab runs on">{hostname}</span> : null}
          </div>
          <nav aria-label="Main">
            {sections.map((section) => (
              <div className="rail-group" key={section.title ?? 'start'}>
                {section.title ? <span className="rail-group-title">{section.title}</span> : null}
                {section.links.map((link) => (
                  <NavLink key={link.to} to={link.to} end={link.end}>
                    {link.label}
                  </NavLink>
                ))}
              </div>
            ))}
          </nav>
          <LiveRunChip />
          <div className="rail-foot" title="The lab API and UI listen on 127.0.0.1 only">Local only · 127.0.0.1</div>
        </aside>
        <main className="main">
          <LiveRunBanner />
          <Routes>
            <Route path="/" element={<HomePage />} />
            <Route path="/datasets" element={<DatasetsPage />} />
            <Route path="/models" element={<ModelsPage />} />
            <Route path="/train" element={<TrainPage />} />
            <Route path="/train/new" element={<NewRunPage />} />
            <Route path="/train/compare" element={<TrainComparePage />} />
            <Route path="/train/experiments/:experimentId" element={<ExperimentPage />} />
            <Route path="/train/:runId" element={<TrainRunLayout />}>
              <Route index element={<ProgressTab />} />
              <Route path="settings" element={<SettingsTab />} />
              <Route path="data" element={<DataTab />} />
              <Route path="results" element={<ResultsTab />} />
            </Route>
            <Route path="/prompts" element={<PromptsPage />} />
            <Route path="/run" element={<RunPage />} />
            <Route path="/leaderboard" element={<ComparePage />} />
            <Route path="/leaderboard/diff" element={<CompareDiff />} />
            <Route path="/leaderboard/rankings" element={<CompareLeaderboard />} />
            <Route path="/compare" element={<Redirect to="/leaderboard" />} />
            <Route path="/compare/diff" element={<Redirect to="/leaderboard/diff" />} />
            <Route path="/compare/leaderboard" element={<Redirect to="/leaderboard/rankings" />} />
            <Route path="/runs" element={<RunsPage />} />
            <Route path="/runs/:runId" element={<RunLayout />}>
              <Route index element={<RunOverviewPage />} />
              <Route path="prompt" element={<RunPromptPage />} />
              <Route path="speed" element={<RunSpeedPage />} />
              <Route path="quality" element={<RunQualityPage />} />
              <Route path="cases" element={<RunCasesPage />} />
              <Route path="kpis" element={<Navigate to="../quality" replace />} />
              <Route path="telemetry" element={<Navigate to="../speed" replace />} />
              <Route path="input" element={<Navigate to="../cases" replace />} />
              <Route path="output" element={<Navigate to="../cases" replace />} />
              <Route path="reproduce" element={<RunProvenancePage />} />
              <Route path="provenance" element={<Navigate to="../reproduce" replace />} />
            </Route>
            <Route path="/arena" element={<ArenasPage />} />
            <Route path="/benchmark" element={<EvalsPage />} />
            <Route path="/benchmark/new" element={<NewSuitePage />} />
            <Route path="/benchmark/:suiteId" element={<SuitePage />} />
            <Route path="/evals" element={<Redirect to="/benchmark" />} />
            <Route path="/evals/new" element={<Redirect to="/benchmark/new" />} />
            <Route path="/evals/:suiteId" element={<SuiteRedirect />} />
            <Route path="/vision" element={<VisionExperimentsPage />} />
            <Route path="/pipeline" element={<Redirect to="/run" />} />
            <Route path="/arenas" element={<Redirect to="/arena" />} />
            <Route path="/experiments" element={<Redirect to="/runs" />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </main>
      </div>
    </LiveRunProvider>
  )
}
