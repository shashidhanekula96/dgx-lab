import { useRef } from 'react'
import type { DataIssue, DataIssues as DataIssuesResponse, IssueFix, Preflight, Recipe, TrainConfig } from '../../api'
import { Term } from '../../components/Term'
import type { GlossaryId } from '../../lib/glossary'
import { formatCount } from '../../lib/format'
import { LooseNumber } from './LooseNumber'
import { FREE_KEYS } from './useIssues'

const HELP: Record<string, GlossaryId[]> = {
  duplicates: ['exactDuplicates'],
  near_duplicates: ['nearDuplicates'],
  conflicts: ['conflictingLabels'],
  overlap: ['overlapRemoval'],
  balance: ['oversampling', 'undersampling'],
  validation_small: ['valSplit'],
  val_classes: ['stratifiedSplit'],
}
const HELP_LABEL: Record<string, string> = { oversampling: 'Oversampling', undersampling: 'Capping' }

const pct = (share: number) => `${(share * 100).toFixed(share < 0.1 ? 1 : 0)}%`
const isFree = (key: string) => (FREE_KEYS as readonly string[]).includes(key)

type Bag = Record<string, unknown>

/** True when the config already carries every value of this fix. */
function isOn(config: TrainConfig, fix: IssueFix): boolean {
  const from = (fix.target === 'data' ? config.data : (config.data.recipe ?? {})) as Bag
  return Object.entries(fix.setting).every(([key, value]) => isFree(key) || from[key] === value)
}

function isRecommended(issue: DataIssue, fix: IssueFix): boolean {
  if (fix.recommended) return true
  return issue.recommended != null && Object.values(fix.setting).some((value) => String(value) === String(issue.recommended))
}

function effect(fix: IssueFix): string {
  const parts = [`removes ${formatCount(fix.removes)}`]
  if (fix.adds > 0) parts.push(`adds ${formatCount(fix.adds)}`)
  return `${parts.join(', ')}, leaves ${formatCount(fix.rows_after)} rows`
}

function Examples({ issue }: { issue: DataIssue }) {
  if (issue.examples.length === 0) return null
  return (
    <details className="train-examples">
      <summary>Show examples ({Math.min(issue.examples.length, 5)})</summary>
      <ul>
        {issue.examples.slice(0, 5).map((row, index) => (
          <li key={`${index}-${row.prompt}`}>
            <span className="train-example-text" title={row.prompt}>{row.prompt}</span>
            {row.label ? <span className="pill">{row.label}</span> : null}
          </li>
        ))}
      </ul>
    </details>
  )
}

function IssueCard({ issue, config, onPick }: { issue: DataIssue; config: TrainConfig; onPick: (issue: DataIssue, fix: IssueFix | null) => void }) {
  const active = issue.fixes.find((fix) => isOn(config, fix)) ?? null
  const name = `fix-${issue.id}`
  return (
    <section className={`panel train-issue ${issue.severity}`} aria-label={issue.title}>
      <header>
        <h3>{issue.title}</h3>
        <span className="train-issue-count">{formatCount(issue.count)} rows · {pct(issue.share)}</span>
      </header>
      {HELP[issue.id] ? (
        <p className="train-issue-help muted">
          {HELP[issue.id].map((id, index) => (
            <span key={id}>{index ? ' · ' : ''}<Term id={id}>{HELP_LABEL[id]}</Term></span>
          ))}
        </p>
      ) : null}
      <Examples issue={issue} />
      <div className="train-fixes" role="radiogroup" aria-label={`What to do about: ${issue.title}`}>
        <label className={`train-fix${active ? '' : ' on'}`}>
          <input type="radio" name={name} checked={!active} onChange={() => onPick(issue, null)} />
          <span>Keep everything</span>
        </label>
        {issue.fixes.map((fix) => (
          <label key={fix.label} className={`train-fix${active === fix ? ' on' : ''}`}>
            <input type="radio" name={name} checked={active === fix} onChange={() => onPick(issue, fix)} />
            <span>
              {fix.label}
              {isRecommended(issue, fix) ? <span className="pill ok">Recommended</span> : null}
              <small className="muted">{effect(fix)}</small>
            </span>
          </label>
        ))}
      </div>
    </section>
  )
}

/** One card per problem the data has, each with the fixes on offer, and the numbers that shape them. */
export function DataIssues({
  config,
  issues,
  error,
  loading,
  preflight,
  onChange,
}: {
  config: TrainConfig
  issues: DataIssuesResponse | null
  error: string | null
  loading: boolean
  preflight: Preflight | null
  onChange: (next: TrainConfig) => void
}) {
  // The validation share the fixes started from, so "keep everything" can give it back.
  const baseValidation = useRef(config.data.val_fraction)
  const recipe: Recipe = config.data.recipe ?? {}

  function withRecipe(next: Recipe, data: Partial<TrainConfig['data']> = {}) {
    onChange({ ...config, data: { ...config.data, ...data, recipe: next } })
  }

  function pick(issue: DataIssue, fix: IssueFix | null) {
    const next: Bag = { ...recipe }
    const data: Bag = {}
    for (const each of issue.fixes) {
      for (const key of Object.keys(each.setting)) {
        if (each.target === 'data') data[key] = key === 'val_fraction' ? baseValidation.current : undefined
        else if (!isFree(key)) delete next[key]
      }
    }
    if (fix) Object.assign(fix.target === 'data' ? data : next, fix.setting)
    // An undefined data key (the split choice) goes back to its default.
    withRecipe(next as Recipe, data as Partial<TrainConfig['data']>)
  }

  function applyRecommended() {
    if (!issues) return
    const next: Bag = { ...recipe, ...issues.recommended_recipe }
    const data: Bag = {}
    for (const issue of issues.issues) {
      const fix = issue.fixes.find((each) => each.target === 'data' && isRecommended(issue, each))
      if (fix) Object.assign(data, fix.setting)
    }
    withRecipe(next as Recipe, data as Partial<TrainConfig['data']>)
  }

  function reset() {
    withRecipe({}, { val_fraction: baseValidation.current, val_split: undefined })
  }

  function setFree(key: keyof Recipe, value: number | boolean | null) {
    const next: Bag = { ...recipe }
    if (value == null || value === false) delete next[key]
    else next[key] = value
    withRecipe(next as Recipe)
  }

  const selected: string[] = issues
    ? issues.issues.flatMap((issue) => {
        const fix = issue.fixes.find((each) => isOn(config, each))
        return fix ? [fix.label] : []
      })
    : []
  if (recipe.tidy_whitespace) selected.push('Tidy whitespace')
  if (recipe.min_chars) selected.push(`Drop rows under ${formatCount(recipe.min_chars)} characters`)
  // Rows kept in total: those to learn from plus those held back, so "no fixes" reads as the same number twice.
  const after = preflight ? preflight.data.train_rows + preflight.data.val_rows : null
  const before = issues?.rows.train ?? null

  return (
    <section className="train-issues" aria-label="Data problems">
      <header className="train-issues-head">
        <h2>Fix the data</h2>
        <div className="train-issues-actions">
          <button type="button" className="btn solid" disabled={!issues || issues.issues.length === 0} onClick={applyRecommended}>Apply recommended</button>
          <button type="button" className="btn" onClick={reset}>Reset</button>
        </div>
      </header>
      {error ? <div className="banner">{error}</div> : null}
      {!issues && !error ? <p className="muted">Looking for problems in the data…</p> : null}
      {issues ? (
        <>
          <div className="panel train-summary" role="status" aria-label="Rows before and after">
            <div>
              <span className="k">Rows before and after fixes</span>
              <b>{formatCount(before)}</b>
              <span className="train-arrow" aria-hidden="true">→</span>
              <b data-testid="rows-after">{formatCount(after)}</b>
              {loading ? <span className="muted">Updating…</span> : null}
            </div>
            <p className="muted">{selected.length ? `Fixes on: ${selected.join(', ')}` : 'No fixes on: every row is kept.'}</p>
          </div>
          {preflight?.data_report ? (
            <div className="panel train-summary" aria-label="Training row sample preview">
              <div>
                <span className="k">Training rows selected</span>
                <b>{formatCount(preflight.data_report.sampling?.selected ?? preflight.data_report.rows_out.train)}</b>
                <span className="muted">{preflight.data_report.sampling?.requested == null ? ' rows requested: all available' : ` of ${formatCount(preflight.data_report.sampling.requested)} requested`}</span>
                <span className="muted"> · {preflight.data_report.sampling?.mode === 'balanced' ? 'balanced classes' : 'source class proportions'}</span>
              </div>
              {Object.keys(preflight.data_report.sampling?.classes ?? {}).length ? (
                <ul className="train-notes" aria-label="Selected training rows per class">
                  {Object.entries(preflight.data_report.sampling?.classes ?? {}).sort(([a], [b]) => a.localeCompare(b)).map(([label, count]) => <li key={label}>{label}: {formatCount(count)}</li>)}
                </ul>
              ) : null}
            </div>
          ) : null}
          {issues.issues.length === 0 ? <p className="muted">No problems found in this data.</p> : null}
          <div className="train-issue-list">
            {issues.issues.map((issue) => (
              <IssueCard key={issue.id} issue={issue} config={config} onPick={pick} />
            ))}
          </div>
        </>
      ) : null}
      <fieldset className="train-group">
        <legend>Fine-tune the fixes</legend>
        <div className="train-grid">
          <div className="train-field">
            <div className="train-field-label">Shortest row to keep (characters)</div>
            <LooseNumber label="Shortest row to keep (characters)" value={recipe.min_chars ?? null} range={{ min: 0, max: 10000 }} step={1} blankText="Keep all" onChange={(value) => setFree('min_chars', value)} />
          </div>
          {recipe.duplicates === 'cap' ? (
            <div className="train-field">
              <div className="train-field-label"><Term id="exactDuplicates">Most copies to keep</Term></div>
              <LooseNumber label="Most copies to keep" value={recipe.max_copies ?? 2} range={{ min: 1, max: 100 }} step={1} onChange={(value) => value != null && setFree('max_copies', value)} />
            </div>
          ) : null}
          {recipe.balance && recipe.balance !== 'none' ? (
            <div className="train-field">
              <div className="train-field-label"><Term id={recipe.balance === 'cap' ? 'undersampling' : 'oversampling'}>Class size ratio</Term></div>
              <LooseNumber label="Class size ratio" value={recipe.balance_ratio ?? 3} range={{ min: 1, max: 100 }} step={0.5} onChange={(value) => value != null && setFree('balance_ratio', value)} />
            </div>
          ) : null}
          <div className="train-field train-field-check">
            <div className="train-field-label">Tidy whitespace</div>
            <label className="train-switch">
              <input type="checkbox" aria-label="Tidy whitespace" checked={Boolean(recipe.tidy_whitespace)} onChange={(event) => setFree('tidy_whitespace', event.target.checked)} />
              <span>{recipe.tidy_whitespace ? 'On' : 'Off'}</span>
            </label>
          </div>
        </div>
      </fieldset>
    </section>
  )
}
