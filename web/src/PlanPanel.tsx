import { useState } from 'react'
import { usePlan } from './api/hooks'
import { ACTION_SHORT, fmtUSD } from './kinds'

const BUDGETS = [250_000, 1_000_000, 5_000_000]

export function PlanPanel({ onSelect }: { onSelect: (id: string) => void }) {
  const [budget, setBudget] = useState(1_000_000)
  const { data, isLoading, error } = usePlan(budget)
  const pct = (x: number) =>
    data && data.risk_total > 0 ? Math.round((100 * x) / data.risk_total) : 0

  return (
    <section className="panel" aria-labelledby="plan-title">
      <h2 id="plan-title">Budget plan</h2>
      <p className="explain">
        Picks the sites that remove the most risk per dollar. Reported leaks go first. Costs are
        expected costs: the check, plus plugging (about $92,000 a well in recent DEP contracts)
        times the chance there is a well. Pennsylvania has received $191M of its $306M federal
        orphan-well formula grant.
      </p>
      <label className="budget">
        Budget{' '}
        <input
          type="number"
          min={10_000}
          step={50_000}
          value={budget}
          onChange={(e) => setBudget(Math.max(10_000, Number(e.target.value) || 0))}
        />
        {BUDGETS.map((b) => (
          <button key={b} aria-pressed={b === budget} onClick={() => setBudget(b)}>
            {fmtUSD(b)}
          </button>
        ))}
      </label>
      {isLoading && <p>Planning…</p>}
      {error && <p role="alert">Could not plan: {error.message}</p>}
      {data && (
        <>
          <ul className="chips" aria-label="Plan totals">
            <li>{data.sites.length} sites</li>
            <li>{fmtUSD(data.spent_usd)} expected</li>
            <li>~{data.expected_wells.toFixed(1)} wells plugged</li>
            <li>{pct(data.risk_covered)}% of county risk</li>
          </ul>
          <p className="explain">
            Spending the same budget straight down the risk list would cover{' '}
            {pct(data.risk_covered_by_rank)}% of the risk.
          </p>
          <ol className="plan-list">
            {data.sites.map((f) => (
              <li key={f.id}>
                <button className="link" onClick={() => onSelect(f.id)}>
                  #{f.properties.rank}
                </button>{' '}
                {ACTION_SHORT[f.properties.action ?? ''] ?? '–'} ·{' '}
                {fmtUSD(f.properties.expected_cost_usd)} · risk {f.properties.risk_score.toFixed(2)}
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  )
}
