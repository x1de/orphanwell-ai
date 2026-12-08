import { useState } from 'react'
import { type Filters, useCandidates } from './api/hooks'
import { CandidateMap } from './CandidateMap'
import { CandidateTable } from './CandidateTable'
import { type Kind, KINDS } from './kinds'

export default function App() {
  const [filters, setFilters] = useState<Filters>({ minProbability: 0 })
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const { data, isLoading, error } = useCandidates(filters)
  const rows = data?.features ?? []

  return (
    <div className="layout">
      <CandidateMap data={data} selectedId={selectedId} onSelect={setSelectedId} />
      <aside className="list">
        <h1>OrphanWell AI</h1>
        <fieldset className="filters">
          <legend>Filters</legend>
          <label>
            Kind
            <select
              value={filters.kind ?? ''}
              onChange={(e) =>
                setFilters({ ...filters, kind: (e.target.value || undefined) as Kind | undefined })
              }
            >
              <option value="">All</option>
              {Object.entries(KINDS).map(([k, v]) => (
                <option key={k} value={k}>
                  {v.label}
                </option>
              ))}
            </select>
          </label>
          <label>
            Min P(well) {Math.round(filters.minProbability * 100)}%
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={filters.minProbability}
              onChange={(e) => setFilters({ ...filters, minProbability: Number(e.target.value) })}
            />
          </label>
        </fieldset>
        {isLoading && <p>Loading candidates…</p>}
        {error && <p role="alert">Could not load candidates: {error.message}</p>}
        {data && (
          <p className="count">
            {rows.length} candidates{data.run_id ? '' : ' (no scored run loaded yet)'}
          </p>
        )}
        <CandidateTable rows={rows} selectedId={selectedId} onSelect={setSelectedId} />
      </aside>
    </div>
  )
}
