import { useEffect, useState } from 'react'
import { downloadExport, type Filters, useCandidates } from './api/hooks'
import { type Role, RoleContext } from './api/role'
import { CandidateMap } from './CandidateMap'
import { CandidateTable } from './CandidateTable'
import { type Kind, KINDS } from './kinds'
import { PlanPanel } from './PlanPanel'
import { RoutePanel } from './RoutePanel'
import { WhatChanged } from './WhatChanged'
import { WhyPanel } from './WhyPanel'

const TABS = { sites: 'Ranked sites', plan: 'Budget plan', route: 'Crew day' } as const
type Tab = keyof typeof TABS

export default function App() {
  const [filters, setFilters] = useState<Filters>({ minProbability: 0 })
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const { data, isLoading, error } = useCandidates(filters)
  const rows = data?.features ?? []
  const [role, setRole] = useState<Role>('reviewer')
  const [tab, setTab] = useState<Tab>('sites')

  useEffect(() => {
    const close = (e: KeyboardEvent) => e.key === 'Escape' && setSelectedId(null)
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [])

  return (
    <RoleContext value={role}>
      <div className="layout">
        <CandidateMap data={data} selectedId={selectedId} onSelect={setSelectedId} />
        <aside className="list">
          <div className="top">
            <h1>OrphanWell AI</h1>
            <label>
              Role{' '}
              <select value={role} onChange={(e) => setRole(e.target.value as Role)}>
                <option value="reviewer">DEP reviewer</option>
                <option value="contractor">Plugging contractor</option>
              </select>
            </label>
          </div>
          <WhatChanged onSelect={setSelectedId} />
          {selectedId && (
            <WhyPanel key={selectedId} candId={selectedId} onClose={() => setSelectedId(null)} />
          )}
          <div className="tabs" role="tablist" aria-label="Views">
            {(Object.keys(TABS) as Tab[]).map((t) => (
              <button
                key={t}
                role="tab"
                id={`tab-${t}`}
                aria-selected={tab === t}
                aria-controls={`tabpanel-${t}`}
                onClick={() => setTab(t)}
              >
                {TABS[t]}
              </button>
            ))}
          </div>
          {tab === 'plan' && (
            <div role="tabpanel" id="tabpanel-plan" aria-labelledby="tab-plan">
              <PlanPanel onSelect={setSelectedId} />
            </div>
          )}
          {tab === 'route' && (
            <div role="tabpanel" id="tabpanel-route" aria-labelledby="tab-route">
              <RoutePanel onSelect={setSelectedId} />
            </div>
          )}
          {tab === 'sites' && (
            <div role="tabpanel" id="tabpanel-sites" aria-labelledby="tab-sites">
              <fieldset className="filters">
                <legend>Filters</legend>
                <label>
                  Kind
                  <select
                    value={filters.kind ?? ''}
                    onChange={(e) =>
                      setFilters({
                        ...filters,
                        kind: (e.target.value || undefined) as Kind | undefined,
                      })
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
                    onChange={(e) =>
                      setFilters({ ...filters, minProbability: Number(e.target.value) })
                    }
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
              <div className="export">
                Export the full list:{' '}
                <button onClick={() => downloadExport('csv', role)}>CSV</button>{' '}
                <button onClick={() => downloadExport('geojson', role)}>GeoJSON</button>
              </div>
            </div>
          )}
        </aside>
      </div>
    </RoleContext>
  )
}
