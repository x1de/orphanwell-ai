import { useEffect, useState } from 'react'
import { downloadExport, type Filters, useCandidates } from './api/hooks'
import { type Role, RoleContext } from './api/role'
import { CandidateMap } from './CandidateMap'
import { CandidateTable } from './CandidateTable'
import { fmtM, type Kind, KINDS } from './kinds'
import { PlanPanel } from './PlanPanel'
import { RoutePanel } from './RoutePanel'
import { WhatChanged } from './WhatChanged'
import { useTheme } from './theme'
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
  const [theme, toggleTheme] = useTheme()
  const urgent = rows.filter((r) => r.properties.action === 'plug_urgent').length
  const known = rows.filter((r) => r.properties.kind === 'known_orphan').length
  const water = rows.map((r) => r.properties.dist_water_well_m).filter((m) => m != null)
  const closest = water.length ? Math.min(...water) : null

  useEffect(() => {
    const close = (e: KeyboardEvent) => e.key === 'Escape' && setSelectedId(null)
    window.addEventListener('keydown', close)
    return () => window.removeEventListener('keydown', close)
  }, [])

  return (
    <RoleContext value={role}>
      <div className="app">
        <div className="strata" aria-hidden="true">
          <span />
          <span />
          <span />
          <span />
        </div>
        <header className="top">
          <h1 className="brand">
            <img className="logo-light" src="/logo-light.svg" alt="OrphanWell AI" />
            <img className="logo-dark" src="/logo-dark.svg" alt="OrphanWell AI" />
          </h1>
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
          <span className="spacer" />
          <select aria-label="Role" value={role} onChange={(e) => setRole(e.target.value as Role)}>
            <option value="reviewer">DEP reviewer</option>
            <option value="contractor">Plugging contractor</option>
          </select>
          <button className="theme" onClick={(e) => toggleTheme(e)}>
            {theme === 'dark' ? 'Light mode' : 'Dark mode'}
          </button>
        </header>
        {data && (
          <section className="band" aria-label="Summary">
            <p className="headline">
              {rows.length} candidate wells in Warren County.{' '}
              <em>
                {urgent > 0
                  ? `${urgent} ${urgent === 1 ? 'needs' : 'need'} a plug now.`
                  : `${known} ${known === 1 ? 'is' : 'are'} on the DEP list.`}
              </em>
            </p>
            <dl className="kpis">
              <div>
                <dt>candidates in this list</dt>
                <dd>{rows.length}</dd>
              </div>
              <div className="hot">
                <dt>need a plug now</dt>
                <dd>{urgent}</dd>
              </div>
              <div>
                <dt>already on the DEP list</dt>
                <dd>{known}</dd>
              </div>
              <div>
                <dt>closest to a water well</dt>
                <dd>{fmtM(closest)}</dd>
              </div>
            </dl>
          </section>
        )}
        <div className="layout">
          <CandidateMap data={data} selectedId={selectedId} onSelect={setSelectedId} />
          <aside className="list">
            <WhatChanged onSelect={setSelectedId} />
            {selectedId && (
              <WhyPanel key={selectedId} candId={selectedId} onClose={() => setSelectedId(null)} />
            )}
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
      </div>
    </RoleContext>
  )
}
