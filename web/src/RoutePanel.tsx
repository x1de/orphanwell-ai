import { useState } from 'react'
import { useRoute } from './api/hooks'
import { WorkOrderView } from './WhyPanel'

export function RoutePanel({ onSelect }: { onSelect: (id: string) => void }) {
  const [n, setN] = useState(6)
  const { data, isLoading, error } = useRoute(n)

  return (
    <section className="panel route" aria-labelledby="route-title">
      <h2 id="route-title">Crew day</h2>
      <p className="explain">
        The highest-risk sites that need someone on site, in driving order from the top one.
        Distances are straight-line; roads add roughly a third.
      </p>
      <label>
        Stops{' '}
        <input
          type="number"
          min={1}
          max={20}
          value={n}
          onChange={(e) => setN(Number(e.target.value) || 1)}
        />
      </label>{' '}
      <button onClick={() => window.print()}>Print work orders</button>
      {isLoading && <p>Planning the day…</p>}
      {error && <p role="alert">Could not plan the route: {error.message}</p>}
      {data && (
        <>
          <p className="count">
            {data.stops.length} stops, {data.total_km.toFixed(1)} km
          </p>
          <ol className="stops">
            {data.stops.map((s) => (
              <li key={s.site.id}>
                <button className="link" onClick={() => onSelect(s.site.id)}>
                  Site #{s.site.properties.rank}
                </button>{' '}
                · {s.order === 1 ? 'start' : `${s.leg_km.toFixed(1)} km`} ·{' '}
                {s.site.properties.action_label}
                <div className="coords">
                  {s.site.geometry.coordinates[1].toFixed(5)},{' '}
                  {s.site.geometry.coordinates[0].toFixed(5)}
                </div>
                {s.work_order ? (
                  <WorkOrderView w={s.work_order} />
                ) : (
                  <p className="explain">No agent work order yet for this site.</p>
                )}
              </li>
            ))}
          </ol>
        </>
      )}
    </section>
  )
}
