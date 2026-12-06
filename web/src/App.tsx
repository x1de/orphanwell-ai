import { useCandidates } from './api/hooks'
import { CandidateMap } from './CandidateMap'

export default function App() {
  const { data, isLoading, error } = useCandidates()

  return (
    <div className="layout">
      <CandidateMap data={data} />
      <aside className="list">
        <h1>OrphanWell AI</h1>
        {isLoading && <p>Loading candidates…</p>}
        {error && <p role="alert">Could not load candidates: {error.message}</p>}
        <ol>
          {data?.features.map((f) => (
            <li key={f.id}>
              <strong>#{f.properties.rank}</strong> {f.properties.kind} · risk{' '}
              {f.properties.risk_score.toFixed(2)}
              <br />
              <small>{f.properties.reasons.join('; ')}</small>
            </li>
          ))}
        </ol>
      </aside>
    </div>
  )
}
