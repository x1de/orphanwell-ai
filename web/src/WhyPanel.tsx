import { useEffect, useRef, useState } from 'react'
import { type Outcome, useCandidateDetail, useFeedback } from './api/hooks'
import { useRole } from './api/role'
import { fmtM, fmtUSD, KINDS } from './kinds'
import { SHAPES } from './shapes'

const OUTCOMES: { value: Outcome; label: string }[] = [
  { value: 'confirmed', label: 'Found' },
  { value: 'leaking', label: 'Leaking' },
  { value: 'no_well', label: 'No well' },
  { value: 'inaccessible', label: 'Inaccessible' },
]

type Triage = NonNullable<ReturnType<typeof useCandidateDetail>['data']>['triage']

function AgentCheck({ t }: { t: NonNullable<Triage> }) {
  const doubt = t.verdict === 'demote'
  return (
    <>
      <h3>Agent check</h3>
      <p className={doubt ? 'agent doubt' : 'agent'}>
        <strong>
          {doubt ? `May be a ${t.lookalike.replaceAll('_', ' ')}` : 'Looks like a well'}
        </strong>{' '}
        ({t.confidence} confidence). {t.reason}
        {doubt && ' Its risk is halved until a crew reports.'}
      </p>
      <details>
        <summary>Draft work order</summary>
        <WorkOrderView w={t.work_order} />
      </details>
    </>
  )
}

export function WorkOrderView({ w }: { w: NonNullable<Triage>['work_order'] }) {
  return (
    <dl className="work-order">
      <dt>Access</dt>
      <dd>{w.access}</dd>
      <dt>Bring</dt>
      <dd>{w.bring.join(', ') || '–'}</dd>
      <dt>Check</dt>
      <dd>
        <ul>
          {w.check.map((c) => (
            <li key={c}>{c}</li>
          ))}
        </ul>
      </dd>
      <dt>Safety</dt>
      <dd>{w.safety}</dd>
    </dl>
  )
}

function Picture({ src, alt }: { src: string; alt: string }) {
  const [failed, setFailed] = useState(false)
  if (failed) return <div className="picture missing">{alt}: not available</div>
  return <img className="picture" src={src} alt={alt} onError={() => setFailed(true)} />
}

export function WhyPanel({ candId, onClose }: { candId: string; onClose: () => void }) {
  const role = useRole()
  const { data: c, isLoading, error } = useCandidateDetail(candId, role)
  const feedback = useFeedback(role)
  const heading = useRef<HTMLHeadingElement>(null)

  // App keys this panel by candidate, so each pick starts fresh with focus on the title.
  useEffect(() => heading.current?.focus(), [])

  if (isLoading) return <section className="why">Loading…</section>
  if (error || !c)
    return (
      <section className="why" role="alert">
        Could not load this site.
      </section>
    )
  const p = c.properties
  const kind = KINDS[p.kind]

  return (
    <section className="why" aria-labelledby="why-title">
      <header>
        <h2 id="why-title" ref={heading} tabIndex={-1}>
          #{p.rank} <span className={`shape ${SHAPES[p.kind]}`} style={{ color: kind.color }} />{' '}
          {kind.label}
        </h2>
        <button className="close" onClick={onClose} aria-label="Close details (Esc)">
          ×
        </button>
      </header>
      <ul className="chips" aria-label="Scores">
        <li>P(well) {Math.round(p.probability * 100)}%</li>
        {p.danger != null && <li>Danger {p.danger.toFixed(2)}</li>}
        <li>Risk {p.risk_score.toFixed(2)}</li>
        {p.in_mined_area && <li className="warn">In or near a mapped mine</li>}
      </ul>
      {p.action_label && (
        <div className={`next-step ${p.action}`}>
          <strong>Next step: {p.action_label}</strong>
          {p.action !== 'none' && <span> · expected cost {fmtUSD(p.expected_cost_usd)}</span>}
        </div>
      )}
      <p className="explain">
        Risk = chance it is a well × danger if it leaks (nearby drinking-water wells, homes,
        streams).
      </p>
      <h3>Why it is here</h3>
      <ul className="reasons">
        {p.reasons.map((r) => (
          <li key={r}>{r}</li>
        ))}
      </ul>
      <dl className="dists">
        <dt>Water well</dt>
        <dd>{fmtM(p.dist_water_well_m)}</dd>
        <dt>Building</dt>
        <dd>{fmtM(p.dist_building_m)}</dd>
        <dt>Stream</dt>
        <dd>{fmtM(p.dist_stream_m)}</dd>
      </dl>
      <div className="pictures">
        <Picture src={c.map_crop_url} alt="Historic map crop" />
        <Picture src={c.lidar_chip_url} alt="LiDAR hillshade" />
      </div>
      {c.triage && <AgentCheck t={c.triage} />}
      <h3>Field result</h3>
      <div className="outcomes" role="group" aria-label="Field result">
        {OUTCOMES.map((o) => (
          <button
            key={o.value}
            disabled={feedback.isPending}
            aria-pressed={feedback.variables?.outcome === o.value && feedback.isSuccess}
            onClick={() => feedback.mutate({ cand_id: p.cand_id, outcome: o.value })}
          >
            {o.label}
          </button>
        ))}
      </div>
      <p className="status" role="status">
        {feedback.isPending && 'Saving…'}
        {feedback.isSuccess && 'Saved. The ranking refits with this result in a few seconds.'}
        {feedback.isError && 'Could not save. Try again.'}
      </p>
    </section>
  )
}
