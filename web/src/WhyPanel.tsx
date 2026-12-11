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

function Picture({ src, alt, caption }: { src: string; alt: string; caption: string }) {
  const [failed, setFailed] = useState(false)
  return (
    <figure>
      {failed ? (
        <div className="picture missing">{alt}: not available</div>
      ) : (
        <img className="picture" src={src} alt={alt} onError={() => setFailed(true)} />
      )}
      <figcaption>{caption}</figcaption>
    </figure>
  )
}

/** One big figure with an optional 10-step meter for a 0–1 score. */
function Fig({ value, label, score }: { value: string; label: string; score?: number }) {
  const lit = score == null ? 0 : Math.round(Math.min(1, Math.max(0, score)) * 10)
  return (
    <div className={score == null ? 'fig' : 'fig hot'}>
      <dt>{label}</dt>
      <dd>
        {value}
        {score != null && (
          <span className="meter" aria-hidden="true">
            {Array.from({ length: 10 }, (_, i) => (
              <i key={i} className={i < lit ? 'on' : undefined} />
            ))}
          </span>
        )}
      </dd>
    </div>
  )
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
  // pipeline/assets.py writes aerial.png beside map.png; the API has no field for it yet.
  const aerial = c.map_crop_url?.replace(/\/map\.png$/, '/aerial.png')
  const p = c.properties
  const kind = KINDS[p.kind]

  return (
    <section className="why" aria-labelledby="why-title">
      <header>
        <span className="rank">#{p.rank}</span>
        <div>
          <h2 id="why-title" ref={heading} tabIndex={-1}>
            <span className={`shape ${SHAPES[p.kind]}`} style={{ color: kind.color }} />{' '}
            {kind.label}
          </h2>
          {p.in_mined_area && <p className="warn">In or near a mapped mine</p>}
        </div>
        <button className="close" onClick={onClose} aria-label="Close details (Esc)">
          ×
        </button>
      </header>
      <dl className="figs" aria-label="Scores and distances">
        <Fig value={`${Math.round(p.probability * 100)}%`} label="P(well)" score={p.probability} />
        {p.danger != null && (
          <Fig value={p.danger.toFixed(2)} label="Danger if it leaks" score={p.danger} />
        )}
        <Fig value={p.risk_score.toFixed(2)} label="Risk" score={p.risk_score} />
        <Fig value={fmtM(p.dist_water_well_m)} label="to a water well" />
        <Fig value={fmtM(p.dist_building_m)} label="to a building" />
        <Fig value={fmtM(p.dist_stream_m)} label="to a stream" />
      </dl>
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
      <div className="reasons">
        <strong>Why it is here:</strong>{' '}
        <ul>
          {p.reasons.map((r) => (
            <li key={r}>{r}</li>
          ))}
        </ul>
      </div>
      <div className="pictures">
        <Picture src={c.map_crop_url} alt="Historic map crop" caption="Historic map" />
        <Picture src={c.lidar_chip_url} alt="LiDAR hillshade" caption="LiDAR hillshade · 1 m" />
        {aerial && (
          <Picture
            src={aerial}
            alt="Aerial photo of the site today"
            caption="Today · aerial photo"
          />
        )}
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
