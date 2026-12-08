import type { useCandidates } from './api/hooks'
import type { components } from './api/schema'

// What /candidates returns, as openapi-fetch types it.
export type CandidateCollection = NonNullable<ReturnType<typeof useCandidates>['data']>
export type Candidate = CandidateCollection['features'][number]
export type Kind = components['schemas']['CandidateProperties']['kind']

// Okabe-Ito colours: safe for the common colour-vision deficiencies.
export const KINDS: Record<Kind, { label: string; color: string }> = {
  known_orphan: { label: 'Known orphan (DEP list)', color: '#D55E00' },
  map: { label: 'Historic map symbol', color: '#0072B2' },
  lidar: { label: 'LiDAR only', color: '#E69F00' },
}

export const fmtM = (m: number | null) => (m == null ? '–' : `${Math.round(m)} m`)

const usd = new Intl.NumberFormat('en-US', {
  style: 'currency',
  currency: 'USD',
  maximumFractionDigits: 0,
})
export const fmtUSD = (n: number | null | undefined) => (n == null ? '–' : usd.format(n))

/** Short labels for the table; the API sends the long label with each site. */
export const ACTION_SHORT: Record<string, string> = {
  plug_urgent: 'Plug now',
  methane_test: 'Methane test',
  plug: 'Plug',
  ground_visit: 'Ground visit',
  drone_check: 'Drone check',
  landowner: 'Landowner',
  none: 'None',
}
