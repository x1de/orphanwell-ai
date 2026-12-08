import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import type { Kind } from '../kinds'
import { api } from './client'
import type { Role } from './role'
import type { components } from './schema'

export type Filters = { kind?: Kind; minProbability: number }

export function useCandidates({ kind, minProbability }: Filters) {
  return useQuery({
    queryKey: ['candidates', kind ?? 'all', minProbability],
    queryFn: async () => {
      const { data, error } = await api.GET('/candidates', {
        params: { query: { kind, min_probability: minProbability, limit: 10_000 } },
      })
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
    placeholderData: (previous) => previous, // keep the old list while a filter reloads
  })
}

export function useCandidateDetail(candId: string | null, role: Role) {
  return useQuery({
    queryKey: ['candidate', candId, role],
    enabled: candId != null,
    queryFn: async () => {
      const { data, error } = await api.GET('/candidates/{cand_id}', {
        params: { path: { cand_id: candId! }, header: { 'x-role': role } },
      })
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
  })
}

export type Outcome = components['schemas']['FeedbackIn']['outcome']

export function useFeedback(role: Role) {
  const qc = useQueryClient()
  return useMutation({
    mutationFn: async (body: { cand_id: string; outcome: Outcome }) => {
      const { data, error } = await api.POST('/feedback', {
        body,
        params: { header: { 'x-role': role } },
      })
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
    // The refit re-scores candidates, so everything ranked can change. The API waits a
    // few seconds to batch presses before refitting, so refresh now and again after.
    onSuccess: () => {
      const refresh = () =>
        ['candidates', 'candidate', 'plan', 'route', 'run'].forEach((k) =>
          qc.invalidateQueries({ queryKey: [k] }),
        )
      refresh()
      setTimeout(refresh, 7_000)
    },
  })
}

export function usePlan(budgetUsd: number) {
  return useQuery({
    queryKey: ['plan', budgetUsd],
    queryFn: async () => {
      const { data, error } = await api.GET('/plan', {
        params: { query: { budget_usd: budgetUsd } },
      })
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
    placeholderData: (previous) => previous,
  })
}

export function useRoute(n: number) {
  return useQuery({
    queryKey: ['route', n],
    queryFn: async () => {
      const { data, error } = await api.GET('/route', { params: { query: { n } } })
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
  })
}

/** The run the app shows; a refit carries a plain-English "what changed". */
export function useLatestRun() {
  return useQuery({
    queryKey: ['run'],
    queryFn: async () => {
      const { data, error, response } = await api.GET('/runs/latest')
      if (response.status === 404) return null
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
  })
}

export async function downloadExport(format: 'csv' | 'geojson', role: Role) {
  const { data, error } = await api.GET('/export', {
    params: { query: { format }, header: { 'x-role': role } },
    parseAs: 'blob',
  })
  if (error || !data) throw new Error('export failed')
  const a = document.createElement('a')
  a.href = URL.createObjectURL(data)
  a.download = `orphanwell-candidates.${format}`
  a.click()
  URL.revokeObjectURL(a.href)
}
