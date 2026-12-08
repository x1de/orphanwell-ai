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
    // The refit re-scores candidates, so the list and the ranks can change.
    onSuccess: () => qc.invalidateQueries({ queryKey: ['candidates'] }),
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
