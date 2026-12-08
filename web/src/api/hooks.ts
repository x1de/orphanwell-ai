import { useQuery } from '@tanstack/react-query'
import type { Kind } from '../kinds'
import { api } from './client'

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
