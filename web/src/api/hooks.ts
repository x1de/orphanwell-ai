import { useQuery } from '@tanstack/react-query'
import { api } from './client'

export function useCandidates() {
  return useQuery({
    queryKey: ['candidates'],
    queryFn: async () => {
      const { data, error } = await api.GET('/candidates')
      if (error) throw new Error(JSON.stringify(error))
      return data
    },
  })
}
