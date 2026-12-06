import createClient from 'openapi-fetch'
import type { paths } from './schema'

// Types come from the FastAPI schema (npm run gen:api). A changed endpoint breaks
// the build here instead of in the demo.
export const api = createClient<paths>({
  baseUrl: import.meta.env.VITE_API_URL ?? 'http://localhost:8000',
})
