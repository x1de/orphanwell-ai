import { createContext, useContext } from 'react'
import type { components } from './schema'

export type Role = components['schemas']['Role']
export const RoleContext = createContext<Role>('reviewer')
export const useRole = () => useContext(RoleContext)
