import { nguDefaults, type NGUSettings } from './ngu'
import type { PolicyOption } from '@/api/endpoints/pipelines'
import { usePolicies } from './AlgorithmGuide'

export type PreferenceSettings = NGUSettings & { policy_params?:Record<string,number>; preference_beta?: number; preference_margin?: number }

export function usePolicyCatalog() {
  const {data} = usePolicies()
  return (id?:string) => Array.isArray(data) ? data.find(p=>p.id===id) : undefined
}

export function preferenceDefaults(policy?: PolicyOption): PreferenceSettings {
  const settings:PreferenceSettings = {
    ...(policy?.retry && nguDefaults), policy_params:undefined, preference_beta: undefined, preference_margin: undefined,
  }
  for (const field of policy?.controls ?? []) settings[field.key] = field.default
  return settings
}
