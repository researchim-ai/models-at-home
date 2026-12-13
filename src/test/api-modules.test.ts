/// <reference types="vite/client" />
import { expect, it } from 'vitest'
import { api } from '../api/client'

const domains = import.meta.glob<Record<string, Record<string, unknown>>>(
  '../api/endpoints/*.ts', { eager: true },
)

it('exposes every domain method once through the public API', () => {
  const owners = new Map<string, string>()
  for (const [file, domain] of Object.entries(domains)) {
    const groups = Object.entries(domain).filter(([name]) => name.endsWith('Api'))
    expect(groups, file).toHaveLength(1)
    for (const [name, method] of Object.entries(groups[0][1])) {
      expect(owners.get(name), `${file} duplicates ${name}`).toBeUndefined()
      owners.set(name, file)
      expect(method).toBeTypeOf('function')
      expect(api[name as keyof typeof api], name).toBe(method)
    }
  }
  expect([...owners.keys()].sort()).toEqual(Object.keys(api).sort())
})
