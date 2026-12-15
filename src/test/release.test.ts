import {expect, it} from 'vitest'
import {newerTag} from '../../electron/updates'

it('orders numeric betas, excludes drafts and keeps stable users on stable releases',()=>{
  const releases = [{tag_name:'v0.2.0-beta.10',prerelease:true}, {tag_name:'0.2.0-beta.2'},
    {tag_name:'1.0.0',draft:true},{tag_name:'0.1.1'}, {tag_name:'unknown'}]
  expect(newerTag('0.2.0-beta.1', releases)).toBe('v0.2.0-beta.10')
  expect(newerTag('0.1.0', releases)).toBe('0.1.1')
  expect(newerTag('0.2.0', releases)).toBeNull()
  expect(newerTag('0.2.0-beta.3', [...releases,{tag_name:'0.2.0'}])).toBe('0.2.0')
})
