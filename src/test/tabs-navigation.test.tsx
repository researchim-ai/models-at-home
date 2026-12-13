import {useState} from 'react'
import {render, screen, fireEvent} from '@testing-library/react'
import {describe, it, expect, vi} from 'vitest'
import {Tabs, TabsList, TabsTrigger, TabsContent} from '@/components/ui/tabs'
function Example(){const [value,setValue]=useState('model');return <Tabs value={value} onValueChange={setValue}><TabsList aria-label="Workflow"><TabsTrigger value="model">Model</TabsTrigger><TabsTrigger value="disabled" disabled>Unavailable</TabsTrigger><TabsTrigger value="results">Results</TabsTrigger></TabsList><TabsContent value="model">Choose a model</TabsContent><TabsContent value="results">Inspect results</TabsContent></Tabs>}
describe('shared tabs accessibility',()=>{
 it('connects the visible panel and tab with unique ids across workspaces',()=>{
  render(<><Example/><Example/></>)
  const tabs=screen.getAllByRole('tab',{name:'Model'}),panels=screen.getAllByRole('tabpanel')
  expect(tabs[0].id).not.toBe(tabs[1].id)
  tabs.forEach((tab,i)=>{expect(tab).toHaveAttribute('aria-controls',panels[i].id);expect(panels[i]).toHaveAttribute('aria-labelledby',tab.id)})
 })
 it('moves focus and selection, skips disabled tabs and wraps with arrows',()=>{
  render(<Example/>);const model=screen.getByRole('tab',{name:'Model'}),results=screen.getByRole('tab',{name:'Results'})
  model.focus();fireEvent.keyDown(model,{key:'ArrowRight'})
  expect(results).toHaveFocus();expect(results).toHaveAttribute('aria-selected','true');expect(model).toHaveAttribute('tabindex','-1')
  expect(screen.getByRole('tabpanel')).toHaveTextContent('Inspect results')
  fireEvent.keyDown(results,{key:'ArrowRight'});expect(model).toHaveFocus()
  fireEvent.keyDown(model,{key:'End'});expect(results).toHaveFocus()
  fireEvent.keyDown(results,{key:'Home'});expect(model).toHaveFocus()
 })
 it('never submits a surrounding configuration form',()=>{
  const submit=vi.fn(e=>e.preventDefault());render(<form onSubmit={submit}><Example/></form>)
  fireEvent.click(screen.getByRole('tab',{name:'Results'}));expect(submit).not.toHaveBeenCalled()
 })
})
