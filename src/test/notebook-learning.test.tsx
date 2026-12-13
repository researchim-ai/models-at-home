import { act, render, screen, waitFor, fireEvent } from '@testing-library/react'
import { expect, it, vi } from 'vitest'
import { EditorView } from '@codemirror/view'
import { EditorState } from '@codemirror/state'
import { renderToString } from 'katex'
import { readFileSync, readdirSync } from 'fs'
import path from 'path'
import { PythonEditor } from '@/components/notebooks/PythonEditor'
import { LessonMarkdown } from '@/components/notebooks/LessonMarkdown'

it('renders real Python syntax highlighting and preserves edit callbacks and read-only state',async()=>{
  const change=vi.fn(), run=vi.fn()
  const {container,rerender}=render(<PythonEditor value={'def add(x):\n    return x + 2 # example'} label="Python code" onChange={change} onRun={run}/>)
  await waitFor(()=>expect(container.querySelector('.nb-token-keyword')).toHaveTextContent('def'))
  expect(container.querySelector('.nb-token-comment')).toHaveTextContent('# example')
  expect(screen.getByLabelText('Python code')).toHaveClass('cm-lineWrapping')
  const view=EditorView.findFromDOM(screen.getByLabelText('Python code'))!
  act(()=>view.dispatch({changes:{from:0,to:view.state.doc.length,insert:'print(123)'}}))
  expect(change).toHaveBeenLastCalledWith('print(123)')
  fireEvent.keyDown(screen.getByLabelText('Python code'),{key:'Enter',code:'Enter',shiftKey:true,keyCode:13})
  expect(run).toHaveBeenCalledOnce()
  rerender(<PythonEditor value="print(123)" label="Python code" disabled onChange={change} onRun={run}/>)
  expect(view.state.facet(EditorState.readOnly)).toBe(true)
  expect(view.state.facet(EditorView.editable)).toBe(false)
})

it('renders LaTeX, notation tables and highlighted Markdown code without executing HTML',()=>{
  const {container}=render(<LessonMarkdown>{'## Formula\n\n$$\nL=\\frac{1}{N}\\sum_i x_i^2\n$$\n\n| Symbol | Meaning |\n| --- | --- |\n| N | Count |\n\n```python\ndef squared(x):\n    return x*x\n```\n\n<script>window.bad=true</script>'}</LessonMarkdown>)
  expect(container.querySelector('.katex-display .katex')).not.toBeNull()
  expect(container.querySelector('math')).not.toBeNull()
  expect(container.querySelector('table')).not.toBeNull()
  expect(container.querySelector('.nb-token-keyword')).toHaveTextContent('def')
  expect(container.querySelector('script')).toBeNull()
})

it('does not enable trusted LaTeX commands and keeps malformed formulas readable',()=>{
  const {container}=render(<LessonMarkdown>{'$$\n\\href{javascript:alert(1)}{unsafe}\n$$\n\n$$\n\\frac{broken\n$$'}</LessonMarkdown>)
  expect(container.querySelector('a[href^="javascript:"]')).toBeNull()
  expect(container.querySelector('.katex-error')).not.toBeNull()
})

it('typesets every shipped mathematical derivation strictly in both languages',()=>{
  const root=path.resolve('models-at-home/notebooks')
  let notebooks=0,formulas=0
  for(const collection of ['lessons','papers','interpretability'])for(const language of ['ru','en']){
    const folder=path.join(root,collection,language)
    for(const file of readdirSync(folder).filter(name=>name.endsWith('.ipynb'))){
      const notebook=JSON.parse(readFileSync(path.join(folder,file),'utf8'))
      const markdown=notebook.cells.filter((cell:{cell_type:string})=>cell.cell_type==='markdown').map((cell:{source:string|string[]})=>Array.isArray(cell.source)?cell.source.join(''):cell.source).join('\n')
      const matches=[...markdown.matchAll(/\$\$([\s\S]*?)\$\$/g)]
      expect(matches.length,`${language}/${file}`).toBeGreaterThan(0)
      for(const match of matches){
        expect(()=>renderToString(match[1],{displayMode:true,throwOnError:true,trust:false,maxExpand:500}),`${language}/${file}: ${match[1]}`).not.toThrow()
        formulas++
      }
      notebooks++
    }
  }
  expect(notebooks).toBe(66);expect(formulas).toBeGreaterThanOrEqual(66)
})


it('lets Study Center handle relative document links inside the studio',()=>{
  const navigate=vi.fn(()=>true)
  render(<LessonMarkdown onDocumentLink={navigate}>{'[LLM](LLM.md)'}</LessonMarkdown>)
  fireEvent.click(screen.getByRole('link',{name:'LLM'}))
  expect(navigate).toHaveBeenCalledWith('LLM.md')
})
