import { memo, type ReactNode } from 'react'
import { pythonLanguage } from '@codemirror/lang-python'
import { highlightTree } from '@lezer/highlight'
import { pythonHighlightStyle } from './PythonEditor'
import ReactMarkdown from 'react-markdown'
import remarkMath from 'remark-math'
import remarkGfm from 'remark-gfm'
import rehypeKatex from 'rehype-katex'
import 'katex/dist/katex.min.css'

function Code({className, children}: {className?: string; children?: ReactNode}) {
  const source = String(children ?? '')
  if (!/language-(python|py)\b/.test(className ?? '')) return <code className={className}>{children}</code>
  const nodes: ReactNode[] = []
  let position = 0
  highlightTree(pythonLanguage.parser.parse(source), pythonHighlightStyle, (from,to,classes)=>{
    if(from>position) nodes.push(source.slice(position,from))
    nodes.push(<span key={from} className={classes}>{source.slice(from,to)}</span>);position=to
  })
  if(position<source.length)nodes.push(source.slice(position))
  return <code className={className}>{nodes}</code>
}

export const LessonMarkdown = memo(function LessonMarkdown({ children, onDocumentLink }: { children: string; onDocumentLink?: (href: string) => boolean }) {
  return <div className="nb-markdown"><ReactMarkdown
    remarkPlugins={[remarkMath, remarkGfm]}
    rehypePlugins={[[rehypeKatex, { trust: false, strict: 'warn', throwOnError: false, maxExpand: 500, maxSize: 15 }]]}
    components={{ code: Code, a: ({ href, children }) => <a href={href} target="_blank" rel="noreferrer" onClick={event => {
      if (href && onDocumentLink?.(href)) { event.preventDefault(); return }
      if (href && /^https?:/.test(href) && window.electronAPI) { event.preventDefault(); void window.electronAPI.shell.openExternal(href) }
    }}>{children}</a> }}
  >{children}</ReactMarkdown></div>
})
