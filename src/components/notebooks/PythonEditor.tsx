import { useEffect, useRef } from 'react'
import { basicSetup } from 'codemirror'
import { EditorState, Compartment, Prec } from '@codemirror/state'
import { EditorView, keymap } from '@codemirror/view'
import { indentWithTab } from '@codemirror/commands'
import { python } from '@codemirror/lang-python'
import { HighlightStyle, syntaxHighlighting } from '@codemirror/language'
import { tags } from '@lezer/highlight'

export const pythonHighlightStyle = HighlightStyle.define([
  { tag: tags.keyword, class: 'nb-token-keyword' },
  { tag: [tags.string, tags.special(tags.string)], class: 'nb-token-string' },
  { tag: [tags.number, tags.bool, tags.null], class: 'nb-token-number' },
  { tag: tags.comment, class: 'nb-token-comment' },
  { tag: [tags.function(tags.variableName), tags.definition(tags.variableName)], class: 'nb-token-function' },
  { tag: [tags.className, tags.typeName], class: 'nb-token-type' },
  { tag: tags.operator, class: 'nb-token-operator' },
])
const theme = EditorView.theme({
  '&': { backgroundColor: 'var(--color-muted)', color: 'var(--color-foreground)', borderRadius: '6px', fontSize: '13px' },
  '.cm-scroller': { fontFamily: 'var(--font-mono, monospace)', lineHeight: '1.8', overflow: 'auto', maxHeight: '460px' },
  '.cm-content': { padding: '12px 0', minHeight: '90px', caretColor: 'var(--color-foreground)' },
  '.cm-gutters': { backgroundColor: 'var(--color-muted)', color: 'var(--color-muted-foreground)', borderRight: '1px solid var(--color-border)' },
  '.cm-activeLine, .cm-activeLineGutter': { backgroundColor: 'color-mix(in srgb, var(--color-primary) 7%, transparent)' },
  '&.cm-focused': { outline: '2px solid var(--color-ring)' },
  '.cm-selectionBackground, &.cm-focused .cm-selectionBackground': { backgroundColor: 'color-mix(in srgb, var(--color-primary) 24%, transparent)' },
  '.cm-tooltip': { backgroundColor: 'var(--color-card)', borderColor: 'var(--color-border)', color: 'var(--color-foreground)' },
})

export function PythonEditor({ value, label, disabled = false, onChange, onRun }: {
  value: string; label: string; disabled?: boolean; onChange: (value: string) => void; onRun: () => void
}) {
  const parent = useRef<HTMLDivElement>(null)
  const editor = useRef<EditorView | null>(null)
  const callbacks = useRef({ onChange, onRun, disabled })
  callbacks.current = { onChange, onRun, disabled }
  const compartment = useRef(new Compartment())
  const externalChange = useRef(false)
  useEffect(() => {
    const view = new EditorView({ parent: parent.current!, state: EditorState.create({ doc: value, extensions: [
      basicSetup, python(), EditorView.lineWrapping, syntaxHighlighting(pythonHighlightStyle), theme,
      EditorView.contentAttributes.of({ 'aria-label': label, spellcheck: 'false' }),
      compartment.current.of([EditorState.readOnly.of(disabled), EditorView.editable.of(!disabled)]),
      Prec.highest(keymap.of([{ key: 'Shift-Enter', run: () => { if (!callbacks.current.disabled) callbacks.current.onRun(); return true } }, indentWithTab])),
      EditorView.updateListener.of(update => { if (update.docChanged && !externalChange.current) callbacks.current.onChange(update.state.doc.toString()) }),
    ] }) })
    editor.current = view
    return () => { editor.current = null; view.destroy() }
  }, [label])
  useEffect(() => {
    const view = editor.current
    if (view && view.state.doc.toString() !== value) {
      externalChange.current = true
      try { view.dispatch({ changes: { from: 0, to: view.state.doc.length, insert: value } }) }
      finally { externalChange.current = false }
    }
  }, [value])
  useEffect(() => { editor.current?.dispatch({ effects: compartment.current.reconfigure([EditorState.readOnly.of(disabled), EditorView.editable.of(!disabled)]) }) }, [disabled])
  return <div className="nb-python-editor" ref={parent} />
}
