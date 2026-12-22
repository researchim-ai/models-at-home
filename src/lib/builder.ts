import type { BlockResearch } from './research'
import { connectSequence, syncBlueprintDimensions } from './blueprint'

export interface BodyBlock { type: string; params: Record<string, unknown> }
export interface BuilderBlock extends BodyBlock { id: string; inputs: string[] }
export interface BlockDefinition { type: string; description: string; category?: string; defaults?: Record<string, unknown>; research?: BlockResearch }
export interface Dimensions { hidden: number; vocab: number; positions: number }
export interface BlueprintAnalysis {
  parameters: number; parameter_memory_fp32_mib: number; max_block_applications: number
  loops: Array<{ id: string; iterations: number; eval_iterations: number; body_blocks: number; gradient_steps: number; input_injection: string }>
  warnings: string[]
}

export function initialParams(type: string, dimensions: Dimensions, definitions: BlockDefinition[] = []): Record<string, unknown> {
  const h = dimensions.hidden
  const fallback: Record<string, Record<string, unknown>> = {
    token_embedding: { vocab_size: dimensions.vocab, hidden_size: h },
    positional_embedding: { hidden_size: h, max_position_embeddings: dimensions.positions },
    llama_block: { num_heads: 8, num_kv_heads: 8, intermediate_size: h * 4, use_liger: false },
    rmsnorm: { eps: 1e-6 },
  }
  const template = definitions.find(d => d.type === type)?.defaults
  if (!template) return structuredClone(fallback[type] ?? {})
  return syncBlueprintDimensions([{ id: 'default', inputs: [], type, params: structuredClone(template) }],
    { hidden: 512, vocab: 50257, positions: 2048 }, dimensions)[0].params
}

export function duplicateSequenceBlock(blocks: BuilderBlock[], id: string): BuilderBlock[] {
  const index = blocks.findIndex(block => block.id === id)
  if (index < 0) return blocks
  const copy = { ...structuredClone(blocks[index]), id: `${blocks[index].type}_${crypto.randomUUID()}` }
  return connectSequence([...blocks.slice(0, index + 1), copy, ...blocks.slice(index + 1)])
}

export function recipe(name: string, dimensions: Dimensions, definitions: BlockDefinition[]): BuilderBlock[] {
  const leaf = (type: string, params = {}): BodyBlock => ({ type, params: { ...initialParams(type, dimensions, definitions), ...params } })
  const embedding = leaf('token_embedding')
  const norm = leaf('rmsnorm')
  const llama = leaf('llama_block')
  let body: BodyBlock[]
  if (name === 'looped') body = [embedding, llama, leaf('loop', {
    input_injection: 'concat', state_init: 'zeros', iterations: 4, eval_iterations: 4,
    body: [leaf('llama_block', { sandwich_norm: true }), norm],
  }), llama, norm]
  else if (name === 'moe') body = [embedding,
    leaf('residual', { body: [norm, leaf('causal_self_attention')] }),
    leaf('residual', { body: [norm, leaf('moe', { num_experts: 4, num_select: 2 })] }), norm]
  else body = [embedding, leaf('repeater', { num_repeats: 4, block_type: 'llama_block', block_params: llama.params }), norm]
  return connectSequence(body.map((block, i) => ({ ...structuredClone(block), id: `${block.type}_${i}`, inputs: [] })))
}

// Resolve the implicit predecessor before inserting nodes, just like Blueprint.graph.
export function graphInputs(blocks: BuilderBlock[], index: number): string[] {
  return blocks[index].inputs.length ? blocks[index].inputs : [blocks[index - 1]?.id ?? 'input']
}

export function parallelBranch(blocks: BuilderBlock[], id: string, operation: 'add' | 'multiply'): BuilderBlock[] {
  const index = blocks.findIndex(block => block.id === id)
  if (index < 0) return blocks
  const source = blocks[index]
  const copy = {
    ...structuredClone(source),
    id: source.type + '_' + crypto.randomUUID(),
    inputs: [...graphInputs(blocks, index)],
  }
  const join = {
    id: operation + '_' + crypto.randomUUID(),
    type: operation, params: {}, inputs: [id, copy.id],
  }
  // An implicit next block now follows the join automatically. Preserve concat order.
  const tail = blocks.slice(index + 1).map(block => ({
    ...block, inputs: block.inputs.map(parent => parent === id ? join.id : parent),
  }))
  return [...blocks.slice(0, index + 1), copy, join, ...tail]
}
