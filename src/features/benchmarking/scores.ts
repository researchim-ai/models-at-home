import type { BenchmarkScore, BenchmarkTask } from '@/api/benchmark-types'

export const categories=['all','knowledge','reasoning','commonsense','math','instructions','language','coding','long_context','qa','reliability','safety','language_modeling']

export function csv(value:unknown){return '"'+String(value??'').replaceAll('"','""')+'"'}

export function primary(rows:BenchmarkScore[],task:BenchmarkTask){return rows.find(r=>r.task===task.id&&r.metric===task.primary_metric)}
