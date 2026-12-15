import type { RewardOption, RewardSample, RewardTerm } from '@/api/endpoints/pipelines'

export type L = (ru: string, en: string) => string
export type Rule = { id: string; name: string; hint: string; param?: string; placeholder?: string; external?: boolean }
export function library(l: L, choices: RewardOption[]): Rule[] {
  const builtins: Rule[] = [
    { id: 'exact_match', name: l('Точное совпадение', 'Exact match'), hint: l('Весь ответ совпадает с эталоном. VLM игнорирует регистр и лишние пробелы.', 'Whole answer matches. VLM ignores case and extra spaces.') },
    { id: 'token_f1', name: 'Token F1', hint: l('Доля совпавших слов с учётом повторов, без учёта регистра.', 'Word overlap with repeated words counted, ignoring case.') },
    { id: 'contains', name: l('Вхождение эталона', 'Contains reference'), hint: l('Эталон встречается в ответе без учёта регистра.', 'Case-insensitive substring match.') },
    { id: 'numeric', name: l('Числовой ответ', 'Numeric answer'), hint: l('Сравнивает числа и дроби. Например, 0.5 и 1/2.', 'Compare decimals and fractions such as 0.5 and 1/2.') },
    { id: 'json', name: 'JSON', hint: l('Весь ответ — JSON-объект или массив.', 'A complete JSON object or array.') },
    { id: 'xml', name: 'XML', hint: l('Один корневой элемент, без DTD и комментариев.', 'One root element without DTD or comments.') },
    { id: 'tool', name: l('Вызов инструмента', 'Tool call'), hint: l('Сверяет JSON с эталоном. Требуются name и arguments.', 'Match reference JSON including name and arguments.') },
    { id: 'structure', name: l('Структура ответа', 'Answer structure'), hint: '<think>…</think> <answer>…</answer>' },
    { id: 'length', name: l('Превышение длины', 'Excess length'), hint: l('Доля слов сверх лимита. Для штрафа задайте отрицательный вес.', 'Fraction of words over the limit. Use a negative weight to penalize.'), param: '64', placeholder: l('Лимит слов', 'Word limit') },
    { id: 'repetition', name: l('Повторения', 'Repetition'), hint: l('Доля повторных пар соседних слов. Для штрафа задайте отрицательный вес.', 'Fraction of repeated word pairs. Use a negative weight to penalize.') },
    { id: 'regex', name: l('Регулярное выражение', 'Regular expression'), hint: l('Ищет совпадение в ответе. Таймаут 30 мс.', 'Search the answer with a 30 ms timeout.'), param: '^.+$', placeholder: l('Шаблон', 'Pattern') },
    { id: 'semantic', name: l('Смысловая близость', 'Semantic similarity'), hint: l('Косинусная близость от 0 до 1. Локальный /v1/embeddings.', 'Clipped cosine similarity via local /v1/embeddings.'), param: '', placeholder: 'Embedding model ID', external: true },
    { id: 'judge', name: 'LLM-as-a-Judge', hint: l('Модель оценивает ответ по эталону через локальный /v1/chat/completions.', 'Grade against the reference via local /v1/chat/completions.'), param: '', placeholder: 'Judge model ID', external: true },
    { id: 'python_io', name: 'Python · Docker', hint: l('Ответ — код Python. Эталон — JSON со строками stdin и stdout. Нужен образ Benchmarking.', 'Answer is Python code. Reference is JSON with stdin and stdout strings. Requires the Benchmarking image.'), external: true },
  ]
  return [...builtins, ...choices.filter(c => c.mixable && !builtins.some(item => item.id === c.id))
    .map(c => ({ id: c.id, name: c.label, hint: l('Модуль Studio', 'Studio extension') }))]
}

export function newTerm(rule: Rule): RewardTerm {
  return { id: rule.id, weight: ['length', 'repetition'].includes(rule.id) ? -.2 : .5, param: rule.param }
}

export function readSamples(text: string): RewardSample[] {
  const lines = text.split(/\r?\n/).filter(line => line.trim())
  if (!lines.length) throw Error('JSONL')
  return lines.slice(0, 64).map((line, index) => {
    try {
      const row = JSON.parse(line)
      const answer = row.completion ?? row.prediction ?? row.response ?? row.output ?? row.answer
      const reference = row.reference ?? row.reference_answer ?? row.target ?? row.expected ??
        (row.completion != null || row.prediction != null || row.response != null || row.output != null ? row.answer : undefined)
      if (![answer, reference].every(s => ['number', 'string'].includes(typeof s) && String(s).length <= 8192)) throw Error()
      return { answer: String(answer), reference: String(reference) }
    } catch { throw Error('JSONL · #' + (index + 1)) }
  })
}

// Demo data follows the formula only until the user edits or imports a sample.
export function sampleSet(terms: RewardTerm[]): RewardSample[] | undefined {
  const has = (id: string) => terms.some(term => term.id === id)
  const rows = (reference: string, ...answers: string[]) => answers.map(answer => ({ reference, answer }))
  if (has('python_io')) return rows('{"stdin":"2","stdout":"4"}',
    'print(int(input()) * 2)', 'print(input())', 'print(0)')
  if (has('tool')) {
    const call = '{"name":"sum","arguments":{"a":1,"b":2}}'
    return rows(call, call, '{"name":"sum","arguments":{"a":1,"b":3}}', '3')
  }
  if (has('numeric')) return rows('1/2', '0.5', '1/2', '2')
  if (has('structure')) return rows('4', '<think>2 + 2</think><answer>4</answer>', '<answer>4</answer>', '4')
  if (has('xml')) return rows('<x>4</x>', '<x>4</x>', '<x>5</x>', '<x>')
  if (has('json')) return rows('{"x":4}', '{"x":4}', '{"x":5}', '{"x":')
}
