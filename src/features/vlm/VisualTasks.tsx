import {useState} from 'react'
import {useMutation} from '@tanstack/react-query'
import {api} from '@/api/client'
import {useCopy} from '@/components/lab/Common'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'

export function VisualTasks({attach}:{attach:(data:Awaited<ReturnType<typeof api.visualTasks>>)=>void}) {
  const l = useCopy()
  const [seed,setSeed] = useState('42')
  const generate = useMutation({mutationFn:()=>api.visualTasks(+seed),onSuccess:attach})
  return <details className="space-y-2 border rounded-lg p-3 text-xs">
    <summary className="cursor-pointer font-medium">{l('Задачи со сменой кадра','Changing frames')}</summary>
    <p>{l('Модель открывает шкафчик командой ACT open и определяет цвет или форму на следующем кадре.',
      'The model opens a locker with ACT open and identifies the color or shape in the next frame.')}</p>
    <p className="text-muted-foreground">{l(
      'Заменит пути к данным, установит Exact Match, три хода и адаптивную выборку. Нужен процессор Qwen с поддержкой изображений.',
      'Replaces both dataset paths and uses Exact Match, three turns and adaptive sampling. Requires a Qwen vision processor.')}</p>
    <label>Seed<Input type="number" value={seed} min={0} max={2147483647}
      onChange={e=>{generate.reset();setSeed(e.target.value)}} disabled={generate.isPending}/></label>
    <Button size="sm" type="button" className="w-full" variant="outline"
      disabled={generate.isPending || !/^\d+$/.test(seed) || +seed>2147483647}
      onClick={()=>generate.mutate()}>{l('Создать и подключить','Create and attach')} · 64 + 8</Button>
    {generate.isPending && <p role="status">{l('Создаём кадры…','Creating frames…')}</p>}
    {generate.error && <p role="alert">{generate.error.message}</p>}
    {generate.data && <p role="status" className="break-all">{l('Подключено','Attached')} · {generate.data.train}</p>}
  </details>
}
