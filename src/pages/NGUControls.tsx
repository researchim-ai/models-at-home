import {useState} from 'react'
import {Download} from 'lucide-react'
import {Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis} from 'recharts'
import {api} from '@/api/client'
import type {EnvironmentConfig, NGUMetrics} from '@/api/environment-types'
import {Button} from '@/components/ui/button'
import {Input} from '@/components/ui/input'

interface Props {
  config: EnvironmentConfig
  update: (patch: Partial<EnvironmentConfig>) => void
  ru: boolean
  onError: (message: string) => void
}

export function NGUControls({config, update, ru, onError}: Props) {
  const [exporting, setExporting] = useState(false)
  const validation = Math.ceil(config.validation_fraction * config.episodes)
  const beta = config.ngu_beta ?? .3
  async function download() {
    setExporting(true)
    onError('')
    try {
      const notebook = await api.nguNotebook(config, ru ? 'ru' : 'en')
      const url = URL.createObjectURL(new Blob([JSON.stringify(notebook, null, 2)], {type:'application/x-ipynb+json'}))
      const link = document.createElement('a')
      link.href = url
      link.download = 'studio-ngu.ipynb'
      link.click()
      setTimeout(() => URL.revokeObjectURL(url), 1000)
    } catch (error) {
      onError(String(error))
    } finally {
      setExporting(false)
    }
  }
  return <section className="rounded-xl border bg-muted/40 p-4 space-y-3 text-sm">
    <h3 className="font-semibold">Never Give Up · CPU</h3>
    <p>{ru
      ? 'Агент учится по вектору состояния и выбирает дискретные действия. Он получает бонус за новые состояния. В проверочных эпизодах действует без случайных шагов и бонусов.'
      : 'The agent learns from state vectors and picks discrete actions. Novel states earn a bonus. Evaluation uses greedy actions without reward bonuses.'}</p>
    <label className="block space-y-1">
      <span className="flex justify-between">{ru?'Максимальный вес новизны':'Maximum novelty weight'} <strong>β = {beta.toFixed(2)}</strong></span>
      <input className="w-full accent-primary" type="range" min={0} max={1} step={.01} value={beta}
        aria-label="NGU beta" onChange={event => update({ngu_beta:Number(event.target.value)})}/>
    </label>
    <p className="text-xs text-muted-foreground">{ru
      ? `Обучение · ${config.episodes-validation} эп.  /  Проверка · ${validation} эп. При β = 0 в награде остаётся только результат задачи. Исследовательские траектории могут содержать ошибки.`
      : `Train · ${config.episodes-validation} episodes  /  Evaluation · ${validation} episodes. Set β = 0 for task rewards only. Exploration data can contain mistakes.`}</p>
    <div className="flex flex-wrap gap-2">
      {config.adapter==='grid' && <Button variant="outline" onClick={()=>update({episodes:200,max_steps:48,image_size:32,validation_fraction:.2,ngu_beta:.3})}>
        {ru?'Применить настройки Grid · 160 + 40':'Apply Grid settings · 160 + 40'}
      </Button>}
      <Button variant="outline" disabled={exporting} onClick={download}><Download className="h-4 w-4"/>{ru?'Скачать ноутбук':'Download notebook'} · .ipynb</Button>
    </div>
    <details className="text-xs text-muted-foreground">
      <summary className="cursor-pointer">{ru?'Как считается награда и выбирается политика?':'How are rewards and policies computed?'}</summary>
      <p className="mt-2">{ru
        ? 'Награда среды + β × новизна в эпизоде × множитель RND. Близость к посещённым состояниям снижает бонус. Ошибка предсказания случайной сети усиливает его до пяти раз. GRU обучается на фрагментах прошлых эпизодов с помощью Retrace. На Grid каждые 16 эпизодов сравниваем версии на первых восьми тренировочных стартах. Для других сред сохраняем последнюю версию.'
        : 'Task reward + β × episodic novelty × RND multiplier. Similar visits reduce novelty. Random network prediction error scales it by up to 5×. The GRU learns from replayed traces with Retrace. Grid compares snapshots every 16 episodes on the first eight training starts. Other environments keep the last policy.'}</p>
    </details>
  </section>
}

export function NGUResults({metrics, ru}: {metrics: NGUMetrics, ru: boolean}) {
  const items = [
    [ru?'Обновления':'Updates', metrics.updates],
    ['Huber loss', metrics.loss?.toPrecision(4) ?? '—'],
    [ru?'Средняя награда на проверке':'Mean evaluation return', metrics.validation_return?.toFixed(3) ?? '—'],
    ...(metrics.evaluated ? [[ru?'Достигнута цель на проверке':'Evaluation goals reached', `${metrics.grid_wins} / ${metrics.evaluated}`]] : []),
    ...(metrics.best_episode ? [[ru?'Лучший снимок Grid':'Best Grid snapshot', '#'+metrics.best_episode]] : []),
  ]
  return <section className="space-y-3">
    <dl className="grid gap-3 sm:grid-cols-2 xl:grid-cols-4">
      {items.map(([name,value])=><div key={name} className="rounded-lg bg-muted p-3">
        <dt className="text-xs text-muted-foreground">{name}</dt><dd className="font-semibold tabular-nums">{value}</dd>
      </div>)}
    </dl>
    {metrics.checkpoint && <label className="block text-xs">{ru?'Веса для инференса':'Inference weights'}<Input readOnly value={metrics.checkpoint}/></label>}
    <p className="text-xs text-muted-foreground">{ru?'Новизна за шаг до умножения на β · обучение':'Mean novelty before β · training'}</p>
    <div className="h-32"><ResponsiveContainer width="100%" height="100%">
      <LineChart data={metrics.bonuses.slice(0,metrics.train_episodes).map((bonus,i)=>({episode:i+1,bonus}))}>
        <XAxis dataKey="episode"/><YAxis/><Tooltip/><Line dataKey="bonus" stroke="#d73535" dot={false} isAnimationActive={false}/>
      </LineChart>
    </ResponsiveContainer></div>
  </section>
}
