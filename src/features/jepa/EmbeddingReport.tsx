import { useState, useEffect } from 'react'
import { useQuery } from '@tanstack/react-query'
import { useTranslation } from 'react-i18next'
import { api } from '@/api/client'
import type { EvaluationReport } from '@/api/endpoints/jepaEvaluation'
import { saveBlob } from '@/components/lab/Common'
import { Button } from '@/components/ui/button'
import { Card } from '@/components/ui/card'
import { Select } from '@/components/ui/select'

const percent = (n: number) => (n * 100).toFixed(1) + '%'
const colors = ['#e45353','#368ed7','#259984','#ae72da','#d88935','#ce579c','#689139']
const color = (index: number) => colors[index] ?? 'hsl(' + (index * 137.5 % 360) + ' 55% 48%)'

function scale(values: number[], start: number, end: number) {
  const min = Math.min(...values)
  const span = Math.max(...values) - min
  return (v: number) => span ? start + (v - min) / span * (end - start) : (start + end) / 2
}

function Preview({id,index,title}: {id:string; index:number; title:string}) {
  const {data} = useQuery({queryKey:['jepa','preview',id,index],queryFn:() => api.jepaPreview(id,index),
    retry:false, staleTime:Infinity, gcTime:30000})
  const [url,setUrl] = useState('')
  useEffect(() => {
    if (!data) return
    const src = URL.createObjectURL(data)
    setUrl(src)
    return () => URL.revokeObjectURL(src)
  }, [data])
  return url ? <figure className="space-y-1">
    <img className="rounded border max-h-24" src={url} alt={title}/>
    <figcaption className="text-xs text-muted-foreground">{title}</figcaption>
  </figure> : null
}

export function EmbeddingReport({ report: r, id }: { report: EvaluationReport; id: string }) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  const l = (a: string, b: string) => ru ? a : b
  const [filter, setFilter] = useState('all')
  const [selected, setSelected] = useState('')
  const [label, setLabel] = useState('')
  const [metric, setMetric] = useState<'knn'|'linear'>('linear')
  const [downloadError, setError] = useState('')
  const points = r.points.filter(p => (!label || p.label === label) &&
    (filter === 'all' || p.split === filter || (filter === 'errors' && p.split === 'test' && p[metric] !== p.label)))
  const point = points.find(p => p.name === selected) ?? points.find(p => p.split === 'test') ?? points[0]
  const x = scale(r.points.map(p => p.x), 16, 584)
  const y = scale(r.points.map(p => p.y), 280, 14)
  const names = {knn: 'k-NN · k = ' + r.settings.k, linear: 'Linear probe'}
  return <div className="space-y-4">
    <Card className="p-4 space-y-3">
      <div className="flex flex-wrap gap-2 items-center text-xs">
        <strong className="mr-auto">{r.dimension}D · {r.classes.length} {l('классов','classes')} · Train {r.train} · Test {r.test}</strong>
        <Button size="sm" variant="outline" onClick={() => saveBlob(new Blob([JSON.stringify(r, null, 2)],
          {type:'application/json'}), id + '.json')}>{l('Отчёт','Report')} · JSON</Button>
        <Button size="sm" variant="outline" onClick={async () => {
          try { setError(''); await saveBlob(await api.jepaFeatures(id), id + '.npz') }
          catch (e) { setError(String(e)) }
        }}>{l('Признаки и классификатор','Features and probe')} · NPZ</Button>
      </div>
      {downloadError && <p role="alert" className="text-sm text-destructive">{downloadError}</p>}
      <p className="text-xs text-muted-foreground">
        {r.settings.device.toUpperCase()} · Batch {r.settings.batch_size} · {r.settings.frames} {l('кадр(ов)','frame(s)')}
        {r.seconds != null && ' · ' + r.seconds.toFixed(1) + ' s'}
        {r.peak_mib != null && ' · Peak ' + r.peak_mib.toFixed(1) + ' MiB'}
      </p>
      <div className="grid gap-3 sm:grid-cols-2">
        {(['linear','knn'] as const).map(key => <button key={key} type="button" aria-pressed={metric === key}
          onClick={() => setMetric(key)} className={'text-left p-4 border rounded-lg ' + (metric === key ? 'border-primary bg-muted' : '')}>
          <div className="text-xs font-semibold">{names[key]}</div>
          <div className="text-2xl tabular-nums mt-1">{percent(r[key].accuracy)}</div>
          <span className="text-xs text-muted-foreground">{l('Средняя полнота по классам','Balanced accuracy')} · {percent(r[key].balanced)}</span>
        </button>)}
      </div>
      <p className="text-xs text-muted-foreground">{l('Точность на test. Выберите метод, чтобы разобрать его ошибки. Линейная голова обучалась 100 шагов на стандартизованных признаках. k-NN использует косинусную близость и простое голосование.',
        'Test accuracy. Select a method to inspect its errors. The linear head trained for 100 steps on standardized features. k-NN uses cosine similarity and majority voting.')}</p>
    </Card>
    <Card className="p-4 space-y-3">
      <div className="flex flex-wrap gap-2 items-center">
        <h3 className="font-semibold mr-auto">{l('Карта признаков','Embedding map')} · PCA</h3>
        <Select className="w-40" aria-label="Split" value={filter} onChange={e => setFilter(e.target.value)}
          options={[{value:'all',label:l('Все точки','All points')},{value:'train',label:'Train'},{value:'test',label:'Test'},
            {value:'errors',label:l('Ошибки','Errors')}]}/>
        <Select className="w-44" aria-label="Class" value={label} onChange={e => setLabel(e.target.value)}
          options={[{value:'',label:l('Все классы','All classes')},...r.classes.map(value => ({value, label:value}))]}/>
      </div>
      <p className="text-xs text-muted-foreground">PC1 · {percent(r.variance[0])}　 PC2 · {percent(r.variance[1])}　 ○ Train　 ● Test　 · {points.length} / {r.points.length}</p>
      <div className="flex flex-wrap gap-3 text-xs max-h-20 overflow-auto">
        {r.classes.map((name,i) => <button key={name} onClick={() => setLabel(label === name ? '' : name)}>
          <span style={{color:color(i)}}>● </span>{name}</button>)}
      </div>
      {point ? <>
        <svg viewBox="0 0 600 296" role="img" aria-label="PCA" className="w-full max-h-96 bg-muted/50 rounded-lg">
          {[1,2,3,4,5].map(i => <path key={i} d={'M '+(i*100)+' 0 V296 M0 '+(i*50)+' H600'} stroke="currentColor" opacity=".08"/>)}
          {points.map(p => {
            const hue = color(r.classes.indexOf(p.label))
            return <circle key={p.name} cx={x(p.x)} cy={y(p.y)} r={points.length > 250 ? 3 : 5}
              stroke={hue} strokeWidth={1.6} fill={p.split === 'train' ? 'transparent' : hue}
              onClick={() => setSelected(p.name)} className="cursor-pointer">
              <title>{p.name} · {p.label} · {p.split}</title>
            </circle>
          })}
          <circle cx={x(point.x)} cy={y(point.y)} r={9} fill="none" stroke="currentColor" pointerEvents="none"/>
        </svg>
        <Select aria-label="Sample" value={point.name} onChange={e => setSelected(e.target.value)}
          options={points.map(p => ({value:p.name,label:p.split + ' · ' + p.name}))}/>
        {r.settings.previews && point.index != null && <div className="flex flex-wrap gap-3">
          <Preview key={'sample'+point.index} id={id} index={point.index} title={l('Пример','Sample') + ' · ' + point.label}/>
          {point.nearest_index != null && <Preview key={'train'+point.nearest_index} id={id} index={point.nearest_index}
            title={l('Ближайший сосед','Nearest neighbor') + ' · ' + r.points[point.nearest_index].label}/>}
        </div>}
        <div className="text-sm space-y-1 break-words">
          <strong>{l('Класс','Class')} · {point.label}</strong>
          {point.split === 'test' && <>
            <p>Linear · {point.linear} {point.linear === point.label ? '✓' : '✗'}　 k-NN · {point.knn} {point.knn === point.label ? '✓' : '✗'}</p>
            <p className="text-xs">{l('Ближайший пример train','Nearest training sample')} · {point.nearest} · cos {point.cosine?.toFixed(4)}</p>
          </>}
        </div>
      </> : <p className="text-sm">{l('Нет точек для этого фильтра.','No points match the filter.')}</p>}
      <p className="text-xs text-muted-foreground">{l('PCA обучена на train. Проценты отражают долю дисперсии на каждой оси. Соседи определяются в исходном пространстве признаков.',
        'PCA fits train only. Percentages show variance explained per axis. Neighbors use the original feature space.')}</p>
      <details className="text-sm">
        <summary className="cursor-pointer">{l('Матрица ошибок','Confusion matrix')} · {names[metric]}</summary>
        <p className="text-xs my-2">{l('Строки — истинный класс, столбцы — предсказание.','Rows are ground truth, columns are predictions.')}</p>
        <div className="overflow-auto max-h-80"><table className="text-xs tabular-nums text-center">
          <thead><tr><th/>{r.classes.map(cls => <th className="p-2" key={cls}>{cls}</th>)}</tr></thead>
          <tbody>{r[metric].confusion.map((row,i) => <tr key={i}><th className="p-2">{r.classes[i]}</th>
            {row.map((count,j) => <td key={j} className={i===j?'bg-muted font-semibold':count?'text-destructive':''}>{count}</td>)}
          </tr>)}</tbody>
        </table></div>
      </details>
    </Card>
  </div>
}
