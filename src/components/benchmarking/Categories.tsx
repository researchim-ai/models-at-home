import {Button} from '@/components/ui/button'
import {useCopy} from '@/components/lab/Common'
import type {BenchmarkCategory} from '@/api/benchmark-types'
export function Categories({items,value,onSelect}:{items:BenchmarkCategory[];value:string;onSelect:(id:string)=>void}){
 const l=useCopy()
 return <section aria-label={l('Категории бенчмарков','Benchmark categories')} className="space-y-2"><h3 className="text-xs font-semibold">{l('Категории','Categories')}</h3><div className="flex flex-wrap gap-2">{items.map(item=><Button key={item.id} size="sm" variant={value===item.id?'default':'outline'} aria-pressed={value===item.id} onClick={()=>onSelect(item.id)}>{l(item.name_ru,item.name_en)}<span className="ml-1 text-[10px] opacity-70">{item.count}</span></Button>)}</div></section>
}
