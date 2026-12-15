import { useTranslation } from 'react-i18next'
import { Slider } from '@/components/ui/slider'

export function ScoringBatch({ value, onChange }: { value: number; onChange: (size: number) => void }) {
  const ru = useTranslation().i18n.language.startsWith('ru')
  return (
    <div className="space-y-1">
      <Slider label={ru ? 'Ответов за один проход оценки' : 'Responses per scoring pass'}
        min={1} max={4} step={1} value={value} onValueChange={onChange} />
      <p className="text-[11px] leading-relaxed text-muted-foreground">
        {ru
          ? '1 экономит память. При 2–4 ответы одинаковой длины оцениваются вместе. Это может ускорить расчёт и немного изменить результат в BF16. При нехватке VRAM пакет уменьшается.'
          : '1 saves memory. At 2–4, equal-length responses are scored together. This can speed up scoring and slightly change BF16 results. Batches shrink if VRAM runs low.'}
      </p>
    </div>
  )
}
