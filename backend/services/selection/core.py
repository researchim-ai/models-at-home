"""Selection rules independent of the inference runtime."""
import json
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.services.lesson import Guide
from backend.services.rewards.recipe import EXTERNAL, Recipe, evaluate_recipe

METHODS = {
    'rejection': ('Rejection Sampling', '2308.08998', Guide(
        'keep(y) = 1[R(y) ≥ τ]',
        ('Keep all distinct answers meeting a reward threshold.',
         'Оставляем все разные ответы с наградой не ниже порога.'),
        ('Raise the threshold and compare coverage.', 'Повысьте порог и сравните долю вопросов с ответом.'),
        ('Easy questions may dominate the dataset.', 'У простых вопросов может оказаться слишком много примеров.'))),
    'best_of_n': ('Best-of-N', '2406.00832', Guide(
        'y* = argmax R(yᵢ),  R(y*) ≥ τ',
        ('Keep one highest-scoring answer per prompt. First wins ties.',
         'Берём лучший ответ на вопрос, если он прошёл порог. При равенстве выигрывает первый.'),
        ('Compare 2 and 8 candidates.', 'Сравните 2 и 8 кандидатов.'),
        ('Check ties and zero-score winners.', 'Проверьте ничьи и победителей с нулевой наградой.'))),
    'star': ('STaR', '2203.14465', Guide(
        'generate → verify → retry with hint → verify → LoRA → repeat',
        ('Retry failures with a private answer hint. Fit a fresh adapter on verified solutions each round.',
         'При ошибке даём модели эталон для повторной попытки. В каждом раунде обучаем новый адаптер на проверенных решениях.'),
        ('Compare unassisted coverage between rounds.', 'Сравните долю решений без подсказок между раундами.'),
        ('An exact final answer does not verify the explanation.', 'Верный итог не гарантирует правильность объяснения.'))),
}


def catalog():
    return [dict(id=k,label=name,paper=paper,en=g.localized('en'),ru=g.localized('ru'))
            for k,(name,paper,g) in METHODS.items()]


class Settings(BaseModel):
    model_config = ConfigDict(extra='forbid', allow_inf_nan=False)
    method: str
    dataset: str = Field(min_length=1,max_length=4096)
    source: Literal['file','generate'] = 'file'
    model: str = Field(default='',max_length=4096)
    recipe: Recipe = Field(default_factory=lambda: Recipe(terms=[dict(id='exact_match',weight=1)]))
    threshold: float = 1
    n: int = Field(default=4,ge=1,le=32)
    limit: int = Field(default=100,ge=1,le=100000)
    seed: int = Field(default=42,ge=0,le=2147483647)
    device: Literal['cuda','cpu'] = 'cuda'
    gpu: int = Field(default=0,ge=0,le=255)
    temperature: float = Field(default=.7,ge=.01,le=2)
    max_tokens: int = Field(default=128,ge=4,le=2048)
    rounds: int = Field(default=2,ge=1,le=8)
    learning_rate: float = Field(default=.0001,gt=0,le=.01)

    @model_validator(mode='after')
    def check(self):
        if self.method not in METHODS:
            raise ValueError('Unknown selection method')
        if self.method=='star' and self.source!='generate':
            raise ValueError('STaR requires live generation')
        if self.source=='generate' and not self.model.strip():
            raise ValueError('Choose a local language model')
        if any(t.id in EXTERNAL for t in self.recipe.terms):
            raise ValueError('Use local Reward Lab rules without external evaluators')
        return self

    def local(self):
        data = Path(self.dataset).expanduser().resolve()
        if not data.is_file():
            raise ValueError('Choose an existing JSONL dataset')
        model = ''
        if self.source=='generate':
            folder = Path(self.model).expanduser().resolve()
            if not (folder/'config.json').is_file() or not any(folder.glob('*.safetensors')):
                raise ValueError('Choose a local Hugging Face model with safetensors weights')
            model = str(folder)
        return self.model_copy(update=dict(dataset=str(data),model=model))


def questions(c):
    seen = set()
    with open(c.dataset, encoding='utf-8-sig') as file:
        for index,line in enumerate(file,1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                prompt, reference = row['prompt'],row['reference']
                if not all(isinstance(s,str) and s.strip() and len(s)<=32768 for s in (prompt,reference)):
                    raise ValueError('Expected nonempty prompt and reference strings')
                if prompt.strip() in seen:
                    raise ValueError('Duplicate prompt')
                seen.add(prompt.strip())
                answers = row.get('candidates') if c.source=='file' else []
                if c.source=='file' and not (isinstance(answers,list) and 1<=len(answers)<=32 and
                        all(isinstance(x,str) and len(x)<=32768 for x in answers)):
                    raise ValueError('Expected candidates as 1–32 strings')
                if c.method=='star' and len(reference.strip().splitlines())!=1:
                    raise ValueError('STaR expects a single-line reference')
                if c.method!='star':
                    evaluate_recipe('llm',c.recipe,'',reference)
            except (TypeError,KeyError,ValueError) as exc:
                raise ValueError(f'JSONL line {index}: {exc}') from exc
            yield prompt,reference.strip(),answers
            if len(seen)>=c.limit:
                break
    if not seen:
        raise ValueError('Empty dataset')


def select(c, answers, reference, hinted=False):
    """Keep provenance for rejected answers, including empty and duplicate samples."""
    seen, report = set(), []
    for raw in answers:
        clean = raw.strip()
        reason = 'empty' if not clean else 'duplicate' if clean in seen else ''
        seen.add(clean)
        if c.method=='star':
            match = re.fullmatch(r'(.+?)\nFINAL:[ \t]*([^\n]+)',clean,re.S)
            correct = bool(match and match[1].strip() and match[2].strip()==reference
                           and not re.search(r'(?im)^\s*(FINAL:|PRIVATE_HINT:)',match[1]))
            scores = dict(total=float(correct),parts=[])
            if not correct:
                reason = reason or 'invalid_solution'
        else:
            scores = evaluate_recipe('llm',c.recipe,clean,reference)
            if scores['total']<c.threshold:
                reason = reason or 'below_threshold'
        report.append(dict(answer=raw,hinted=hinted,reason=reason,**scores))
    eligible = [r for r in report if not r['reason']]
    if eligible and c.method!='rejection':
        winner = max(eligible,key=lambda r:r['total'])
        for item in eligible:
            if item is not winner:
                item['reason'] = 'tie' if item['total']==winner['total'] else 'lower_score'
    return report


def messages(prompt, answer):
    return [dict(role='user',content=prompt),dict(role='assistant',content=answer)]
