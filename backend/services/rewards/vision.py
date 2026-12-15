"""Reference-based scoring for multimodal rollouts."""
from .blend import breakdown
from .registry import validate


def completion_text(completion):
    if isinstance(completion, str):
        return completion
    return '\n'.join(str(item.get('content', '')) for item in completion)


def reward_function(kind, observer=None, *, secondary=None, recipe=None, observe=None):
    validate('vlm', kind)
    if recipe:
        from .recipe import Recipe, evaluate_recipe
        recipe = Recipe.model_validate(recipe)

    def score(completions, answer, **kwargs):
        results = []
        for completion, target in zip(completions, answer, strict=True):
            text = completion_text(completion)
            if recipe:
                result = evaluate_recipe('vlm', recipe, text, str(target))
                if observe:
                    observe(result['parts'])
            else:
                result = breakdown('vlm', kind, secondary, text, str(target))
            results.append(result['total'])
        if observer:
            observer(completions, results)
        return results
    score.__name__ = kind
    return score
