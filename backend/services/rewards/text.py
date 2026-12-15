"""Load the native rule engine only inside a training worker."""


def build_reward(config, *, observe=None):
    from .registry import EXTENSIONS
    from .blend import breakdown
    from homellm.training.rl.rewards.base import UniversalRuleReward, RewardFunction

    key = config.get('grpo_reward_fn')
    secondary = config.get('grpo_secondary_reward')
    if config.get('grpo_reward_recipe'):
        from .recipe import Recipe, evaluate_recipe
        recipe = Recipe.model_validate(config['grpo_reward_recipe'])

        class LabReward(RewardFunction):
            def __call__(self, completion, reference_answer, **kwargs):
                result = evaluate_recipe('llm', recipe, completion, reference_answer)
                if observe:
                    observe(result['parts'])
                return result['total']

        return LabReward()

    if key in EXTENSIONS or secondary:
        class ScalarReward(RewardFunction):
            def __call__(self, completion, reference_answer, **kwargs):
                return breakdown('llm', key, secondary, completion, reference_answer)['total']

        return ScalarReward()

    return UniversalRuleReward.from_config(config['grpo_reward_rules'])
