"""Load the native rule engine only inside a training worker."""


def build_reward(config):
    from .registry import EXTENSIONS
    from .blend import breakdown
    from homellm.training.rl.rewards.base import UniversalRuleReward, RewardFunction

    key = config.get('grpo_reward_fn')
    secondary = config.get('grpo_secondary_reward')
    if key in EXTENSIONS or secondary:
        class ScalarReward(RewardFunction):
            def __call__(self, completion, reference_answer, **kwargs):
                return breakdown('llm', key, secondary, completion, reference_answer)['total']

        return ScalarReward()

    return UniversalRuleReward.from_config(config['grpo_reward_rules'])
