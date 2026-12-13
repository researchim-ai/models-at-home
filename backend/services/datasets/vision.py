import copy


def prompt_and_answer(example):
    """Remove only the last assistant turn; never expose its answer in rollout input."""
    from homellm.training.vlm_data import _assistant_text_from_content
    messages = copy.deepcopy(example['messages'])
    if not messages or messages[-1]['role'] != 'assistant':
        raise ValueError('GRPO needs a final assistant reference answer')
    answer = _assistant_text_from_content(messages.pop()['content']).strip()
    if not answer or not messages or messages[-1]['role'] != 'user':
        raise ValueError('GRPO requires a user prompt followed by a nonempty assistant answer')
    # The processor receives images separately. Do not retain local URLs.
    for message in messages:
        if isinstance(message['content'], list):
            message['content'] = [({'type': 'image'} if item.get('type') == 'image' else item)
                                  for item in message['content']]
    return messages, answer
