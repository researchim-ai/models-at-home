"""Bounded text tool environment. Dataset values are observations, never executed."""

import re
from decimal import Decimal, localcontext

from .policy import sequence_inputs, split_completions


def validate_environment(metadata, turns=32):
    """Finite per-row environment. Each edge is a literal action, never code."""
    graph = metadata.get('environment')
    if not isinstance(graph, dict) or set(graph) != {'start', 'goal', 'states'}:
        raise ValueError('environment must contain start, goal and states')
    states = graph['states']
    if not isinstance(states, dict) or not 2 <= len(states) <= 128:
        raise ValueError('Expected 2–128 environment states')
    start, goal = graph['start'], graph['goal']
    if not all(isinstance(s, str) and s in states for s in (start, goal)) or start == goal:
        raise ValueError('Choose distinct start and goal states')
    for name, state in states.items():
        if not re.fullmatch(r'[\w.-]{1,64}', name) or not isinstance(state, dict):
            raise ValueError('Invalid state identifier or contents')
        observation = state.get('observation')
        edges = state.get('actions', {})
        if not isinstance(observation, str) or not 1 <= len(observation) <= 512:
            raise ValueError('States require a short observation')
        if not isinstance(edges, dict) or len(edges) > 32 or (name == goal and edges):
            raise ValueError('Maximum 32 state actions. Goal must be terminal.')
        for action, target in edges.items():
            if (
                not re.fullmatch(r'[\w.-]{1,64}', action)
                or not isinstance(target, str)
                or target not in states
            ):
                raise ValueError('Invalid action or target state')
    reachable = {start}
    for _ in range(turns - 1):
        reachable |= {n for s in reachable for n in states[s].get('actions', {}).values()}
        if goal in reachable:
            return
    raise ValueError('Goal unreachable within policy_turns including the final answer')


def step_environment(graph, state, action):
    states = graph['states']
    target = states[state].get('actions', {}).get(action)
    following = target or state
    observation = states[following]['observation'] if target else 'Invalid action'
    return (
        following,
        observation,
        {
            'tool': 'ACT',
            'key': action[:64],
            'found': bool(target),
            'state': state,
            'next_state': following,
            'goal': following == graph['goal'],
        },
    )


def turn_limit(example, turns):
    limit = example['metadata'].get('policy_turn_limit', turns)
    if type(limit) is not int or not 1 <= limit <= 32:
        raise ValueError('policy_turn_limit must be an integer from 1 to 32')
    return min(limit, turns)


def lookup_table(example, turns=32):
    turns = turn_limit(example, turns)
    tools = example['metadata'].get('policy_tools', ['LOOKUP'])
    if (
        not isinstance(tools, list)
        or not tools
        or any(t not in ('LOOKUP', 'SEARCH', 'CALC', 'ACT') for t in tools)
    ):
        raise ValueError('policy_tools must be a non-empty list of LOOKUP, SEARCH, CALC or ACT')
    required = example['metadata'].get('required_tools', [])
    if not isinstance(required, list) or any(t not in tools for t in required) or len(required) >= turns:
        raise ValueError('Required tools must be available with a turn left for the final answer')
    calls = example['metadata'].get('required_calls', [])
    if (
        not isinstance(calls, list)
        or len(calls) >= turns
        or any(
            not isinstance(pair, list)
            or len(pair) != 2
            or pair[0] not in tools
            or not isinstance(pair[1], str)
            or not 1 <= len(pair[1]) <= 64
            for pair in calls
        )
    ):
        raise ValueError('required_calls must be ordered [tool, argument] pairs with a final turn left')
    if 'ACT' in tools:
        validate_environment(example['metadata'], turns)
    if not ('LOOKUP' in tools or 'SEARCH' in tools):
        return {}
    table = example['metadata'].get('lookup')
    if not isinstance(table, dict) or not 1 <= len(table) <= 128:
        raise ValueError('Multi-turn lookup requires a lookup object with 1–128 entries per row')
    for key, value in table.items():
        if not re.fullmatch(r'[\w.-]{1,64}', key) or not isinstance(value, str) or len(value) > 1024:
            raise ValueError('Lookup requires short keys and string values up to 1024 characters')
    return table


def observe(tool, key, table):
    """No executable expressions or I/O. Return only bounded observations and trace metadata."""
    if tool == 'LOOKUP':
        return table.get(key, 'Unknown key'), {'key': key[:64], 'found': key in table}
    trace = {'tool': tool, 'key': key[:64], 'found': False}
    if tool == 'SEARCH':
        query = key.casefold()
        matches = (
            [k for k, v in table.items() if query in k.casefold() or query in v.casefold()]
            if 1 <= len(key) <= 64
            else []
        )
        trace.update(found=bool(matches), count=len(matches))
        return ', '.join(matches[:5]) or 'No matches', trace
    if tool != 'CALC':
        raise ValueError('Unsupported tool')
    number = r'([+-]?[0-9]{1,12}(?:[.][0-9]{1,8})?)'
    match = re.fullmatch(number + r' *([+*/-]) *' + number, key) if len(key) <= 64 else None
    if not match:
        return 'Expected number operator number', trace
    left, op, right = match.groups()
    a, b = Decimal(left), Decimal(right)
    if op == '/' and not b:
        return 'Division by zero', trace
    with localcontext() as ctx:
        ctx.prec = 40
        result = {'+': ctx.add, '-': ctx.subtract, '*': ctx.multiply, '/': ctx.divide}[op](a, b)
        trace['found'] = True
        return format(result.normalize(), 'f'), trace


def feedback_tokens(tokenizer, observation, previous, chat, frame=None, processor=None):
    """Append just the chat boundary and observation, preserving every sampled token."""
    fallback = f'\nObservation: {observation}\nAssistant: '
    def encode(text):
        if frame is None:
            return tokenizer.encode(text, add_special_tokens=False)
        before, separator, after = text.partition('Observation: ')
        if not separator:
            raise ValueError('Chat template did not preserve the observation boundary')
        return (tokenizer.encode(before, add_special_tokens=False) + frame['tokens']
                + tokenizer.encode(separator + after, add_special_tokens=False))

    renderer = processor if getattr(processor, 'chat_template', None) else tokenizer
    if not chat or not getattr(renderer, 'chat_template', None):
        return encode(fallback)
    marker = 'MAH_ASSISTANT_BOUNDARY_93a'
    def content(text):
        return [{'type': 'text', 'text': text}] if processor is not None else text

    rendered = renderer.apply_chat_template(
        [
            {'role': 'user', 'content': content('Task')},
            {'role': 'assistant', 'content': content(marker)},
            {'role': 'user', 'content': content('Observation: ' + observation)},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    _, found, tail = rendered.partition(marker)
    if not found or not tail:
        return encode(fallback)
    suffix = encode(tail)
    # A sampled end-of-turn token is already present and keeps its policy loss.
    if suffix and suffix[0] in tokenizer.all_special_ids and suffix[0] == previous:
        suffix = suffix[1:]
    return suffix


def initial_messages(example, turns, prompt=None):
    from backend.services.environments.online import Episode, needs_interaction

    prompt = example['messages'] if prompt is None else prompt
    if needs_interaction(example['metadata']) and turns < 2:
        raise ValueError('Interactive tasks require multiple policy turns')
    if 'ACT' in (example['metadata'].get('policy_tools') or []):
        initial = Episode(example, turns).reset()
        suffix = '\nObservation: ' + initial
        content = prompt[-1]['content']
        content = content + suffix if isinstance(content, str) else [*content, {'type': 'text', 'text': suffix}]
        prompt = [*prompt[:-1], dict(prompt[-1], content=content)]
    return prompt


def interact(trainer, inputs, completions, example, validation, *, tokenizer=None, suppressed=None, visual=None):
    """Continue sampled trajectories using the training model on the current GPU."""
    torch = trainer.torch
    tokenizer = tokenizer if tokenizer is not None else trainer.tokenizer

    def respond(prefix, remaining, index, number):
        sequence = torch.cat((inputs['input_ids'], prefix[None]), 1)
        full = sequence_inputs(inputs, sequence)
        if visual is not None:
            from .frames import with_frames
            full = with_frames(full, visual.histories[index])
        generated = trainer.model.generate(
            **full,
            max_new_tokens=remaining,
            do_sample=validation is None,
            num_beams=1,
            num_return_sequences=1,
            temperature=trainer.rl.temperature if validation is None else None,
            top_p=1.0 if validation is None else None,
            top_k=0 if validation is None else None,
            pad_token_id=tokenizer.pad_token_id,
            **({'suppress_tokens': suppressed} if suppressed else {}),
            use_cache=True,
        )
        return split_completions(
            generated, sequence.size(1), trainer.model.generation_config.eos_token_id
        )[0]

    return run_turns(
        tokenizer,
        completions,
        example,
        trainer.config['policy_turns'],
        trainer._generation_limit(),
        respond,
        record=trainer.config.get('policy_record_observations', False),
        visual=visual,
        processor=getattr(trainer, 'processor', None),
    )


def run_turns(tokenizer, completions, example, turns, budget, respond, *, record=False, visual=None, processor=None):
    """Run isolated tool episodes on either sampler. Only model tokens contribute to the loss."""
    import torch

    from backend.services.environments.online import Episode

    tools = example['metadata'].get('policy_tools', ['LOOKUP'])
    turns = turn_limit(example, turns)
    lengths, masks, answers, calls = [], [], [], []
    for index, initial in enumerate(completions):
        episode = Episode(example, turns)
        trajectory = turn = initial
        mask = torch.ones(len(turn))
        spent = len(turn)
        trace = []
        for number in range(turns):
            text = tokenizer.decode(turn, skip_special_tokens=True).strip()
            command = text.split(maxsplit=1)
            if len(command) != 2 or command[0] not in tools:
                break
            tool, key = command
            # Never score an unfinished tool request as a final answer.
            text = ''
            if number + 1 == turns or spent >= budget:
                break
            observation, call = episode.step(tool, key)
            frame = visual.offer(index, call) if visual is not None else None
            feedback = feedback_tokens(
                tokenizer,
                observation,
                int(turn[-1]),
                example['metadata'].get('observation_format') == 'chat',
                frame, processor,
            )
            remaining = budget - len(trajectory) - len(feedback)
            if remaining <= 0 or not feedback:
                break
            if frame is not None:
                visual.histories[index].append(frame)
                call['frame_tokens'] = len(frame['tokens'])
            if record:
                call['observation'] = observation[:256]
                call['truncated'] = len(observation) > 256 or len(key) > 64
            trace.append(call)
            prefix = torch.cat((trajectory, trajectory.new_tensor(feedback)))
            turn = respond(prefix, remaining, index, number)
            spent += len(turn)
            trajectory = torch.cat((prefix, turn))
            mask = torch.cat((mask, torch.zeros(len(feedback)), torch.ones(len(turn))))
        completions[index] = trajectory
        answers.append(text)
        masks.append(mask)
        lengths.append(spent)
        calls.append(trace)
    return answers, masks, lengths, calls


def interaction_rewards(trainer, example, texts, traces, rewards, validation):
    from backend.services.environments.online import Episode, needs_interaction

    if traces is not None and needs_interaction(example['metadata']):
        solved = [Episode.eligible(example['metadata'], calls, text)
                  for text, calls in zip(texts, traces, strict=True)]
        rewards = rewards.masked_fill(~trainer.torch.tensor(solved, device=rewards.device), 0.)
        if validation is None:
            trainer.policy_stats['episodes'] = trainer.policy_stats.get('episodes', 0) + len(traces)
            trainer.policy_stats['goals'] = trainer.policy_stats.get('goals', 0) + sum(solved)
    if validation is not None:
        if traces is not None and getattr(trainer, '_in_validation', False):
            # Record only tool names and outcomes. Keep dataset text and tool arguments private.
            calls = traces[0]
            trainer._validation_trace = {
                'tools': [call.get('tool', 'LOOKUP') + ('+' if call['found'] else '-') for call in calls],
                'answered': bool(texts[0].strip()),
                'eligible': Episode.eligible(example['metadata'], calls, texts[0]),
            }
        return rewards
    if traces is not None:
        counts = trainer.policy_stats.setdefault('tools', {})
        for trace in traces:
            for call in trace:
                item = counts.setdefault(call.get('tool', 'LOOKUP'), dict(calls=0, hits=0))
                item['calls'] += 1
                item['hits'] += int(call['found'])
        trainer.policy_stats['lookups'] = trainer.policy_stats.get('lookups', 0) + sum(map(len, traces))
        trainer.policy_stats['hits'] = trainer.policy_stats.get('hits', 0) + sum(
            call['found'] for trace in traces for call in trace
        )
    return rewards
