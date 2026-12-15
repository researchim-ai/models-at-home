"""Bounded text tool environment. Dataset values are observations, never executed."""
from decimal import Decimal, localcontext
import re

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
        if not re.fullmatch(r'[\w.-]{1,64}', name) or not isinstance(state,dict):
            raise ValueError('Invalid state identifier or contents')
        observation = state.get('observation')
        edges = state.get('actions', {})
        if not isinstance(observation, str) or not 1 <= len(observation) <= 512:
            raise ValueError('States require a short observation')
        if not isinstance(edges, dict) or len(edges)>32 or (name == goal and edges):
            raise ValueError('Maximum 32 state actions. Goal must be terminal.')
        for action, target in edges.items():
            if not re.fullmatch(r'[\w.-]{1,64}', action) or not isinstance(target,str) or target not in states:
                raise ValueError('Invalid action or target state')
    reachable = {start}
    for _ in range(turns - 1):
        reachable |= {n for s in reachable for n in states[s].get('actions',{}).values()}
        if goal in reachable:
            return
    raise ValueError('Goal unreachable within policy_turns including the final answer')


def step_environment(graph, state, action):
    states = graph['states']
    target = states[state].get('actions', {}).get(action)
    following = target or state
    observation = states[following]['observation'] if target else 'Invalid action'
    return following, observation, dict(tool='ACT',key=action[:64],found=bool(target),
                                       state=state,next_state=following,goal=following==graph['goal'])


def lookup_table(example, turns=32):
    tools = example['metadata'].get('policy_tools', ['LOOKUP'])
    if not isinstance(tools, list) or not tools or any(t not in ('LOOKUP', 'SEARCH', 'CALC', 'ACT') for t in tools):
        raise ValueError('policy_tools must be a non-empty list of LOOKUP, SEARCH, CALC or ACT')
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
        return table.get(key, 'Unknown key'), dict(key=key[:64], found=key in table)
    trace = dict(tool=tool, key=key[:64], found=False)
    if tool == 'SEARCH':
        query = key.casefold()
        matches = [k for k, v in table.items() if query in k.casefold() or query in v.casefold()] if 1 <= len(key) <= 64 else []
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


def interact(trainer, inputs, completions, example, validation):
    """Continue sampled trajectories after tool calls. Keep observations visible but loss-masked."""
    torch = trainer.torch
    tokenizer = trainer.tokenizer
    table = lookup_table(example, trainer.config['policy_turns'])
    tools = example['metadata'].get('policy_tools', ['LOOKUP'])
    budget = trainer._generation_limit()
    lengths, masks, answers, calls = [], [], [], []
    for index, initial in enumerate(completions):
        graph = example['metadata']['environment'] if 'ACT' in tools else None
        state = graph['start'] if graph else None
        trajectory = turn = initial
        mask = torch.ones(len(turn))
        spent = len(turn)
        trace = []
        for number in range(trainer.config['policy_turns']):
            text = tokenizer.decode(turn, skip_special_tokens=True).strip()
            tool, space, key = text.partition(' ')
            if not space or tool not in tools:
                break
            key = key.strip()
            # Never score an unfinished tool request as a final answer.
            text = ''
            if number + 1 == trainer.config['policy_turns'] or spent >= budget:
                break
            if tool == 'ACT':
                state, observation, call = step_environment(graph, state, key)
            else:
                observation, call = observe(tool, key, table)
            feedback = tokenizer.encode(f'\nObservation: {observation}\nAssistant: ', add_special_tokens=False)
            remaining = budget - len(trajectory) - len(feedback)
            if remaining <= 0 or not feedback:
                break
            trace.append(call)
            prefix = torch.cat((trajectory, trajectory.new_tensor(feedback)))
            sequence = torch.cat((inputs['input_ids'], prefix[None]), 1)
            generated = trainer.model.generate(
                **sequence_inputs(inputs, sequence), max_new_tokens=remaining,
                do_sample=validation is None, num_beams=1, num_return_sequences=1,
                temperature=trainer.rl.temperature if validation is None else None,
                top_p=1. if validation is None else None, top_k=0 if validation is None else None,
                pad_token_id=tokenizer.pad_token_id, use_cache=True,
            )
            turn = split_completions(generated, sequence.size(1), trainer.model.generation_config.eos_token_id)[0]
            spent += len(turn)
            trajectory = torch.cat((prefix, turn))
            mask = torch.cat((mask, torch.zeros(len(feedback)), torch.ones(len(turn))))
        completions[index] = trajectory
        answers.append(text)
        masks.append(mask)
        lengths.append(spent)
        calls.append(trace)
    return answers, masks, lengths, calls
