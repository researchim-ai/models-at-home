"""Trusted, seeded task factories. A dataset contains scenarios, never executable code."""

import json
import random
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Scenario:
    name: str
    turns: int
    tools: tuple[str, ...]
    build: Callable[[random.Random, int], tuple[str, str, dict]]

    # Fixed demonstrations use separate identifiers and values outside the sampled tasks.
    demonstration: tuple[str, ...] = ()
    advanced: bool = False

    def task(self, seed, *, variant=0):
        prompt, answer, context = self.build(random.Random(seed), seed)
        if variant:
            prompt = rephrase(prompt, variant)
        messages = [
            {'role': 'user' if i % 2 == 0 else 'assistant', 'content': content}
            for i, content in enumerate(self.demonstration)
        ]
        return dict(
            messages=messages
            + [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}],
            observation_format='chat',
            task_name=self.name,
            prompt=prompt,
            answer=answer,
            policy_tools=list(self.tools),
            required_tools=list(self.tools),
            **context,
        )


def rephrase(prompt, variant):
    # Keep identifiers, commands, quantities and their order literal.
    phrases = (
        ('Send ', 'Issue ', 'Run '),
        ('Use CALC', 'Calculate with CALC', 'Run CALC'),
        ('Return only', 'Reply with just', 'Give only'),
        ('Find the price of', 'Check the unit cost of', 'What is the price of'),
        ('Take the', 'Go through the', 'Choose the'),
        ('Follow ticket', 'Trace the records for ticket', 'Start with ticket'),
        ('Order ', 'Purchase ', 'Request '),
        ('End each command immediately.', 'Wait after each command.', 'One command per turn.'),
    )
    for original, first, second in phrases:
        prompt = prompt.replace(original, first if variant == 1 else second)
    return (
        'Use a separate turn for each tool. ' if variant == 1 else 'Wait for each observation. '
    ) + prompt


def warehouse(rng, seed):
    aisle = rng.choice(['east', 'west', 'north', 'south'])
    code = str(rng.randrange(10000, 100000))
    states = {
        'dock': {'observation': f'Parcel is in aisle {aisle}.', 'actions': {aisle: 'aisle'}},
        'aisle': {'observation': 'At the locker. Use ACT open.', 'actions': {'open': 'locker'}},
        'locker': {'observation': 'Parcel code: ' + code},
    }
    return (
        (
            f'Order {seed}. Send ACT followed by the aisle, then ACT open. '
            'End each command immediately. Finally return only the parcel code.'
        ),
        code,
        {'environment': {'start': 'dock', 'goal': 'locker', 'states': states}},
    )


def inventory(rng, seed):
    products = [f'part{seed}_{i}' for i in range(6)]
    rng.shuffle(products)
    table = {
        f'sku{rng.randrange(1000, 9999)}_{i}': f'{part} price {rng.randrange(10, 999)}'
        for i, part in enumerate(products)
    }
    key = rng.choice(list(table))
    name, _, price = table[key].split()
    return (
        (
            f'Find the price of {name}. Send SEARCH {name}, wait, then LOOKUP the returned key. '
            'End each tool command immediately. Return only the price.'
        ),
        price,
        {'lookup': table, 'required_calls': [['SEARCH', name], ['LOOKUP', key]]},
    )


def calculator(rng, seed):
    left, right = rng.randrange(100, 999), rng.randrange(12, 97)
    return (
        (
            f'Invoice {seed}. Send CALC {left} * {right} and end the turn. '
            'After the observation return only the number.'
        ),
        str(left * right),
        {'required_calls': [['CALC', f'{left} * {right}']]},
    )


def linked(rng, seed):
    ticket = f'ticket{seed}'
    vendor, shelf = f'vendor{rng.randrange(100, 999)}', f'shelf{rng.randrange(100, 999)}'
    code = str(rng.randrange(10000, 100000))
    return (
        (
            f'Follow ticket {ticket}. LOOKUP the ticket, then its vendor, then the shelf. '
            'Send one command per turn. Return only the final code.'
        ),
        code,
        {
            'lookup': {ticket: vendor, vendor: shelf, shelf: code},
            'required_calls': [['LOOKUP', key] for key in (ticket, vendor, shelf)],
        },
    )


def invoice(rng, seed):
    item, qty, price = f'item{seed}', rng.randrange(3, 40), rng.randrange(12, 500)
    return (
        (
            f'Order {qty} units of {item}. LOOKUP the item for its unit price. '
            'Use CALC price * quantity on the next turn. Return only the total.'
        ),
        str(price * qty),
        {
            'lookup': {item: str(price)},
            'required_calls': [['LOOKUP', item], ['CALC', f'{price} * {qty}']],
        },
    )


def dispatch(rng, seed):
    color = rng.choice(['red', 'blue', 'green'])
    doors = ['left', 'right', 'center']
    rng.shuffle(doors)
    gate = dict(zip(['red', 'blue', 'green'], doors, strict=True))
    key = f'box{rng.randrange(100, 999)}'
    code = str(rng.randrange(10000, 100000))
    states = {
        'hall': {
            'observation': ', '.join(f'{c} = {d}' for c, d in gate.items()),
            'actions': {d: 'counter' if c == color else 'detour' for c, d in gate.items()},
        },
        'detour': {'observation': 'Wrong door. Use ACT back.', 'actions': {'back': 'hall'}},
        'counter': {'observation': 'Use ACT scan.', 'actions': {'scan': 'done'}},
        'done': {'observation': f'Box ID: {key}'},
    }
    return (
        (
            f'Dispatch {seed}. Take the {color} door using ACT followed by the direction. '
            'Follow the scanner instruction. LOOKUP the box ID. End each command immediately. '
            'Return only the code.'
        ),
        code,
        {
            'environment': {'start': 'hall', 'goal': 'done', 'states': states},
            'lookup': {key: code},
            'required_calls': [['ACT', gate[color]], ['ACT', 'scan'], ['LOOKUP', key]],
        },
    )


def pickup(rng, seed):
    aisle = rng.choice(['east', 'west', 'north', 'south'])
    item = f'crate{rng.randrange(100, 999)}'
    weight, quantity = rng.randrange(12, 150), rng.randrange(3, 32)
    return (
        (
            f'Freight {seed}. Send ACT followed by the aisle. LOOKUP the crate ID to get its weight. '
            f'Use CALC weight * {quantity}. Return only the total weight. One command per turn.'
        ),
        str(weight * quantity),
        {
            'environment': {
                'start': 'dock',
                'goal': 'bay',
                'states': {
                    'dock': {'observation': f'Aisle: {aisle}', 'actions': {aisle: 'bay'}},
                    'bay': {'observation': f'Crate ID: {item}'},
                },
            },
            'lookup': {item: str(weight)},
            'required_calls': [['ACT', aisle], ['LOOKUP', item], ['CALC', f'{weight} * {quantity}']],
        },
    )


def tracking(rng, seed):
    package, depot, route = (
        f'parcel{seed}x',
        f'hub{rng.randrange(100, 999)}',
        f'route{rng.randrange(100, 999)}',
    )
    code = str(rng.randrange(10000, 100000))
    return (
        (
            f'Trace {package}. Send SEARCH {package}, LOOKUP the hub key, then LOOKUP the route ID. '
            'Return only the delivery code. End each command immediately.'
        ),
        code,
        {
            'lookup': {depot: f'{package} assigned to {route}', route: code, 'hubDemo': 'other parcel'},
            'required_calls': [['SEARCH', package], ['LOOKUP', depot], ['LOOKUP', route]],
        },
    )


SCENARIOS = {
    'warehouse': Scenario(
        'Warehouse',
        4,
        ('ACT',),
        warehouse,
        (
            (
                'Order demo. Send ACT followed by the aisle, then ACT open. End each command immediately. '
                'Finally return only the parcel code.\nObservation: Parcel is in aisle east.'
            ),
            'ACT east',
            'Observation: At the locker. Use ACT open.',
            'ACT open',
            'Observation: Parcel code: 01234',
            '01234',
        ),
    ),
    'inventory': Scenario(
        'Inventory',
        4,
        ('SEARCH', 'LOOKUP'),
        inventory,
        (
            (
                'Find the price of partDemo. Send SEARCH partDemo, wait, then LOOKUP the returned key. '
                'End each tool command immediately. Return only the price.'
            ),
            'SEARCH partDemo',
            'Observation: skuDemo',
            'LOOKUP skuDemo',
            'Observation: partDemo price 7',
            '7',
        ),
    ),
    'calculator': Scenario(
        'Calculator',
        3,
        ('CALC',),
        calculator,
        (
            'Invoice demo. Send CALC 7 * 9 and end the turn. After the observation return only the number.',
            'CALC 7 * 9',
            'Observation: 63',
            '63',
        ),
    ),
    'linked': Scenario(
        'Linked records',
        5,
        ('LOOKUP',),
        linked,
        (
            (
                'Follow ticket ticketDemo. LOOKUP the ticket, then its vendor, then the shelf. '
                'Send one command per turn. Return only the final code.'
            ),
            'LOOKUP ticketDemo',
            'Observation: vendorDemo',
            'LOOKUP vendorDemo',
            'Observation: shelfDemo',
            'LOOKUP shelfDemo',
            'Observation: 01234',
            '01234',
        ),
        advanced=True,
    ),
    'invoice': Scenario(
        'Invoice',
        4,
        ('LOOKUP', 'CALC'),
        invoice,
        (
            (
                'Order 2 units of itemDemo. LOOKUP the item for its unit price. '
                'Use CALC price * quantity on the next turn. Return only the total.'
            ),
            'LOOKUP itemDemo',
            'Observation: 7',
            'CALC 7 * 2',
            'Observation: 14',
            '14',
        ),
        advanced=True,
    ),
    'dispatch': Scenario(
        'Dispatch',
        6,
        ('ACT', 'LOOKUP'),
        dispatch,
        (
            (
                'Dispatch demo. Take the blue door using ACT followed by the direction. '
                'Follow the scanner instruction. LOOKUP the box ID. End each command immediately. '
                'Return only the code.\nObservation: red = center, blue = right, green = left'
            ),
            'ACT right',
            'Observation: Use ACT scan.',
            'ACT scan',
            'Observation: Box ID: boxDemo',
            'LOOKUP boxDemo',
            'Observation: 01234',
            '01234',
        ),
        advanced=True,
    ),
    'pickup': Scenario(
        'Freight',
        5,
        ('ACT', 'LOOKUP', 'CALC'),
        pickup,
        (
            'Freight demo. Send ACT followed by the aisle. LOOKUP the crate ID to get its weight. Use CALC weight * 2. Return only the total weight. One command per turn.\nObservation: Aisle: west',
            'ACT west',
            'Observation: Crate ID: crateDemo',
            'LOOKUP crateDemo',
            'Observation: 5',
            'CALC 5 * 2',
            'Observation: 10',
            '10',
        ),
        advanced=True,
    ),
    'tracking': Scenario(
        'Tracking',
        5,
        ('SEARCH', 'LOOKUP'),
        tracking,
        (
            'Trace parcelDemo. Send SEARCH parcelDemo, LOOKUP the hub key, then LOOKUP the route ID. Return only the delivery code. End each command immediately.',
            'SEARCH parcelDemo',
            'Observation: hubDemo',
            'LOOKUP hubDemo',
            'Observation: parcelDemo assigned to routeDemo',
            'LOOKUP routeDemo',
            'Observation: 01234',
            '01234',
        ),
        advanced=True,
    ),
}


def register_scenario(identifier: str, scenario: Scenario):
    """Register trusted code at startup. Never import code from datasets or HTTP."""
    import re

    if not re.fullmatch(r'[a-z][a-z0-9_-]{0,47}', identifier) or identifier in SCENARIOS:
        raise ValueError('Invalid or duplicate scenario ID')
    if (
        not scenario.name.strip()
        or len(scenario.name) > 80
        or any(item.name == scenario.name for item in SCENARIOS.values())
    ):
        raise ValueError('Choose a unique, short task name')
    if not 2 <= scenario.turns <= 32 or len(scenario.demonstration) % 2:
        raise ValueError('Check turn count and demonstration pairs')
    row = scenario.task(42)
    if not row['prompt'].strip() or not row['answer'].strip():
        raise ValueError('Provide a prompt and reference answer')
    Episode({'metadata': row}, scenario.turns)
    SCENARIOS[identifier] = scenario


def play(scenario: str, seed: int, actions: list[str]):
    """Rebuild a bounded episode from its inputs so undo needs no server state."""
    from backend.services.rewards.blend import component

    spec = SCENARIOS.get(scenario)
    if not spec or len(actions) > spec.turns:
        raise ValueError('Unknown scenario or too many turns')
    row = spec.task(seed)
    episode = Episode({'metadata': row}, spec.turns)
    initial = episode.reset()
    steps, calls = [], []
    done = passed = False
    for raw in actions:
        action = raw.strip()
        if done or not action or len(action) > 128:
            raise ValueError('Invalid action or episode already finished')
        parts = action.split(maxsplit=1)
        if len(parts) == 2 and parts[0] in spec.tools:
            done = len(steps) + 1 == spec.turns
            if done:
                observation, ok = '', False
            else:
                observation, call = episode.step(*parts)
                calls.append(call)
                ok = call['found']
        else:
            done = True
            passed = Episode.eligible(row, calls, action) and bool(
                component('llm', 'exact_match', action, row['answer'])
            )
            observation, ok = '', passed
        steps.append({'action': action, 'observation': observation, 'ok': ok})
    return {
        'prompt': row['prompt'],
        'initial': initial,
        'tools': spec.tools,
        'turns': spec.turns,
        'steps': steps,
        'done': done,
        'passed': passed,
    }


def prepare(root, name, seed, count, validation):
    if name not in SCENARIOS:
        raise ValueError('Unknown scenario')
    spec = SCENARIOS[name]
    base = Path(root) / 'datasets' / 'online'
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=name + '-', dir=base))
    for split, start, size in [('train', seed, count), ('validation', seed + count, validation)]:
        with (directory / f'{split}.jsonl').open('x', encoding='utf-8') as out:
            for index in range(start, start + size):
                row = spec.task(index)
                row['policy_turn_limit'] = spec.turns
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {
        'train': str(directory / 'train.jsonl'),
        'validation': str(directory / 'validation.jsonl'),
        'turns': spec.turns,
        'preview': spec.task(seed)['prompt'],
    }


def prepare_mix(root, parts, seed, *, varied=False):
    """Fixed validation tasks across training ratios. Keep the two seed ranges disjoint."""
    names = [part['scenario'] for part in parts]
    if len(set(names)) != len(names) or not set(names) <= SCENARIOS.keys():
        raise ValueError('Select each known scenario at most once')
    sizes = {split: sum(p[split] for p in parts) for split in ('count', 'validation')}
    if sizes['count'] > 10000 or sizes['validation'] > 512:
        raise ValueError('Combined limit is 10000 training and 512 validation examples')
    base = Path(root) / 'datasets' / 'online'
    base.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix='mixed-', dir=base))
    ordered = sorted(parts, key=lambda p: p['scenario'])
    validation_counts = {p['scenario']: p['validation'] for p in ordered}
    for split, key, start in [('train', 'count', seed), ('validation', 'validation', seed + 10000)]:
        rows = [(p['scenario'], start + i) for p in ordered for i in range(p[key])]
        random.Random(f'{seed}:{split}').shuffle(rows)
        with (directory / f'{split}.jsonl').open('x', encoding='utf-8') as out:
            for name, index in rows:
                spec = SCENARIOS[name]
                variant = index % 3 if varied and split == 'train' else 0
                row = spec.task(index, variant=variant)
                if split == 'train':
                    if varied:
                        row['practice_seed'] = index
                        row['practice_variant'] = variant
                    row['online_split'] = {'seed': seed, 'validation': validation_counts[name]}
                row['policy_turn_limit'] = spec.turns
                out.write(json.dumps(row, ensure_ascii=False) + '\n')
    return {
        'train': str(directory / 'train.jsonl'),
        'validation': str(directory / 'validation.jsonl'),
        'turns': max(SCENARIOS[name].turns for name in names),
        'preview': ' · '.join(SCENARIOS[name].name for name in names),
        'mix': ordered,
        'sizes': sizes,
    }


def needs_interaction(metadata):
    return bool(
        metadata.get('required_tools')
        or metadata.get('required_calls')
        or 'ACT' in (metadata.get('policy_tools') or [])
    )


class Episode:
    """One independent state per sampled continuation, shared by training and greedy evaluation."""

    def __init__(self, example, turns):
        from backend.services.trainers.interaction import lookup_table

        self.table = lookup_table(example, turns)
        metadata = example['metadata']
        self.tools = metadata.get('policy_tools', ['LOOKUP'])
        self.graph = metadata.get('environment') if 'ACT' in self.tools else None
        self.reset()

    def reset(self):
        self.state = self.graph['start'] if self.graph else None
        return self.graph['states'][self.state]['observation'] if self.graph else ''

    def step(self, tool, key):
        from backend.services.trainers.interaction import observe, step_environment

        if tool not in self.tools:
            raise ValueError('Tool unavailable for this episode')
        if tool == 'ACT':
            self.state, value, call = step_environment(self.graph, self.state, key)
            return value, call
        return observe(tool, key, self.table)

    @staticmethod
    def eligible(metadata, calls, text):
        if not text.strip():
            return False
        if 'ACT' in metadata.get('policy_tools', []) and not any(c.get('goal') for c in calls):
            return False
        valid = iter(c for c in calls if c.get('found'))
        for tool, key in metadata.get('required_calls', []):
            if not any(
                c.get('tool', 'LOOKUP') == tool
                and c.get('key', '').replace(' ', '') == key.replace(' ', '')
                for c in valid
            ):
                return False
        done = {c.get('tool', 'LOOKUP') for c in calls if c.get('found')}
        return set(metadata.get('required_tools', [])) <= done
