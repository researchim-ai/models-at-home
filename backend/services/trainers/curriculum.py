"""Deterministic task sampling. Only training groups update the scheduler."""

from collections import defaultdict


class Curriculum:
    """Cycle examples within tasks and favour tasks close to the learning frontier."""

    def __init__(self, dataset, order, stats):
        self.buckets = defaultdict(list)
        self.names = {}
        self.boost = {}
        self.practice = stats.get('practice')
        for index in order:
            name = dataset[index]['metadata'].get('task_name')
            if not isinstance(name, str) or not name.strip() or len(name) > 80:
                raise ValueError(
                    'Adaptive sampling needs task_name (1–80 characters) on every training row'
                )
            self.buckets[name].append(index)
            self.names[index] = name
        if not 2 <= len(self.buckets) <= 64:
            raise ValueError('Adaptive sampling requires 2–64 different training tasks')
        self.labels = sorted(self.buckets)
        self.state = stats.setdefault('curriculum', {})
        for name in self.labels:
            self.state.setdefault(
                name,
                {
                    'draws': 0,
                    'groups': 0,
                    'mixed': 0,
                    'responses': 0,
                    'passed': 0,
                    'ema': 0.5,
                },
            )

            # Preserve the generator settings, never read outcomes from the holdout.
            split = dataset[self.buckets[name][0]]['metadata'].get('online_split')
            if (
                isinstance(split, dict)
                and type(split.get('seed')) is int
                and 0 <= split['seed'] < 2**31
                and type(split.get('validation')) is int
                and 1 <= split['validation'] <= 512
            ):
                self.state[name]['split'] = {'seed': split['seed'], 'validation': split['validation']}

    def next(self, cursor):
        size = len(self.labels)
        # One initial sweep, then reserve one in four draws for coverage.
        if self.practice and self.practice['upcoming'] and cursor >= self.practice['next_retry']:
            index = self.practice['upcoming'].pop(0)
            self.practice['next_retry'] = cursor + 4
            self.state[self.names[index]]['draws'] += 1
            self.practice['draws'] += 1
            return index
        # Retries are additional draws. Do not spend a reserved coverage slot on them.
        if self.practice:
            cursor -= self.practice['draws']
        if cursor < size:
            name = self.labels[cursor]
        elif (cursor - size) % 4 == 3:
            name = self.labels[((cursor - size) // 4) % size]
        else:

            def priority(label):
                row = self.state[label]
                p = row['ema']
                score = 4 * p * (1 - p) + 1 / (1 + row['draws'])
                return score + self.boost.get(label, 0), -row['draws']

            name = max(self.labels, key=priority)
        bucket, state = self.buckets[name], self.state[name]
        index = bucket[state['draws'] % len(bucket)]
        state['draws'] += 1
        return index

    def observe(self, index, scores, threshold):
        row = self.state[self.names[index]]
        passed = sum(s >= threshold for s in scores)
        if self.practice:
            # One entry per training index. Success on every sample retires a previous miss.
            errors = self.practice['errors']
            if passed == len(scores):
                errors.pop(str(index), None)
            else:
                errors[str(index)] = 1 - passed / len(scores)
        row['groups'] += 1
        row['mixed'] += int(max(scores) != min(scores))
        row['responses'] += len(scores)
        row['passed'] += passed
        row['ema'] = 0.75 * row['ema'] + 0.25 * passed / len(scores)
