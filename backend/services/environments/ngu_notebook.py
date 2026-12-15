"""Portable NGU lesson built from the same implementation as the worker."""
from pathlib import Path

ROOT = Path(__file__).parent

LOOP = """torch.set_num_threads(1)
train_count = episodes - math.ceil(episodes * validation_fraction)
selection = GridSelection() if adapter == 'grid' else None
returns = []
try:
    for ep in range(episodes):
        state = env.reset((seed + ep) % 2**32)['state']
        check_space(env.action_space, len(state))
        if ep == 0:
            agent = Agent(len(state), env.action_space['n'], seed, ngu_beta)
        agent.reset(state, max_steps, ep, training=ep < train_count)
        total = 0.
        for _ in range(max_steps):
            action = agent.act()
            obs, reward, terminated, truncated = env.step(action)
            if not math.isfinite(reward) or abs(reward) > 1e30:
                raise ValueError('Invalid reward')
            agent.observe(action, obs['state'], reward, terminated)
            total += reward
            if terminated or truncated:
                break
        returns.append(total)
        if ep < train_count:
            agent.learn()
            if selection:
                selection.consider(agent, Grid(), seed, max_steps, ep + 1, ep + 1 == train_count)
        if (ep + 1) % 10 == 0 or ep + 1 in (train_count, episodes):
            print(ep + 1, 'train' if ep < train_count else 'validation', 'return', round(total, 3), 'updates', agent.updates)
finally:
    env.close()
if selection:
    print('Selected episode', selection.episode)
if episodes > train_count:
    print('Validation return', np.mean(returns[train_count:]))
"""

GYM = """import gymnasium as gym

class VectorGym:
    def __init__(self, name):
        self.env = gym.make(name)
        s = self.env.action_space
        if not isinstance(s, gym.spaces.Discrete) or s.start != 0:
            self.env.close()
            raise ValueError('Expected Discrete(start=0)')
        self.action_space = dict(type='discrete', n=int(s.n))

    def reset(self, seed):
        x, _ = self.env.reset(seed=seed)
        return dict(state=np.asarray(x, dtype=float).reshape(-1).tolist())

    def step(self, action):
        x, reward, done, truncated, _ = self.env.step(action)
        return dict(state=np.asarray(x, dtype=float).reshape(-1).tolist()), float(reward), bool(done), bool(truncated)

    def close(self):
        self.env.close()

env = VectorGym(env_id)
"""


def build(config, ru):
    cells = []

    def add(source, kind='code'):
        cell = dict(id=f'ngu-{len(cells)}', cell_type=kind, source=source.splitlines(True), metadata={})
        if kind == 'code':
            cell.update(outputs=[], execution_count=None)
        cells.append(cell)

    def note(russian, english):
        add(russian if ru else english, 'markdown')

    title = '# [Never Give Up](https://arxiv.org/abs/2002.06038) · Models at Home\n\n'
    note(title + 'Один агент на CPU. Понадобятся PyTorch, NumPy, Pillow и для Gymnasium соответствующая среда. Этот ноутбук обучает политику по вектору состояния без записи кадров на диск.',
         title + 'Single CPU actor. Install PyTorch, NumPy, Pillow and the selected Gymnasium environment if applicable. This notebook trains from state vectors without writing frames to disk.')
    keys = ['adapter', 'episodes', 'max_steps', 'seed', 'validation_fraction', 'ngu_beta']
    if config.adapter == 'gymnasium':
        keys.append('env_id')
    add('\n'.join(f'{key} = {getattr(config, key)!r}' for key in keys))
    note('## Откуда берётся бонус\n\nКлассификатор угадывает действие по двум состояниям. В полученном пространстве ищем до десяти ближайших соседей текущего эпизода. Чем ближе соседи, тем меньше бонус. Ошибка предсказания фиксированной случайной сети (RND) усиливает бонус в 1–5 раз. Память соседей очищается при reset, статистика RND сохраняется.',
         '## Curiosity\n\nAn inverse model predicts the action between two states. Close neighbours among up to ten nearest embeddings reduce novelty. Random network distillation (RND) scales novelty by 1–5 using prediction error. Reset clears neighbours but retains lifetime statistics.')
    source = (ROOT / 'ngu.py').read_text(encoding='utf-8')
    curiosity, policy = source.split('class RecurrentQ', 1)
    add(curiosity)
    add('memory = EpisodicMemory(torch.zeros(2), 2, Moments())\nfor _ in range(2):\n    print(memory.visit(torch.ones(2), True))')
    note('## Обучение\n\n$r = r_{env} + β r_{int}$. Четыре выхода GRU оценивают действия при разных β. Retrace обрывает поправку при несовпадении с жадным действием. В конце по лимиту шагов учитываем ценность последнего состояния, при достижении цели продолжения нет.',
         '## Learning\n\n$r = r_{env} + β r_{int}$. Four GRU heads estimate values at different β. Retrace cuts corrections at non-greedy actions. Time limits bootstrap the last state. True terminals do not.')
    add('class RecurrentQ' + policy)
    if config.adapter == 'gymnasium':
        add(GYM)
    else:
        add((ROOT / 'simulation/contract.py').read_text(encoding='utf-8'))
        if config.adapter == 'grid':
            add((ROOT / 'simulation/grid.py').read_text(encoding='utf-8').replace('from .contract import observation', '') + '\nenv = Grid()')
        else:
            note('Введите адрес доверенной среды. Он исключён из экспорта.', 'Enter a trusted environment URL. It was omitted from export.')
            add((ROOT / 'transport.py').read_text(encoding='utf-8'))
            add('\n'.join(line for line in (ROOT / 'simulation/http.py').read_text(encoding='utf-8').splitlines()
                          if not line.startswith('from .')) + "\nenv = Remote({'base_url': input('Environment URL ')})")
    note('## Проверка\n\nНа Grid выбираем снимок по первым восьми тренировочным стартам. Последние эпизоды при ненулевой доле проверки проходят без обучения, случайных действий и бонуса в награде. Сравните с запуском при ngu_beta = 0 на тех же seed.',
         '## Evaluation\n\nGrid selects on up to eight training starts. Held-out episodes freeze learning and use greedy actions with β = 0. Compare with ngu_beta = 0 using the same seeds.')
    add(LOOP)
    note('## Сохранение для инференса\n\nУкажите свободное имя файла. Веса и статистика позволяют повторить жадную политику.', '## Inference checkpoint\n\nChoose an unused path to save weights and statistics for greedy evaluation.')
    add("with open('ngu_policy.pt', 'xb') as file:\n    agent.save(file)\npolicy = Agent.load_policy('ngu_policy.pt')")
    return dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata=dict(kernelspec=dict(name='python3', language='python', display_name='Python 3')))
