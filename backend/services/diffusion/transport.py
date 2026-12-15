"""Small unconditional image objectives. Catalog imports stay independent of Torch."""
import math
from backend.services.lesson import Guide


METHODS = {
    'native_flow': ('Flow Matching', '2210.02747', 'velocity_mse', Guide(
        formula='x(t) = cos(πt/2) ε + sin(πt/2) x,  L = E ‖vθ − dx/dt‖²',
        use=('Learn velocity on a curved, variance-preserving path from noise to images.',
             'Сеть предсказывает скорость вдоль дуги от шума к изображению. Сумма квадратов коэффициентов равна единице.'),
        experiment=('Compare 8 and 32 Euler steps on the same initial noise.',
                    'Сравните 8 и 32 шага Эйлера на одном начальном шуме.'),
        diagnostic=('Inspect fixed-seed samples alongside validation velocity MSE.',
                    'Сопоставьте ошибку скорости на проверке с изображениями при фиксированном seed.'),
    )),
    'native_rectified': ('Rectified Flow', '2209.03003', 'velocity_mse', Guide(
        formula='x(t) = (1−t) ε + t x,  L = E ‖vθ − (x−ε)‖²',
        use=('Learn the velocity of straight noise–image pairs. First training pass, without reflow.',
             'Сеть учится по прямым между случайными парами шума и изображений. Это первый этап без повторного reflow.'),
        experiment=('Match the data, model size and seed to a curved flow run.',
                    'Сравните с Flow Matching на тех же данных, размере сети и seed.'),
        diagnostic=('Straight training pairs do not guarantee accurate one-step samples.',
                    'Прямые обучающие траектории не гарантируют качественного результата за один шаг.'),
    )),
    'native_consistency': ('Consistency Training', '2310.14189', 'consistency_pseudo_huber', Guide(
        formula='L = E d(fθ(x + σ₂ ε, σ₂), stopgrad fθ(x + σ₁ ε, σ₁)) / (σ₂ − σ₁)',
        use=('Learn from adjacent noise levels with shared noise and a detached target. Fixed 64-level grid, no teacher.',
             'Два соседних уровня используют один шум. Градиент проходит только через более шумный вход. Сетка фиксирована, 64 уровня, без модели-учителя.'),
        experiment=('Compare one-step generation with two and four denoising passes.',
                    'Сравните генерацию за один проход с двумя и четырьмя проходами.'),
        diagnostic=('A small consistency gap alone does not establish sample quality. Check diversity across seeds.',
                    'Малая ошибка согласованности сама по себе не означает хорошей генерации. Проверьте разнообразие на разных seed.'),
    )),
}


def catalog():
    return [dict(id=key, name=name+' · U-Net', family=key, kind='image', repo_id='', revision='',
                 methods=['full'], parameters=0, description=guide.use[0], description_ru=guide.use[1],
                 source='https://arxiv.org/abs/'+paper, license='Project license')
            for key, (name,paper,_,guide) in METHODS.items()]


def path_and_velocity(method, clean, noise, t):
    t = t[:, None, None, None]
    if method == 'native_rectified':
        return noise.lerp(clean, t), clean - noise
    if method != 'native_flow':
        raise ValueError('Expected a flow objective')
    angle = t * (math.pi / 2)
    a, b = angle.cos(), angle.sin()
    return a * noise + b * clean, (math.pi / 2) * (a * clean - b * noise)


SIGMA_MIN, SIGMA_MAX, DATA_STD = .002, 80., .5


def sigma_grid(t):
    return (SIGMA_MIN**(1/7) + t * (SIGMA_MAX**(1/7) - SIGMA_MIN**(1/7))) ** 7


def denoise(model, noisy, sigma):
    # The skip connection enforces f(x, σ_min) = x independently of the weights.
    s = sigma[:, None, None, None]
    delta = s - SIGMA_MIN
    scale = (s.square() + DATA_STD**2).sqrt()
    skip = DATA_STD**2 / (delta.square() + DATA_STD**2)
    out = DATA_STD * delta / scale
    return skip * noisy + out * model(noisy / scale, sigma.log() * .25)


def consistency_loss(model, clean, noise, generator):
    import torch

    grid = sigma_grid(torch.linspace(0, 1, 64, device=clean.device))
    grid[0], grid[-1] = SIGMA_MIN, SIGMA_MAX
    # Interval probabilities from a truncated log-normal CDF (μ=-1.1, σ=2).
    cdf = ((grid.log() + 1.1) / (2 * math.sqrt(2))).erf()
    i = torch.multinomial(cdf.diff(), len(clean), replacement=True, generator=generator)
    low, high = grid[i], grid[i+1]
    with torch.no_grad():
        target = denoise(model, clean + low[:, None, None, None] * noise, low)
    pred = denoise(model, clean + high[:, None, None, None] * noise, high)
    c = .00054 * math.sqrt(clean[0].numel())
    squared = (pred - target).flatten(1).square().sum(1)
    distance = squared / ((squared + c*c).sqrt() + c)
    return (distance / (high - low)).mean()


def loss(method, model, clean, generator=None):
    import torch

    noise = torch.randn(clean.shape, device=clean.device, generator=generator)
    if method == 'native_consistency':
        return consistency_loss(model, clean, noise, generator)
    t = torch.rand(len(clean), device=clean.device, generator=generator)
    inputs, velocity = path_and_velocity(method, clean, noise, t)
    return torch.nn.functional.mse_loss(model(inputs, t * 999).float(), velocity)


def sample(method, model, size, steps, device, generator):
    import torch

    with torch.inference_mode():
        x = torch.randn((1, 3, size, size), device=device, generator=generator)
        if method == 'native_consistency':
            x = x * SIGMA_MAX
            levels = sigma_grid(torch.linspace(1, 0, steps+1, device=device))
            for i in range(steps):
                if i:
                    noise = torch.randn(x.shape, device=device, generator=generator)
                    x = x + noise * (levels[i].square() - SIGMA_MIN**2).clamp_min(0).sqrt()
                x = denoise(model, x, levels[i:i+1])
        elif method in ('native_flow', 'native_rectified'):
            for i in range(steps):
                t = x.new_full((1,), 999 * i / steps)
                x = x + model(x, t) / steps
        else:
            raise ValueError('Unknown transport model')
        if not torch.isfinite(x).all():
            raise ValueError('Non-finite samples. Check training stability.')
        return x.clamp(-1, 1)
