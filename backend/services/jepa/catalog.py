"""Small-scale recipes. This registry also supplies the UI and notebook text."""


def method(name, paper, family, frames, formula, ru, en):
    return dict(name=name, paper='https://arxiv.org/abs/' + paper, family=family,
                frames=frames, formula=formula, ru=ru, en=en)


METHODS = {
    'ijepa': method('I-JEPA', '2301.08243', 'masked', 1, 'L = MAE(p(context, positions), teacher(targets))',
        'Скрываем несколько блоков. Ученик получает только видимые патчи и предсказывает признаки скрытых. Учитель видит всё изображение и обновляется скользящим средним весов ученика.',
        'Hide several blocks. The student sees only visible patches and predicts hidden features. The teacher sees the full image and tracks a moving average of student weights.'),
    'lejepa': method('LeJEPA', '2511.08544', 'sigreg', 1, 'L = (1 − λ) MSE(z, mean(z)) + λ SIGReg(z)',
        'Общий энкодер сближает представления трёх видов изображения. SIGReg сравнивает случайные проекции признаков с нормальным распределением. Увеличьте батч, если оценка сильно шумит.',
        'One encoder aligns three views of an image. SIGReg compares random feature projections with a Gaussian. Try larger batches for a less noisy estimate.'),
    'polar': method('LeJEPA · PolarReg-naive', '2611.31216', 'polar', 1, 'L = alignment + λ (W²(radius, χ) + W²(cosine, sphere))',
        'Вариант из уравнений 2–5. Сравниваем длины векторов и углы между средними признаками разных изображений с целевыми квантилями. Используем равные веса двух штрафов. Ускоренная версия из уравнения 10 здесь не применяется.',
        'Equations 2–5 with equal penalty weights. Match feature norms and pairwise cosines of view means to target quantiles. The accelerated variant in equation 10 is omitted.'),
    'vjepa': method('V-JEPA', '2404.08471', 'masked', 4, 'L = MAE(predicted tubes, teacher tubes)',
        'Скрываем одни и те же области на четырёх кадрах. Предиктор восстанавливает признаки по видимому пространственно-временному контексту. Для проверки используйте клипы с движением.',
        'Hide the same regions across four frames and predict their features from visible space-time context. Try clips with motion.'),
    'dense': method('V-JEPA 2.1 · Dense', '2603.14482', 'dense', 4, 'L = mean_layers(MAE(hidden) + α MAE(visible))',
        'Адаптация двух идей статьи. Ошибка считается на скрытых и видимых токенах на двух глубинах трансформера. Сравните с V-JEPA на тех же клипах. Здесь нет масштабного совместного обучения на изображениях и видео.',
        'Two ideas from the paper. Supervise hidden and visible tokens at two transformer depths. Compare with V-JEPA on the same clips. Large-scale mixed image/video training is omitted.'),
    'levjepa': method('LeVJEPA', '2608.27395', 'causal', 4, 'L = MSE(z, z_global) + λ SIGReg(z)',
        'Общий энкодер получает полный клип и два фрагмента того же интервала. Патчи видят текущий и прошлые кадры, CLS собирает весь клип. Прореживаем токены и применяем SIGReg отдельно к каждому виду.',
        'One encoder processes a global clip and two crops of the same interval. Patches see current and earlier frames, CLS reads the clip. Tokens are dropped and each view receives SIGReg.'),
}


# Pin processor and weights together. Never download the duplicate original/model.pth.
PRETRAINED = {
    'meta-image': dict(name='I-JEPA · ViT-H/14', repo='facebook/ijepa_vith14_1k',
                       revision='f157467ea509bc356ff9f61fd3c0d840eec5e04e', frames=1,
                       license='CC BY-NC 4.0', gb=2.52),
    'meta-video': dict(name='V-JEPA 2 · ViT-L/16', repo='facebook/vjepa2-vitl-fpc64-256',
                       revision='b3c1679b7c34d3255ef3547f27c7b226aefab26f', frames=8,
                       license='MIT', gb=1.30),
}
