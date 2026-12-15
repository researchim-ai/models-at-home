from backend.services.lesson import Guide


from .transport import METHODS

GUIDES = {
    **{key: (name, guide) for key,(name,_,_,guide) in METHODS.items()},
    'native_ddpm': ('DDPM', Guide(
        formula='L = mean (ε − ε̂)²',
        use=('Train an unconditional image generator to predict injected noise.',
             'Обучите генератор изображений без текстового условия предсказывать добавленный шум.'),
        experiment=('Compare two noise schedules with the same seed and step count.',
                    'Сравните две схемы шума при одинаковом seed и числе шагов.'),
        diagnostic=('Match the training schedule and image size during generation.',
                    'При генерации используйте параметры и размер изображения из обучения.'),
    )),
    'native_mdlm': ('Masked diffusion', Guide(
        formula='masked bytes → original bytes',
        use=('A bidirectional Transformer reconstructs masked text bytes.',
             'Двунаправленный трансформер восстанавливает скрытые байты текста.'),
        experiment=('Compare full-text training with response-only reconstruction.',
                    'Сравните обучение на полном тексте с восстановлением только ответа.'),
        diagnostic=('Characters may span multiple bytes. Inspect truncation and target positions.',
                    'Символ может занимать несколько байтов. Проверьте обрезку и наличие целевых позиций.'),
    )),
    'llada': ('LLaDA · Masked diffusion', Guide(
        formula='masked tokens → response',
        use=('Fill the answer over several passes by predicting hidden tokens at their own positions.',
             'Ответ заполняется за несколько проходов. Модель предсказывает скрытые токены на тех же позициях.'),
        experiment=('Hold prompt and length fixed and vary the pass count.',
                    'Зафиксируйте запрос и длину, меняйте только число проходов.'),
        diagnostic=('Check remaining masks and latency. Review model code before allowing execution.',
                    'Проверьте незаполненные позиции и время генерации. Изучите код модели до разрешения его запуска.'),
    )),
    'sd15': ('Stable Diffusion 1.5', Guide(
        formula='caption + noisy latent → denoising target',
        use=('Train a U-Net or LoRA on captioned images. The text encoder and VAE stay frozen.',
             'Обучайте U-Net или LoRA по парам изображений и подписей. Текстовый энкодер и VAE заморожены.'),
        experiment=('Compare generations before and after training with the same seed.',
                    'Сравните генерации до и после обучения с одинаковым seed.'),
        diagnostic=('Try unseen captions and check for copies of training images.',
                    'Проверьте несколько новых подписей на копирование обучающих изображений.'),
    )),
    'sdxl': ('SDXL', Guide(
        formula='prompt + seed → image',
        use=('Studio supports generation with the pretrained SDXL model.',
             'В студии доступна генерация готовой моделью SDXL.'),
        experiment=('Change one prompt detail while keeping the seed fixed.',
                    'Меняйте одну часть описания при фиксированном seed.'),
        diagnostic=('Check memory as resolution increases. This mode does not support training.',
                    'Проверьте расход памяти при увеличении разрешения. Дообучение в этом режиме недоступно.'),
    )),
    'flux': ('FLUX.1 schnell', Guide(
        formula='prompt + seed → image',
        use=('Generate images in a few steps with a pretrained model.',
             'Генерация изображений за небольшое число шагов с готовой моделью.'),
        experiment=('Start at four steps and guidance 0. Compare with two steps.',
                    'Начните с четырёх шагов и guidance 0. Сравните с двумя шагами.'),
        diagnostic=('Check weight access and free host RAM when using CPU offload.',
                    'Проверьте доступ к весам и наличие свободной RAM при выгрузке на CPU.'),
    )),
}
