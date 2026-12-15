from backend.services.lesson import Guide


GUIDES = {
    'pretrain': ('Pretrain', Guide(
        formula='L = −mean log p(xₜ ∣ x₍<ₜ₎)',
        use=('Learn next-token prediction from raw text with newly initialized weights.',
             'Обучение с нуля на тексте. Каждый предыдущий токен помогает предсказать следующий.'),
        experiment=('Overfit a tiny model to one passage and complete a familiar line.',
                    'Обучите маленькую модель на одном фрагменте и проверьте продолжение знакомой строки.'),
        diagnostic=('Check loss on other documents. Repeating the passage may indicate memorization.',
                    'Сравните loss на других документах. Повторение фрагмента может означать запоминание.'),
    )),
    'continual_pretrain': ('Continual pretraining', Guide(
        formula='L = −mean log p(xₜ ∣ x₍<ₜ₎)',
        use=('Continue a checkpoint on domain text using its own tokenizer.',
             'Продолжайте обучение готовой модели на корпусе своей области с её токенизатором.'),
        experiment=('Evaluate the same domain passage and general prose before and after training.',
                    'До и после обучения дайте модели одинаковый профильный текст и обычную прозу.'),
        diagnostic=('If general skills decline, reduce the learning rate and mix in general text.',
                    'Если общие навыки ухудшаются, уменьшите шаг и добавьте общие тексты.'),
    )),
    'sft': ('SFT', Guide(
        formula='L = −mean log p(target token ∣ context)',
        use=('Teach instruction following with conversations containing target replies.',
             'Покажите модели, как отвечать на инструкции. Подготовьте диалоги с эталонными ответами.'),
        experiment=('Inspect a formatted conversation and locate the first assistant token.',
                    'Просмотрите диалог после применения шаблона и проверьте, где начинается ответ ассистента.'),
        diagnostic=('If the model echoes the prompt, inspect the template and prompt masking.',
                    'Если модель повторяет запрос, проверьте шаблон и маскирование входных токенов.'),
    )),
    'vlm_sft': ('VLM · SFT', Guide(
        formula='image + instruction → answer',
        use=('Train answers grounded in images. Each record must point to a readable image.',
             'Учите модель отвечать на вопросы по изображению. Каждая запись должна указывать на доступный файл.'),
        experiment=('Ask the same question about two images with different correct answers.',
                    'Задайте один вопрос к двум изображениям с разными правильными ответами.'),
        diagnostic=('If answers stay identical, inspect image order and text shortcuts.',
                    'Если ответ не меняется, проверьте порядок изображений и подсказки в тексте.'),
    )),
    'vlm_pretrain': ('VLM · Pretrain', Guide(
        formula='image → visual features → text',
        use=('Align visual features with text using captioned images.',
             'Свяжите визуальные признаки с текстом на парах изображений и подписей.'),
        experiment=('Compare captions on held-out frames before and after shuffling images.',
                    'Сравните подписи на новых кадрах с подписями после перестановки изображений.'),
        diagnostic=('Inspect resolution and truncation. Repeated captions can let the model ignore the image.',
                    'Проверьте разрешение и обрезку текста. Повторяющиеся подписи позволяют игнорировать изображение.'),
    )),
}
