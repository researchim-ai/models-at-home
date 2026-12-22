export const posts = [
  {
    slug:'grpo-vision', image:'vlm-studio', tag:'GRPO / VLM',
    en:['How we tested GRPO on Qwen3-VL 8B',
      'A small model passed our tests. A pretrained checkpoint failed on its first image. Here’s what the larger run caught.',
      ['The first forward pass','The 4-bit checkpoint stores parts of its vision encoder in floating point. Its configuration calls that encoder visual. The loader saw model.visual, missed the exclusion and tried to run a 4-bit layer without its quantization state. The fix preserves the checkpoint’s exclusions and adds the full path for this architecture.'],
      ['What we measured','We ran our GRPO implementation with QLoRA on an RTX 3090, first with Transformers, then with Unsloth. The reward combined a substring check, a length constraint and a repetition penalty. After two updates the gradient norms were 0.55 and 0.47 with Transformers, and 0.58 and 0.54 with Unsloth. Both runs changed the adapter weights and kept the frozen layers intact.'],
      ['The test after training','We resumed both runs at step two, stopped at step four and loaded each exported adapter for an image question. This catches broken checkpoint and processor paths. Four updates on synthetic examples tell us little about visual reasoning accuracy. To measure that, keep a separate set of images and score the same questions before and after tuning.']],
    ru:['Как мы проверяли GRPO на Qwen3-VL 8B',
      'Маленькая модель прошла тесты, а готовая упала на первом изображении. Разбираем причину и результаты повторного запуска.',
      ['Первый проход','В 4-битном чекпоинте часть зрительного энкодера хранится с плавающей точкой. В конфигурации этот блок назван visual, а загрузчик видел model.visual. Из-за несовпадения он пытался запустить 4-битный слой без параметров квантования. Для этой архитектуры мы добавили полный путь к блоку, сохранив исходные исключения.'],
      ['Что измеряли','Мы запустили наш GRPO с QLoRA на RTX 3090 через Transformers, затем через Unsloth. Награда учитывала наличие подстроки, длину и повторы. Нормы градиента на двух шагах составили 0,55 и 0,47 для Transformers, 0,58 и 0,54 для Unsloth. В обоих случаях веса адаптера изменились, а замороженные слои сохранили свои значения.'],
      ['Проверка после обучения','Мы продолжили оба запуска со второго шага до четвёртого и загрузили каждый адаптер для ответа по картинке. Так можно поймать ошибки сохранения и обработки изображений. Чтобы понять, улучшились ли ответы, отложите отдельный набор картинок и задайте одинаковые вопросы до и после обучения.']],
    ref:'scripts/smoke-vlm.py'
  },
  {
    slug:'resume-training', image:'training-studio-light', tag:'LLM / SFT',
    en:['What survives a training restart?',
      'We split a 1,000-step training run in two and tested the adapter on a question the model never saw during the run.',
      ['Set aside a question','We took 1,001 examples from the GSM8K training split. We reserved one question and converted the other examples into user and assistant messages. The base checkpoint was Llama 3.2 1B Instruct. LoRA trained small updates to the query and value projections.'],
      ['Stop at step 500','On an RTX 3090 Ti we trained with batch size one, saving a checkpoint at step 500. We used Continue in the training API with a target of 1,000. That target includes the first 500 steps. The loss on the two boundary batches was 1.05 and 1.09. Different batches make those numbers unsuitable for a quality comparison.'],
      ['Load the export','We checked that the adapter weights were finite, attached the export to a fresh copy of the base model and generated a nonempty answer to the reserved question. For your own run, also score answers on a larger validation split and compare them with the base checkpoint.']],
    ru:['Что сохраняется при перезапуске обучения',
      'Мы разделили обучение на тысячу шагов на две части и проверили адаптер на задаче, которую не показывали модели во время запуска.',
      ['Отложите задачу','Мы взяли 1 001 пример из обучающей части GSM8K. Один вопрос отложили, остальные преобразовали в пары сообщений пользователя и ассистента. Для Llama 3.2 1B Instruct выбрали LoRA и обучали небольшие добавки к матрицам запросов и значений.'],
      ['Остановитесь на шаге 500','На RTX 3090 Ti мы обучали модель по одному примеру и сохранили чекпоинт на шаге 500. При продолжении через API указали цель в 1 000 шагов. Первые 500 уже входят в это число. На контрольных шагах loss составил 1,05 и 1,09. Примеры разные, поэтому судить по этим двум цифрам о качестве модели нельзя.'],
      ['Загрузите результат','Мы проверили, что в весах адаптера нет бесконечностей и NaN, подключили его к заново загруженной базовой модели и получили непустой ответ на отложенный вопрос. Для оценки качества стоит проверить целую выборку и сравнить ответы с исходной моделью.']],
    ref:'scripts/smoke-pretrained-sft.py'
  },
  {
    slug:'shared-blocks', image:'model-builder-looped', tag:'MODEL BUILDER',
    en:['One transformer block, four passes',
      'A hands-on experiment with shared weights, parameter counts and the cost of a forward pass.',
      ['Build a baseline','Start in Model Builder with a small text model. Keep the vocabulary, hidden width, context and attention settings fixed. Record the parameter count and run the same short input through the model several times to warm up the device.'],
      ['Share the weights','Put a transformer block inside a loop and set the pass count to four. Each pass feeds its output into the next. With shared weights the same matrices are reused. With independent copies each pass has its own matrices. The embedding and output layers stay outside the loop.'],
      ['Compare the two versions','If the block has P parameters and the rest of the model has R, the two totals are R + P and R + 4P. Both versions still execute the block four times. Compare latency and peak memory in the lab, then train with the same token budget and compare validation loss.']],
    ru:['Один блок трансформера, четыре прохода',
      'Эксперимент в Model Builder. Сравним число параметров и время вычислений с общими весами и без них.',
      ['Соберите базовую модель','В Model Builder выберите маленькую языковую модель. Зафиксируйте словарь, ширину скрытого слоя, длину контекста и настройки внимания. Запишите число параметров и несколько раз пропустите один короткий пример через модель для прогрева устройства.'],
      ['Включите общие веса','Поместите блок трансформера в цикл и задайте четыре прохода. Результат каждого прохода поступает на вход следующего. При общих весах применяются одни и те же матрицы. В режиме независимых копий у каждого прохода свои матрицы. Эмбеддинги и выходной слой оставьте за пределами цикла.'],
      ['Сравните версии','Пусть в блоке P параметров, а в остальных слоях R. Тогда в первой версии будет R + P параметров, во второй R + 4P. Обе выполняют блок четыре раза. Сравните задержку и пиковое потребление памяти, затем обучите обе модели на одинаковом числе токенов и сравните loss на валидации.']],
    ref:'docs/RESEARCH_LAB.md'
  }
]
