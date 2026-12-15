from backend.services.lesson import Guide


GUIDES = {
    'latent_gru': ('Latent GRU', Guide(
        formula='hₜ₊₁ = GRU([zₜ, aₜ], hₜ)',
        use=('Start with deterministic prediction from an initial frame and actions.',
             'Начните с детерминированного прогноза по первому кадру и действиям.'),
        experiment=('Roll out two action sequences from the same frame and compare predictions.',
                    'С одного кадра проиграйте два разных ряда действий и сравните прогнозы.'),
        diagnostic=('If predictions match, check frame alignment. N actions require N + 1 frames.',
                    'Если результат один и тот же, проверьте синхронизацию действий и кадров. На N действий нужно N + 1 кадров.'),
    )),
    'rssm': ('Gaussian RSSM', Guide(
        formula='L = L_prediction + L_reconstruction + λ max(KL, free_nats)',
        use=('Alongside prediction the model reconstructs a frame using the observation and aligns latent distributions.',
             'Кроме прогноза динамики модель восстанавливает кадр с учётом наблюдения и согласует два распределения скрытого состояния.'),
        experiment=('Compare forecast and reconstruction errors at equal episode length.',
                    'Сравните ошибку прогноза с ошибкой реконструкции при одинаковой длине эпизода.'),
        diagnostic=('Good reconstruction can coexist with poor forecasts. Inspect open-loop rollout and KL separately.',
                    'Хорошая реконструкция может сочетаться с плохим прогнозом. Смотрите rollout без будущих кадров и KL отдельно.'),
    )),
}
