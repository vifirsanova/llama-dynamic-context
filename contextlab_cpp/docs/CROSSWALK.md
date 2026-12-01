# Что перенесено — и что нельзя называть тем же экспериментом

Презентация в `../slides/` зафиксирована и не изменяется этой поставкой. Таблица предназначена для **будущего** обновления после реальных запусков.

| Источник / постановка | Здесь | Статус соответствия |
|---|---|---|
| Слайды 9–10: random occupied-cell deletion 15%, compaction, позиции, suffix-only | `random_kv_015`; measured occupied cells, real rm, ID remap, RoPE update, state packing; suffix template IDs | Честная нативная адаптация механизма, не запуск старого авторского форка / Phi-3 |
| Cache 2048 / Phi-3 Q4 в сохранённом старом журнале | Default native context 768, модели 135M и 0.5B Q4 | Другие модели/лимиты. Старый лог не превращается в результат новой модели. `runtime.context` можно явно изменить до серии. |
| Слайд 11: reverse-attention-test, positive-only pre-softmax scores, threshold .05, missing .5, protect10%, min50 | `raw_attention_kv`, полный head/query/layer обход после compute, настоящие deletions, verified map | Исправленная адаптация критерия. Не утверждаем побитовое воспроизведение незавершённого demo и не повторяем его fake counters. |
| Слайд 12: LN Q,K,Q*K → 64 → 2, GQA, block16/every2, current-block protection, multiply scores | `GateNet`, causal-prefix Q, completed-block K, grouped heads, реальный pre-softmax custom-op | Формула и структура перенесены; источники Q/K теперь pinned llama.cpp, execution использует KV, не Transformers eager no-cache replay |
| Слайд 13: BT preference stage, затем frozen LLM/RM и train gate | Native frozen-feature linear BT head; freeze; Bernoulli likelihood-ratio train gate | Двухэтапная идея сохранена, **алгоритм не тот же** |
| Stage I LoRA отдельного Qwen reward backbone | Нет LoRA/backbone tuning; только линейная голова на настоящих frozen-LLM embeddings | **Не реализовано в GGUF recipe**, явно отражено в manifests/docs/UI |
| Stage II Gumbel/ST mask + replay + ST token embedding bridge | Hard Bernoulli decisions + score-function/LOO; нет backward через quantized LLM или reward backbone | **Другой честный градиентный estimator**, не ST, не GRPO/PPO |
| `−R_norm + λ|m−α|`, λ_KL=0 | Эквивалентный sampled-utility objective с clipped native reward proxy и score-function | Objective похож, estimator и proxy другие; не объединять curves |
| α=.1/.25/.5/.75/.9, B16,every2, MLP64 | Пять отдельных checkpoint × proposed/selfdistill | Все 10 сочетаний есть в smoke, quick, night |
| 4 rollout proposed / 1 reference selfdistill | night 4 rollout / 1 teacher-forced sample; smoke 2 / 1 | Night сохраняет численность; ни старый, ни новый рецепт не matched-compute |
| HH 5000/256/128 +1000 gate prompts, prompt256/ref512/gen64 | Night deliberately smaller; `reference-scale-native.json` содержит исходные **размеры** | Размеры перенесены отдельным профилем; оптимизатор всё равно другой, время не гарантировано |
| Learned optional pooler / KL | Только causal mean; lambda_KL=0 | Неподдерживаемые значения завершаются ошибкой, не заглушкой |
| Слайды 24–26: целые актуальные пользовательские факты, источник/последняя поправка, bounded assembled context, re-prefill | `semantic_anchors`, conservative extractor EN/RU + true vector reranking; versioned records, source spans, query-conditioned whole-source assembly | Реализованный исследовательский вариант. Закрытая грамматика, **не универсальное понимание фактов** |
| Recent-window equal budget, oracle/full diagnostic | Recent/anchors/oracle same cap; independent annotated oracle; full history with greater explicit cap | Equal cap контролируется вместе с template/system/query; full/KV сравнения отдельно |
| Нужный факт, ненужная персонализация, updates, counterfactuals, abstention | 16 annotated cases; extraction precision/recall отдельно; lexical response scoring и paired bootstrap | Реальные небольшие диагностические задачи, не human usefulness benchmark |
| Человеческие слепые сравнения | Blank A/B export + проверяемый importer | Инструменты реализованы; **оценок людей до их реального сбора нет** |
| SteeM / SeerAttention / H₂O / SnapKV / StreamingLLM | Библиографический контекст; свои эвристики имеют другие имена | **Внешние методы не воспроизведены** |

## CUDA-ветка v0.2

Strict CUDA — отдельная новая execution policy, не прежний optional hybrid. Tensor math LLM/attention/gate/BT/optimizer перенесена на GPU; scheduler fail-closed и GPU numerical/model preflights добавлены. Это **не меняет** native estimator на LoRA/ST и **не доказывает** GPU hardware acceptance без запуска на настоящей карте. Исторические CPU результаты v0.1 не подписываются как CUDA результаты.

## Что должно появиться в будущей презентации после команды пользователя

1. Отдельное название native recipe и явная строка «не LoRA/ST».
2. Точные GGUF SHA / pinned runtime, hardware, profile и actual completed rows.
3. Unit/integration/smoke — инженерные проверки; большой pretrained run — отдельные результаты.
4. Для кривых: фактическая m и protected floor, не только α.
5. Для anchors: extractor scope/coverage, exact source retrieval, extra embedding/re-prefill cost; recent — тот же cap, full — другой.
6. Для выводов полезности: независимые человеческие оценки, если они реально собраны.
7. Сохранить отрицательные результаты / collapse / time-budget pause. Не переносить tiny-числа в утверждение о качестве моделей.

Текущие слайды и protected v1.1 должны оставаться byte-for-byte неизменными до отдельной команды на редактуру.
