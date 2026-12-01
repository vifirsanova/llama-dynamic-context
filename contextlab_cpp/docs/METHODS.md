# Алгоритмы и измеряемые инварианты

## 1. Backend и точка вмешательства

Pinned llama.cpp: `63412d8737b3efa30748dd79ceb2c93487e19f2b`. Launcher проверяет SHA-256 исходного tar.gz; CMake проверяет checksum **полученного patched graph**, а также vendored JSON/HTTP headers. Patch находится целиком в `patches/`; он не редактирует protected-проект.

В `build_attn_mha` после Q/K matmul, model-specific cap/bias и **до** `ggml_soft_max_ext` добавлен `GGML_OP_CUSTOM`. Четыре настоящих входа: scores, Q, K и causal mask. Выход реально подаётся в softmax. Callback исполняется при compute, не при input setup. Когда маска отключена, scores копируются без изменения. Hook существует и в full control, так что его накладные расходы не спрятаны только в опытном режиме.

Контракт: только causal generative architectures `llama` / `qwen2`, один KV stream / sequence 0, F32 Q/scores и F16/F32 K/mask, dense attention, FlashAttention disabled. Default K/V F16. Unsupported shape/type даёт ошибку после синхронизации, не пропускает вмешательство молча. llama.cpp остаётся стандартной полной зависимостью, не переписанной toy-моделью.

**v0.2: strict CUDA.** `offload_kqv=true`, `op_offload=true`, полное размещение весов в VRAM (включая token embeddings). Patched `ggml-cuda.cu` поддерживает только маркированный ContextLab `GGML_OP_CUSTOM` и вызывает native CUDA kernels на **том же CUDA stream**. CPU callback для strict runtime — ошибка. `GGML_CUDA_GRAPHS=OFF`: capture/replay нельзя включать, иначе host dispatch мог бы не увидеть новую metadata. FlashAttention также OFF. До любых graph splits отдельный scheduler audit отклоняет каждый вычислительный node, назначенный не CUDA. Патчи scheduler/CUDA dispatch имеют точные before/after SHA-256 в `patches/UPSTREAM_LOCK.json`.

Q/K pooling, shared-LN MLP, его backward, reduction policy gradient, gradient clip, Adam, BT-head/validation calibration, L2/cosine, sampling и reference NLL используют CUDA. Native gradient reductions фиксированного порядка, без nondeterministic float atomicAdd. CPU реализует reference oracle для проверок, инициализацию RNG/весов, управление, строки/закрытую грамматику якорей, metadata-политики eviction, IO и отчёты. Cached vectors/optimizer snapshots пересекают host boundary явно; это не CPU-обучение. Реальные GPU acceptance `cuda-check` / `preflight` / `smoke` обязательны на целевом hardware; успешная компиляция и старые CPU traces их не заменяют.

Не сравнивайте этот dense full baseline с несогласованным оптимизированным upstream FlashAttention и не называйте маску sparse speedup. Подробный execution contract: [CUDA.md](CUDA.md).

## 2. Q/K features и причинность

Для KV-head g объединяются соответствующие последовательные query heads GQA. Для позиции t:

- Q — среднее query vectors своей GQA-группы по **доступному префиксу текущего query block**, от floor(t/B)·B до t включительно.
- K — среднее ключей в **завершённом** key block b < floor(t/B).
- Для текущего блока gate не вызывается, M=1. Будущие позиции отсекаются штатной causal mask независимо от gate.
- Для Q не используется summary будущего конца блока. K-блок считается только при b < текущего query block; его содержимое целиком в прошлом.
- `LayerNorm(q)` и `LayerNorm(k)` имеют общие обучаемые affine параметры. Конкатенация `[q, k, q*k]` → Linear(3d,64) → SiLU → Linear(64,2).
- Один gate action на `(layer, KV-head, query position, completed key block)`, распространяется на query heads этой GQA-группы и все key positions блока. Default every_n=2, block=16.

Native runtime использует KV и cache causal Q prefix. В CUDA-ветке prefix хранится на GPU по слоям/KV-head/позициям; чтение ограничено позициями ≤ текущей, даже если batch содержит будущее. Это **не execution path v1.1 с use_cache=false / полным replay на каждом шаге**. Семантическую причинность проверяет изменение будущих токенов при неизменном execution shape. Битовая эквивалентность разных batch shapes не заявлена.

## 3. Stage I: Bradley–Terry head, не LoRA

В памяти одновременно находится один frozen квантованный backbone. Для каждого выбранного HH pair получаем **настоящий** last-token hidden vector после `prompt + completion`, нормируем L2 и кэшируем. Frozen feature extractor не меняется.

`R(h)=wᵀh`, `L_BT=softplus(-(R(chosen)-R(rejected)))`.

Обучаются только w с Adam / weight decay. Prompt-disjoint train и validation берутся из helpful-base/train по детерминированным hash buckets; eval — из helpful-base/test, с exact structured-prompt dedup против всех выбранных train/validation/gate prompts. Отбор по длине явно зафиксирован в manifest: это короткая и смещённая подвыборка HH, не весь HH.

Validation mean / standard deviation нормируют R. Для диагностики `judge_validated` требует ≥32 validation pairs и accuracy ≥.55. Это простой инженерный guard, **не независимая человеческая валидация**. Smoke с 4 val pairs всегда unvalidated. Даже хороший guard не делает proxy reward эквивалентом полезности.

В отличие от v1.1, **ни LoRA, ни backward через quantized backbone не выполняются**. Эту строку нужно сохранять в любых будущих материалах.

## 4. Stage II: Bernoulli score-function

Две выходные оценки gate дают `z = z1 − z0`, `pθ = sigmoid(z/τ)`. При обучении action `a~Bernoulli(pθ)`. RNG counter-based keyed by seed/layer/head/query/keyblock, поэтому graph scheduling не меняет выбор в одинаковой execution shape. Температура геометрически меняется 1.0→0.2. В этом **нативном** рецепте она меняет распределение Bernoulli; это ещё одно отличие от hard Gumbel/ST.

При фиксированной полной истории дискретных action языковая модель не имеет прямой непрерывной зависимости от θ. Можно оценить градиент ожидаемой полезности через log-probability действий, не реализуя autograd через GGUF:

`∇θ E[U] = E[(U − baseline) Σ_i ∇θ log Bernoulli(a_i;p_i)]`.

Для одного действия `∂ log P(a)/∂z = (a−p)/τ`; дальнейший backward MLP / LN реализован аналитически; CPU reference проверен finite differences для **всех** trainable parameters. Пулы Q/K рассматриваются как состояние, обусловленное предыдущими дискретными действиями, а не как отдельный непрерывный autograd путь. Все θ-зависимые sampled actions включаются в score sum, включая prompt prefill. Это честный likelihood-ratio estimator, не прямой `.backward()` через token ID, но он высокодисперсионный.

### Proposed-native

4 последовательных rollout (smoke:2), temperature=.8, top-k=32. После каждого генерация и trace сохраняются, gate выключается, frozen backbone получает **тот же дискретный ответ** для reward feature.

`U = clip(R_norm, -20, 20) − λ|m−α|`, λ=1.

Для rollout r baseline — mean U остальных rollout этого же prompt; gradient суммируется и делится на число rollout. Adam lr=.0003, gradient clip L2=1.0. Это не GRPO/PPO: нет policy ratio, clipped PPO objective, trust region или group-standardized advantage. При immediate EOS reward=-5, пустой ответ не выдаётся за хороший.

### Selfdistill-native

Frozen full LLM greedy continuation кэшируется как reference (при immediate EOS явно отмеченный fallback — короткий HH chosen). Один stochastic gate teacher-forced pass: `U=−NLL(reference)−λ|m−α|`. Baseline — previous EMA, коэффициент .9; затем обновление score-function. Это **не** полный v1.1 selfdistill surrogate и не вариант SteeM. Proposed/selfdistill имеют разное training compute; manifest не называет их matched-compute.

### Что означает бюджет

m — mean mask по видимым причинным связям **только patched layers**, с multiplicity query heads / key tokens, включая защищённый текущий блок. Отдельно сохраняется m по только eligible completed-block edges. Нижняя достижимая m_all не меньше protected_fraction; при коротком контексте α=.10 может быть недостижима. Штраф — цель, **не принудительная квота**. При annealing и hard inference возможен collapse в 0/1; сравнивать надо измеренное m, а не одну и ту же α в названии. Двухшаговый smoke проверяет движение весов, не обучение качественной политики или соблюдение бюджета.

Deterministic inference: `a = (p>=.5)`. Ablations меняют интерпретацию уже обученных scores: hard additive (−∞), soft multiply (p). Они не переобучены под новую маску.

## 5. Настоящий KV eviction

Полный source dialogue остаётся в приложении, но после каждой assistant-реплики в KV-режимах декодируется только **новый template-token suffix**. Prefix проверяется по IDs, не по ненадёжной длине UTF-8 строки.

1. Прочитать занятые cache cells и их реальные позиции из pinned `llama_kv_cache`.
2. Выбрать позиции политикой; `used_before` измерить, не предсказать по длине текущего хода.
3. Вызвать `llama_memory_seq_rm` на каждой выбранной позиции, обновить token-ID map.
4. При compact=true перенумеровать выжившие позиции в порядке, **одновременно сформировать remap IDs**.
5. Через `memory_update(false)` применить штатный RoPE K-shift, синхронизировать и проверить, что pending shifts исчезли. **До сериализации:** state API не переносит отложенные shifts.
6. Round-trip sequence state через публичный API физически упаковывает K/V survivors. Цена = wall-time операции + действительный размер host state ×2, включая метаданные.
7. Remap накопленных importance scores; убедиться, что measured occupancy decrease совпадает с удалёнными записями и map имеет ту же cardinality. Продолжить decode.

Raw attention policy измеряет текущие вычисленные scores по всем видимым heads / queries / слоям; положительные значения усредняются. Probability policy использует causal row-softmax для двух pinned моделей без дополнительных sink/cap-механизмов. Это эвристики внимания, не классификаторы истинных пользовательских фактов.

Свободная ячейка ≠ обнулённые bytes, allocated GPU memory release, удалённый факт или unlearning. K/V survivors сохраняют информацию предыдущих вычислений даже после удаления других ячеек.

## 6. Якоря и provenance

- Извлекаются **только user-role** явные утверждения в закрытой грамматике EN/RU: имена dog/cat отдельно, текущий язык программирования, город, любимый цвет, пищевая аллергия, имя пользователя, несколько accessibility requirements.
- Это не универсальный semantic parser. Вопросы, размеченные гипотетические / цитируемые / отрицательные утверждения консервативно пропускаются. Нет произвольного LLM-extractor, выдаваемого за проверенный.
- Запись содержит whole sentence, точные byte spans исходного user turn, relation, value, timestamp/turn, status, supersedes. Новое явное значение того же relation заменяет active version; другая связь (cat вместо dog) не перезаписывается.
- Retract — логическое состояние; исходная история и trace не исчезают с диска.
- Store capacity ограничена (night 128): сначала убираются inactive, затем oldest active. Evictions логируются; отсутствие извлечения не выдаётся за отсутствие реального факта.
- Query-conditioned intent / lexical shortlist защищает от нерелевантной персонализации. После shortlist — реальный cosine L2-normalized frozen-LLM last-token vectors. Это не специально обученная sentence embedding model; качество semantic matching надо измерять отдельно.
- Cache embeddings включает hash GGUF / текста / метода / лимита и numerical identity (policy, build, runtime settings, GPU/driver для CUDA). В trace есть время, новые embedding tokens и hits. Query-факт не ищется по правильному ответу benchmark.
- Выбранные целые источники с номером хода и временем сериализуются как **цитируемые данные user**, не как привилегированная system-инструкция. Затем добавляются последние целые сообщения. Текущий user request и system/template входят в общий token cap; скрытого усечения запроса нет.
- Каждый изменённый assembled context очищает KV и проходит новый prefill. Извлечение, retrieval, embedding и prefill входят в total wall-time.
- Oracle использует размеченные source turns независимо от extractor. Его нельзя называть deployable automatic memory.

## 7. Evaluation и справедливость

Recent / anchors / oracle / gate имеют одинаковый **верхний token cap**, модель и decoding, но не одинаковое фактическое число tokens. Full-history имеет больший cap; persistent-KV режимы — другой effective context и отдельную стоимость пошагового prefill/trim. Их не следует показывать как equal-budget anchors experiment.

Memory scoring — case-insensitive boundary-substring check с required alternatives и forbidden values. Это воспроизводимая, но несовершенная лексическая диагностика: она может наказать корректную парафразу/упоминание в отрицании и не измеряет общую полезность. HH NLL/reward выводятся отдельно; в HH single-prefill control якоря не включаются, KV trimming между ходами не запускается, что явно записано в каждой HH-строке. Основная проверка KV — многоходовая memory suite.

Seed усредняются внутри query, связанные counterfactual queries объединяются в независимую группу, затем bootstrap (500 resamples) по группам. Для anchors↔recent, oracle↔recent, proposed↔selfdistill .50 считаются paired differences. Слепые A/B формы экспортируются без заполненных оценок. Human importer требует настоящий judge_id, отбрасывает дубли и не превращает множество судей на один query в независимые queries.

Ни тренировочный reward, ни lexical score не дают права заявлять рост human usefulness. Никакие результаты внешних статей в экспериментальные JSONL не вставляются.
