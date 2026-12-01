# v0.2 strict CUDA — что проверено, а что ещё нет

> **Статус: CUDA candidate, не пройденная GPU hardware acceptance.** В sandbox нет NVIDIA GPU/драйвера. Компиляция CUDA, CPU mathematical/reference checks и проверки интерфейса **не заменяют** запуск CUDA kernels на RTX 4070. Здесь нет измеренного пика VRAM, GPU throughput или доказательства завершения `night` за 8 часов.

Актуальные материалы: `validation/strict-cuda-v0.2/`. Историческая v0.1 со 147 CPU-строками и CPU resume-equivalence сохранена отдельно: `validation/legacy-cpu-v0.1/`, [VALIDATION_CPU_V0_1.md](VALIDATION_CPU_V0_1.md). Она не переименована в CUDA-эксперимент.

## 1. Среда и сборка

Linux x86_64 / Debian 13, GCC 14.2, CMake 3.31.6; 2 CPU, около 1.9 GiB RAM, без swap и NVIDIA device. Compilation jobs=1. Для compile-only проверки установлен NVIDIA Toolkit из проверенных redistributables: NVCC **13.0.88**, cudart **13.0.96**, cuBLAS **13.1.0.3**, architecture **89**. Native learner компилируется без fast math, с `--fmad=false`; upstream quantized CUDA kernels сохраняют собственные flags.

- Native `src/cuda.cu`: **скомпилирован успешно**, включая attention/QK/gate backward, BT calibration/gradient, policy gradient, Adam, sampling.
- **Полная strict-CUDA сборка и линковка `contextlab` / `contextlab_tests`: PASS, exit 0.** Повторный build прошёл через сам `run.sh` с `CTX_OFFLINE=1`, Toolkit 13 / arch 89 / jobs=1. Это не только отдельно скомпилированный `.cu` или backend target.
- Отдельная CPU-reference сборка: **успешна**; это диагностическая сборка, не производственный default.
- CUDA Toolkit 12.9.86 с glibc 2.41 не скомпилировал native unit из-за `sinpi/cospi` exception specifications. Этот неуспех не скрыт; Toolkit 13.0.88 устранил конфликт без изменения системных/NVIDIA headers.

Логи находятся в `validation/strict-cuda-v0.2/logs/`. Полные compiler/version/binary hashes и итог full build — в `build-environment.json`. Лог actual launcher build: `logs/cuda-launcher-build.log`. Даты machine-generated журналов — показания часов sandbox, не независимое утверждение о календарной дате исследования.

## 2. Что действительно исполнено без GPU

### C++ reference units: 111 passed, 0 failed; CTest: 1/1

В дополнение к SHA-256, atomic/fsync/JSONL, finite differences **всех** параметров gate, BT learning, Adam/checkpoint replay, EN/RU source anchors и 21-mode invariants проверены:

- обязательная явная execution policy; отказ от `auto`, partial offload и strict config без GPU monitor;
- CPU binary не может исполнить strict-CUDA профиль;
- реальный CPU `ADD` graph отклоняется scheduler **до исполнения**: output сохраняет sentinel, статус failure;
- `.cu` **и** `.cuh` изменяют source fingerprint;
- CPU/legacy/CUDA checkpoint metadata нельзя смешать даже в interactive CLI/UI;
- изменение runtime config для interactive trained gate отклоняется;
- zero block/every_n/checkpoint interval и unsupported CUDA hidden size отклоняются;
- report сохраняет CPU-reference provenance и не выдаёт синтетический CPU-row за CUDA-audited результат.

Это проверки host/reference кода и математического oracle. Они **не являются исполнением GPU backward/Adam**. CUDA-linked unit executable также реально запущен: **110 passed, 0 failed; CTest 1/1**. Он пропускает один специфический для CPU-stub тест. Это по-прежнему reference checks, а не реальные `cuda-check` kernels.

### Конфигурации и отрицательные проверки — PASS

Все пять shipped profiles проходят `plan`: **21 режим** в каждом; `device=cuda_strict`, `gpu_layers=-1`, monitoring обязателен. Номинальные evaluation rows: night 2016, smoke 147, quick 210, qwen-night 1008, reference-scale-native 9072. Это план, **не выполненные CUDA rows**.

CPU-reference binary с штатным strict JSON:

- `run`, `chat`, `integrate`, `serve` → **exit 1**;
- refusal происходит **до создания output directory**, загрузки assets или обучения.

Launcher без `nvcc` → exit 1 / инструкция по установке, без CPU substitution. `CTX_CUDA=0` → exit 1. В тестовой копии upstream изменение `ggml-backend.cpp` отклонено exact-hash patch checker. `bash -n run.sh` прошёл.

Файлы: `config-and-refusal.json`, `launcher-refusal.json`, `logs/plan-*.json`, `logs/tamper-refused.txt`.

**CUDA-linked binary без устройства тоже проверен:** `cuda-check`, `doctor`, `run`, `chat`, `integrate`, `serve` вернули exit 1 / `STRICT CUDA ... CPU fallback forbidden`, без output directories. При `GGML_CUDA_ENABLE_UNIFIED_MEMORY=1` отказ происходит ещё до доступа к драйверу. Файл `cuda-unavailable-refusal.json` — доказательство отрицательного теста, **не GPU acceptance**.

### Реальные GGUF — только CPU-reference regression

Повторно исполнены integration tests на реальных local GGUF в **явно выбранном CPU-reference** режиме; итоги каждого запуска находятся в `cpu-reference-integration/` и `cpu-reference-qwen/`, включая execution policy/build. По 13 проверок: forward, настоящие изменения pre-softmax scores, all-one identity, gradients, same-shape seeded replay/causality, actual KV deletion/remap/physical packing/RoPE/decode, source anchors/vector retrieval, BT learning.

Отличие batched и one-token quantized paths сохраняется в `numeric_diagnostics`; равенство разных execution shapes не заявлено. Эти CPU integration checks не доказывают правильность CUDA custom dispatch.

### Дополнительная v0.2 reference smoke / resume regression — PASS

На **явно CPU-reference JSON**, не на штатном strict profile, выполнена новая orchestration-проверка: **147 уникальных rows / 21 режим / 10 gates / 20 ненулевых updates**. Во время evaluation послан настоящий SIGTERM: exit 2 / paused; `--resume` завершился 0. Повторное продолжение оставило 147→147 строк, тот же SHA-256 `results.jsonl` и все 10 checkpoint hashes. Изменённый config отклонён с exit 1, без смешивания результатов. Reports корректно показывают `cpu_reference` и **0 CUDA-audited rows**.

Это дополнительная проверка host orchestration новой ветки, **не CUDA smoke**, не GPU checkpoint equivalence и не сравнение с непрерывным GPU-run. Компактные свидетельства: `cpu-reference-smoke-audit.json`, `cpu-reference-resume.json`, `cpu-reference-smoke-{manifest,summary}.json`, соответствующие логи. Большие дубли новых CPU checkpoints/results остаются в development cache; их полные hashes записаны, они не подставляются в production output.

### Интерфейс: 14/14 checks — PASS, на CPU-reference backend

Chromium → HTTP → настоящий C++ inference: 21 режим, правильная надпись **CPU REFERENCE · DIAGNOSTIC**, policy/build в API, CSRF guard, отказ interactive oracle, источник Rex с superseded Browny, prompt 238 ≤256 tokens, переключение вкладок, отсутствие JavaScript errors и horizontal overflow при 1440/390 px. Полученный ответ: `My dog is named Rex.` — не заготовка интерфейса.

Доказательства: `ui-reference-regression.json`, `ui-reference-{desktop,mobile}.png`. Производственный strict-CUDA HTTP inference без настоящей GPU здесь не проверен; штатный server в этой среде отказывается запускаться.

## 3. Что написано для GPU-приёмки, но не исполнено здесь

`./run.sh cuda-check`:

- actual CUDA normalization/dot, gate logits и **все** parameter gradients против CPU oracle;
- BT gradient/Adam steps, calibration и normalized reward score;
- точный checkpoint replay optimizer на том же CUDA backend;
- rollout policy-gradient aggregation / clipping / Adam / weight movement;
- NLL/KL, deterministic greedy tie-break и seeded sampling;
- отдельный fail-closed CPU-graph test.

`./run.sh preflight` на **обеих** Q4-моделях:

- custom CUDA mask действительно меняет logits; all-one сохраняет identity;
- Q/K gate backward + CUDA optimizer дают ненулевой gradient/delta;
- raw/probability importance действительно собираются;
- **все** audited arithmetic nodes назначены ровно `CUDA0`, отказов CPU нет;
- seeded replay/causal-prefix test, реальные KV/RoPE/packing/anchors/BT integration checks.

`./run.sh smoke`: все 21 режима / 10 trained gate / 147 evaluation rows с CUDA execution identity. Сам факт наличия исходников этих checks **не означает PASS**. Неуспех preflight запрещает продолжать production run; скрытого повторения на CPU нет.

## 4. Остаточные условия приёмки на RTX 4070

1. Успешные actual `cuda-check`, обе модели `preflight`, полная CUDA smoke matrix.
2. Проверить `audited_backends=["CUDA0"]`, `rejected_non_cuda_nodes=0`, finite outputs/gradients, ненулевые updates; сохранить реальные журналы и reports.
3. Повторить boundary-stop, настоящий SIGTERM, resume, idempotence и changed-config refusal **на CUDA**; сравнить checkpoint weights/moments/step/metrics с непрерывным CUDA run той же формы. CPU-проверка прошлого релиза это не заменяет.
4. Измерить actual peak VRAM/RAM, NVML UUID selection, temperature/cooldown, отказ при потере monitor/дефиците памяти, поведение на 55 W power cap. Guard проверяется между операциями, это не аппаратный thermal interlock.
5. Только затем запускать длительную night-серию. 8 часов — budget native invocation, не гарантия завершения и не измеренный runtime.

Команды и установка Toolkit без переустановки драйвера: [CUDA.md](CUDA.md). Новые outputs: `results/cuda-*`. Старые CPU checkpoints/embedding caches нельзя подставлять в CUDA-серию; fingerprints не редактировать.

## 5. Научные ограничения остаются

Frozen BT-head + Bernoulli score-function **не равны** LoRA/Gumbel-ST v1.1. Внешние SteeM/SeerAttention/H₂O/SnapKV не воспроизведены. Dense score mask не даёт sparse compute и не удаляет факт; occupied cells не равны released VRAM/secure erasure. Маленький HH reward/16 authored memory cases/lexical scoring не являются human usefulness. Целевое α не равно фактическому m; smoke не доказывает качественную политику, соблюдение бюджетов или superiority anchors/gate.

Исходный `/home/user/project/` v1.1 и текущая презентация сохраняются отдельно и не редактируются. Проверка хешей фиксируется в `protected-artifacts.json` перед упаковкой. Презентацию согласовывать с фактической реализацией только по отдельной команде.
