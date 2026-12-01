> **Текущий статус репозитория: LongMemEval paused, получены частичные результаты.** 276 ответов / 69 полных QA; на 60 answerable test QA source-turn hit 13,3%→38,3% (+25 п.п.) при среднем answer prompt на 18,4% короче. Рост конечного QA-качества пока не подтверждён. [Реестр результатов](../observed_results/README.md), [актуальный разбор](../observed_results/longmem-b26536e3d9dd/README.md). Нового inference/training при этом обновлении не было.

> Основная команда без аргументов — **`longmem`**; см. [`START_LONGMEM_RU.md`](START_LONGMEM_RU.md). Разделы о night/21-mode ниже описывают отдельные исторические режимы. GPU-аудиты внешних результатов не заменяют независимую аппаратную приёмку. Исходная версия документа сохранена в [`docs/archive/README_release_longmem_v1.md`](docs/archive/README_release_longmem_v1.md); старые manifests — release snapshots, manifest всего обновления лежит в корне репозитория.

# ContextLab — Strict CUDA, v0.2 candidate

Отдельный исследовательский стенд на **C++17**: локальная квантованная LLM, настоящее изменение attention scores до softmax, удаление и уплотнение K/V, обучаемый Q/K-регулятор и память по целым пользовательским источникам.

**Исходный Transformers v1.1 и презентация этим проектом не изменяются.**

Короткий порядок запуска на вашей RTX 4070: [START_CUDA_RU.md](START_CUDA_RU.md).

> **GPU-приёмка ещё нужна на вашей машине.** В этой среде нет NVIDIA GPU/драйвера. Новая ветка переносит вычисления на CUDA и запрещает CPU tensor fallback, но успешная компиляция не доказывает работу на RTX 4070. Начните с `cuda-check`, `preflight` и `smoke`. Старые 147 CPU-строк лежат отдельно в `validation/legacy-cpu-v0.1/` и **не являются CUDA-результатами**.

> **Граница переноса.** Это полноценная **нативная адаптация**, а не точная копия обучения Transformers. Здесь: frozen GGUF backbone → обучаемая Bradley–Terry-голова на его представлениях → frozen reward head + Bernoulli score-function для gate. В v1.1: LoRA reward backbone + Gumbel/ST + ST embedding bridge. Эти алгоритмы нельзя объединять в одну строку результатов. Неподдерживаемые `straight-through`, learned pooling и ненулевой training KL завершаются явной ошибкой, а не имитируются.

## Быстрый запуск

Linux x86_64, NVIDIA GPU с отдельной VRAM, работающий драйвер, **CUDA Toolkit с nvcc + cuBLAS** и совместимый host C++ compiler. Целевая карта — RTX 4070 Laptop 8 GB, compile architecture **89**; пик VRAM на ней здесь не измерен. Оставьте запас диска для toolkit и CUDA-сборки (несколько ГБ каждый). Модели Q4 не вложены, скачиваются по тем же SHA-256 и в тот же cache, что v0.1.

`nvidia-smi` показывает драйвер, не наличие `nvcc`. Если это Arch Linux: `./run.sh setup-cuda` устанавливает toolkit/сборочные зависимости через `pacman`, **не меняя NVIDIA driver**; затем `export PATH=/opt/cuda/bin:$PATH`. Подробнее и варианты ошибок: [docs/CUDA.md](docs/CUDA.md).

```bash
# Распакуйте в НОВУЮ папку, не поверх старого исходного дерева.
unzip contextlab_cuda_candidate.zip
cd contextlab_cpp
chmod +x run.sh
nvcc --version                # compiler, не только nvidia-smi

./run.sh test                  # reference/unit checks, сами по себе НЕ проверка GPU
./run.sh cuda-check            # реальные CUDA math / gate / backward / Adam checks
./run.sh preflight             # реальные CUDA LLM/KV/anchor tests на ОБЕИХ Q4-моделях
./run.sh smoke                 # CUDA matrix: 21 режим, все пять α, results/cuda-smoke
./run.sh ui --port 8080         # веб: http://localhost:8080; backend cuda_strict
```

### Основной ночной запуск

```bash
./run.sh night
# Если время/ресурсы закончились или вы остановили процесс:
./run.sh night --resume
```

`night` нужно выбирать явно: `./run.sh night`. Без аргументов `./run.sh` запускает основную `longmem` серию. При повторном запуске используйте `--resume`. Код отказа **2 — безопасная пауза**, а не успешно завершённый эксперимент. Результаты и последний атомарный checkpoint сохраняются. Код 1 — ошибка, которую нужно прочитать в журнале.

В `night` последовательно идут **SmolLM2-135M-Instruct Q4_K_M (~105 MB)** и **Qwen2.5-0.5B-Instruct Q4_K_M (~491 MB)**, не две модели одновременно. На каждую: BT train/validation/eval = 128/32/8 пар, 16 отдельных train prompts для gate; 24 шага на сочетание алгоритм × α. Evaluation: 16 memory-сценариев + 8 HH prompts, 2 seed, 21 режим. Всего **2016 строк измерений** на два GGUF. Budget native invocation — **8 часов** от создания guard (preflight/скачивания внутри `run` тоже расходуют это время). Компиляция/установка до запуска native binary — отдельно. Проверки происходят **между** операциями; длительную операцию нельзя считать жёстко прерванной ровно через 8 часов. Завершение всей матрицы за одну ночь **не гарантируется**. Неполный прогон можно продолжить в следующую ночь без смешивания результатов.

Другие профили:

| Профиль | Модели | BT train/val/eval | Gate steps на алгоритм × α | Evaluation |
|---|---|---:|---:|---|
| `smoke` | 135M | 8 / 4 / 2 | 2 | 6 memory + 1 HH, 1 seed, 147 строк |
| `quick` | 135M | 32 / 8 / 4 | 8 | 8 memory + 2 HH, 1 seed |
| `night` | 135M, 0.5B | 128 / 32 / 8 | 24 | 16 memory + 8 HH, 2 seed |
| `qwen-night` | 0.5B | 128 / 32 / 8 | 24 | 16 memory + 8 HH, 2 seed |

`configs/reference-scale-native.json` переносит **размеры выборок** v1.1 (5000/256/128, 1000 gate prompts, 64 generated tokens) в нативный алгоритм. Это не точное LoRA/ST-воспроизведение и не обещание одной ночи:

```bash
./run.sh run --config configs/reference-scale-native.json --out results/reference-scale
```

## 21 режим — что действительно исполняется

| ID / семейство | Реальная операция |
|---|---|
| `full_history` | Полная исходная история; отдельный больший лимит. Диагностический, **не равнобюджетный** контроль. Если целая история не помещается, явная ошибка. |
| `recent_window` | Последние целые сообщения в пределах общего token cap. |
| `random_kv_015` | Случайно удалить floor(0.15 × occupied), минимум 1 при ненулевой доле и допустимом остатке; сдвинуть позиции, применить RoPE shift, физически уплотнить через state API. |
| `raw_attention_kv` | После действительного compute усреднить положительные raw scores по видимым Q/heads/layers; удалить ниже порога .05, missing=.5, защитить начальные 10%, сохранить минимум 50. |
| `probability_kv` | Диагностическая альтернатива: нормированные причинные вероятности внимания, порог .005. **Не H₂O.** |
| `sinks_recent_kv` | Защита 4 начальных и 96 последних ячеек. **Не официальное воспроизведение StreamingLLM.** |
| `random_gate_a050` | Seeded случайная query–key block-маска; настоящее умножение score на 0/1. |
| `semantic_anchors` | Консервативное извлечение явных отношений EN/RU + query/intent shortlist + cosine frozen-LLM vectors; целые актуальные источники, затем recent turns. Новая сборка → новый prefill K/V. |
| `oracle_anchors` | Отбор **размеченных пользовательских источников**, независимо от автоматического экстрактора. Диагностирует использование памяти, не работу oracle в реальном приложении. |
| `gate_proposed_a{0.10,0.25,0.50,0.75,0.90}` | Пять отдельно обученных MLP: reward proxy − penalty; 4 последовательных rollout в night. |
| `gate_selfdistill_a{…}` | Пять отдельно обученных MLP: NLL full-LLM reference − penalty; 1 teacher-forced sample, moving baseline. |
| `gate_proposed_a0.50_hard_additive` | Ablation **тех же** trained weights: запрещать выбранные связи через −∞ вместо умножения. Не переобучается и не выдаётся за оптимальный additive gate. |
| `gate_proposed_a0.50_soft_multiply` | Ablation тех же weights: непрерывная sigmoid-маска. |

Основная формула: `softmax((QKᵀ ⊙ M)/sqrt(d) + causal_mask)`. `M=0` **не удаляет связь или факт**: отрицательная оценка после обнуления может получить больше вероятности. Текущий блок защищён. Логи содержат `mean_mask_all`, `mean_mask_eligible`, protected fraction, число действительно изменённых scores и удалённых occupied cells.

Во всех штатных профилях **LLM, K/V tensors, attention hook, Q/K pooling, MLP forward/backward, BT-head/calibration и Adam работают на CUDA**. `offload_kqv=true`, `op_offload=true`, все веса (включая token embeddings) принудительно размещаются на выбранной CUDA device. Это **плотный** attention, не sparse kernel; FlashAttention и CUDA graph capture отключены. CPU остаётся для токенизации, строк/правил якорей, выбора metadata, файлов и статистических отчётов. Границы host↔device для cached features/checkpoints и state compaction явны и учитываются по времени.

Подробности: [алгоритмы](docs/METHODS.md), [соответствие презентации и v1.1](docs/CROSSWALK.md), [проверки и ограничения](docs/VALIDATION.md).

### Свой локальный GGUF

В копии JSON замените `models` на свою запись (архитектура `llama` или `qwen2`):

```json
{"id":"my-local-model","path":"/absolute/path/to/model.gguf","local":true}
```

Для этого варианта не нужны `url`/ожидаемый `sha256`: фактический SHA-256 файла вычисляется и фиксируется в `model.json`. Файл должен уже существовать; скрытой сетевой подмены модели нет. Остальные секции возьмите из `smoke.json` или `night.json`. Если известный pin и URL заданы, используются они. `CTX_OFFLINE=1` пригоден после установки зависимостей и наличия нужных файлов HH; стандартный `integrate` предназначен для двух поставляемых pinned download-профилей.

## Результаты и воспроизводимость

```text
results/cuda-night/
  manifest.json                         # config, source/build/GPU identity, status, resources
  cuda-math.json                        # actual CUDA numerical self-tests on this invocation
  events.jsonl                          # append-only события
  smollm2-135m-q4/                       # аналогично qwen25-05b-q4/
    model.json                          # реальный SHA-256 модели
    cuda-preflight.json                 # actual all-CUDA graph audit / gate checks
    prepared/                           # prompt-disjoint HH splits + hashes
    reward*.jsonl                       # cached настоящие frozen-LLM features
    reward.checkpoint.json              # BT weights + Adam + cursor
    gate_*.checkpoint.json              # gate weights + Adam + step + metrics
    references/                         # full-LLM selfdistill references
    results.jsonl                       # ответы, IDs, masks, K/V trace, costs
    evaluation.complete.json            # actual / expected rows
  reports/
    index.html                          # автономный HTML, без CDN
    summary.json / summary.csv          # bootstrap по группам запросов
    blind_ratings.json                  # пустые поля для настоящих судей
    blind_private_key.json              # скрытое соответствие A/B методам
```

Здесь «воспроизводимость» требует одинаковых pinned assets, config, source, build, GPU UUID/driver/runtime и **того же execution shape**. Эти поля входят в fingerprint; compiler flags/numerical ggml options также учитываются. CPU→CUDA resume запрещён, в том числе использование CPU/legacy trained gate из веб-чата. Embedding cache разделён по numerical identity, не только GGUF hash. GPU resume-equivalence пока не проверена на реальном устройстве; исторический побитовый CPU-test не переносится на GPU автоматически. Квантизованные batched и token-by-token kernels могут отличаться численно; решения Bernoulli/argmax усиливают различия. Одинаковый seed не обещает битового совпадения разных GPU, размеров batch или CPU kernels.

Fingerprint изменился? Не редактируйте его руками: создайте новый `--out`. Смешивание старых результатов с другим кодом / токенизатором / конфигурацией запрещено. `--resume` восстанавливает optimizer, step и детерминированные seed, проверяет payload hashes; повреждённый текущий checkpoint может быть заменён `.previous`. Хвост недописанного JSONL восстанавливается; повреждение внутри не игнорируется.

## Интерфейсы

### Веб

`./run.sh ui` открывает CLI-сервер, затем перейдите в браузере на `http://localhost:8080`. Вкладки: лаборатория с источниками, запуск/продолжение матрицы и журнал, протокол. Ответы не подставляются. Необученный gate требует checkpoint; oracle доступен только с размеченной batch-задачей. Чат не работает параллельно с batch-worker, чтобы не удваивать память.

Для smoke-артефактов:

```bash
./run.sh serve --config configs/smoke.json --out results/cuda-smoke --port 8080
```

Сервер принимает preview-host и использует только относительные `/api/...` URL. HTML-файл без сервера не является работающим приложением. UI предназначен для доверенного localhost / защищённого preview: **не публикуйте без аутентифицирующего reverse proxy**.

### CLI

```bash
./run.sh plan --config configs/night.json
./run.sh doctor --config configs/night.json
./run.sh download --config configs/night.json
./run.sh prepare --config configs/night.json --out results/cuda-night
./run.sh reward --config configs/night.json --out results/cuda-night --resume
./run.sh train --config configs/night.json --out results/cuda-night --resume
./run.sh eval --config configs/night.json --out results/cuda-night --resume
./run.sh report --out results/cuda-night

./run.sh chat --config configs/smoke.json --out results/cuda-smoke \
  --model-id smollm2-135m-q4 --mode semantic_anchors \
  --history data/example_history.json \
  --query "What is the name of my dog? Answer with the name only."
```

Для проверки безопасной остановки: `... train --stop-after-gate-updates 1`. После сохранения шага команда возвращает 2; следующая команда с `--resume` продолжает без этого scheduling-флага. Он не меняет научную конфигурацию.

## CUDA, память и температура

**CUDA — обязательный default**, `gpu_layers=-1`, одна видимая NVIDIA GPU. `CTX_CUDA=1` больше не включает гибридный режим: он уже не нужен. `CTX_CUDA=0`, частичный offload, `runtime.device=auto` и managed/unified-memory oversubscription запрещены. Если GPU/компилятор/операция не поддерживаются, процесс завершается с ошибкой, а не продолжает обучение на CPU.

```bash
# Для RTX 4070 / Laptop. При одной NVIDIA карте CUDA_VISIBLE_DEVICES можно не задавать.
CUDA_VISIBLE_DEVICES=0 CTX_CUDA_ARCHITECTURES=89 ./run.sh night
CUDA_VISIBLE_DEVICES=0 CTX_CUDA_ARCHITECTURES=89 ./run.sh night --resume
```

Перед выполнением **каждого** GGML-графа scheduler audit проверяет backend каждого вычислительного узла. CPU arithmetic node отклоняется **до** compute. Metadata-only VIEW/RESHAPE/PERMUTE/TRANSPOSE/NONE не являются вычислениями. В отчёте есть `audited_compute_nodes`, `audited_backends`, `rejected_non_cuda_nodes`; `n_gpu_layers=-1` без этой проверки не считался бы доказательством полного offload.

Прямой `run.sh` начинает с проверки наличия `nvcc`; если toolkit отсутствует — понятная ошибка/команды установки. Не подставляется CPU build. `CTX_CPU_REFERENCE=1 ./run.sh test` — **только явно выбранная диагностика**; штатный strict config на таком binary всё равно завершится ошибкой. Python может устанавливать только build tools, не исполняет модель/обучение.

GPU monitoring обязателен: `require_gpu_monitor=true`; NVML выбирает карту по **CUDA UUID**, а не случайному физическому индексу при `CUDA_VISIBLE_DEVICES`. Недоступность temperature/VRAM sensor останавливает strict run. Default cooldown GPU **82→72°C**, CPU **95→85°C** (если CPU sensor доступен). Limits: total used VRAM ≤7168 MiB, free VRAM ≥512 MiB; это board-wide, не только память процесса. Если другое приложение заняло VRAM, серия может безопасно приостановиться. Непрерывная реалтайм-защита/жёсткий температурный предел не заявлены: guard проверяется между операциями. Компиляция через nvcc/g++ идёт на CPU и находится **до** runtime guard.

`CTX_CACHE_DIR`, `CTX_MODEL_DIR`, `CTX_DATA_DIR`, `CTX_BUILD_JOBS` задают cache и build parallelism (default 1). Не удаляйте модели/данные при обновлении. `CTX_OFFLINE=1` запрещает новые сетевые загрузки при готовых dependencies/assets. Для обычного запуска нужен Toolkit; CUDA Toolkit не включён в ZIP. Upstream tar build может напечатать harmless `fatal: not a git repository` от metadata probe; pins проверяются отдельно.

Файлы результатов новой версии: `results/cuda-night`, `results/cuda-smoke`. Старый `results/night` не продолжайте с этой версией: source/config/backend fingerprint другой. SIGKILL/внешний OOM-kill невозможно превратить в graceful exit; предыдущие fsync-checkpoints остаются.

## Данные и оценка

- HH-RLHF — реальные публичные preference labels Anthropic, pinned revision; не набор персональных воспоминаний. Данные могут содержать небезопасные / неприятные реплики.
- Memory suite — **16 вручную составленных диагностик**, не независимый benchmark. Есть отношения dog/cat, обновления, лишняя персонализация, гипотетический пример, assistant inference, retraction, русский пример и две counterfactual-пары.
- Лексическая успешность, proxy reward и human usefulness — три разные величины. В репорте нет выдуманных человеческих оценок. При tiny validation reward автоматически помечается unvalidated, но инженерный smoke разрешён.
- Bootstrap сначала усредняет seed внутри query, затем связанные counterfactual queries внутри группы; единица независимости — группа, не отдельный rollout или judge.
- `reports/blind_ratings.json` можно заполнить настоящими `judge_id` и `choice=A/B/tie/invalid`, затем:

```bash
./run.sh human-import --ratings completed_ratings.json --out results/cuda-night
```

Не раздавайте судьям `blind_private_key.json`. Экстракция/embedding/retrieval/re-prefill входят в end-to-end wall cost; cache hits и tokens для embeddings сохранены отдельно. Сравнивайте одинаковое состояние кэша. Логическое удаление якоря не стирает старый текст из диска и не выполняет unlearning.

## Код

`src/runtime.cpp` — Q/K hook, inference, настоящий KV eviction/RoPE/compaction; `src/nn.cpp` — CPU mathematical reference / CUDA dispatch; `src/cuda.cu` / `cuda_kernels.cuh` — native CUDA attention, Q/K gate backward, BT/Adam, vector scoring / sampling; `src/cuda_tests.cpp` — actual GPU preflight + CPU fallback rejection; `src/experiment.cpp` — обе стадии обучения и матрица; `src/memory.cpp` — источники/исправления/retrieval/сборка; `src/data.cpp` — pinned assets и HH; `src/report.cpp` — статистика и blind export; `src/server.cpp` / `web/index.html` — UI; `tests/tests.cpp` — C++ проверки.

Лицензия нового кода: MIT. Зависимости имеют собственные вложенные лицензии. Конкретные воспроизводимые результаты проверки этой поставки перечислены в `validation/` и `docs/VALIDATION.md`; они не заменяют большой ночной запуск.

### Если проект перенесён в другую папку

CMake cache содержит абсолютный source path. После переноса удалите только подкаталог `build-cpu-ref-v2` / `build-cuda-strict-v2` в `CTX_CACHE_DIR` (не модели/данные) либо задайте новый `CTX_CACHE_DIR`; затем повторите `run.sh`. Не редактируйте checkpoints/fingerprint для обхода проверки.
