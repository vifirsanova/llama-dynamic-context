# Strict CUDA: установка, контракт и приёмка

## 1. Важная граница проверки

В v0.1 `CTX_CUDA=1` означал **гибрид**: часть matmul могла идти на GPU, но attention hook и native learner оставались CPU. Для требования «строго CUDA» это **не подходит**. Запускать старый архив с одним дополнительным флагом недостаточно.

v0.2 — новая, **пока требующая GPU hardware acceptance** ветка. В среде разработки есть C++ compiler и установлен compile-only NVIDIA Toolkit, но **нет NVIDIA device/driver**. Факт компиляции не означает, что CUDA kernels уже проверены на RTX 4070. Истинный статус см. [VALIDATION.md](VALIDATION.md); исторический CPU smoke хранится отдельно.

## 2. Что значит strict

| Действие | Где |
|---|---|
| Frozen quantized LLM matmul, norms, RoPE, attention softmax/V, K/V tensors | CUDA / VRAM |
| Настоящий pre-softmax hook, Q/K pooling, MLP gate forward/backward | Native CUDA kernels, в stream ggml-cuda |
| BT-head forward/gradient, calibration/normalization, policy-gradient aggregation, clip, Adam | Native CUDA kernels |
| L2 normalization / cosine reranking, token sampling, reference NLL / KL diagnostic | CUDA kernels |
| Tokenizer/chat template, закрытая EN/RU грамматика якорей, source/version metadata, выбор IDs для eviction, управление и отчёты | CPU, намеренно |
| GGUF/HH read, features/checkpoints serialization, state round-trip compaction | CPU IO + явные host↔device copies |
| CPU reference oracle в unit / CUDA numerical comparisons | Только проверка формул; не production training |

Host также ведёт скалярные schedules/utility/EMA и статистику по возвращённым scalar diagnostics; это не исполнение MLP, tensor reductions/gradients или optimizer на CPU.

«Strict» **не означает нулевую загрузку CPU**: CUDA launch, строки, файловый ввод-вывод, инициализация и отчёты требуют host. Отсутствие CPU tensor fallback не является обещанием sparse speedup или максимальной GPU utilization. Native CUDA kernels для небольшого MLP консервативны, синхронизируют attention dispatch и могут иметь launch overhead.

Принуждение:

1. `runtime.device = "cuda_strict"`, `gpu_layers = -1`; `auto`/частичный offload запрещены.
2. CMake включает CUDA backend и native `.cu`, запрещает capture/replay (`GGML_CUDA_GRAPHS=OFF`), flash attention OFF. Отсутствующий Toolkit не переключает сборку на CPU.
3. Проверяется одна **видимая** discrete NVIDIA GPU; logical device 0. При нескольких физических картах выберите одну через `CUDA_VISIBLE_DEVICES`.
4. Все model tensor buffer overrides указывают реальную CUDA VRAM, включая обычно оставляемые upstream на CPU token embeddings. Managed/unified-memory oversubscription запрещена.
5. Pinned `ggml-cuda.cu` распознаёт маркированный ContextLab custom op. Сторонний произвольный `GGML_OP_CUSTOM` не становится «поддержанным CUDA» автоматически.
6. **Перед исполнением графа**, после allocation/scheduling, audit проверяет backend каждого вычислительного узла. Если обнаружен CPU/UNASSIGNED/не-CUDA backend, graph возвращает failure **до первого split compute**. VIEW/RESHAPE/TRANSPOSE/PERMUTE/NONE — только metadata, они исключены.
7. CUDA kernel / allocation errors не вызывают повтор на CPU. Предыдущие durable checkpoints сохраняются. Внешний kill/ошибку драйвера нельзя гарантированно превратить в graceful pause.
8. NVML обязателен: карта выбирается по **CUDA UUID**, не по ненадёжному физическому index после `CUDA_VISIBLE_DEVICES`.

`audited_compute_nodes` — число проверенных назначений узлов, **не** выдуманная доля GPU utilization. Реальный успех подтверждается только возвратом decode и acceptance checks.

`Including CPU backend` в build log не означает CPU fallback: pinned llama.cpp сохраняет этот backend для host buffers/reference checks и отрицательного scheduler test. В strict run его арифметические nodes всё равно отклоняются до compute; одного названия build target недостаточно для утверждения, где исполнился граф.

Callbacks pinned integration process-global: несколько Runtime нельзя вызывать параллельно из разных threads. Штатный CLI исполняет модели последовательно, web operations сериализованы engine mutex, а batch/chat одного output защищены межпроцессным file lock. Не запускайте независимые GPU workers в разных output одновременно ради ускорения: VRAM guard board-wide, а не общий планировщик GPU.

## 3. Драйвер и Toolkit — разные вещи

Пользовательская карта сообщила RTX 4070 Laptop / 8188 MiB и работающий драйвер; `nvcc` отсутствовал в PATH. Поле CUDA UMD / CUDA Version из `nvidia-smi` говорит о возможностях драйвера, **не** об установленном компиляторе. Драйвер не надо переустанавливать ради toolkit.

Сначала проверьте, не установлен ли compiler вне PATH:

```bash
command -v nvcc
ls /opt/cuda/bin/nvcc /usr/local/cuda/bin/nvcc 2>/dev/null
cat /etc/os-release
```

Launcher сам ищет `/opt/cuda/bin/nvcc` и `/usr/local/cuda/bin/nvcc`, только если в PATH compiler не найден.

### Arch Linux / совместимый pacman

```bash
sudo pacman -S --needed cuda base-devel cmake ninja curl zlib
export PATH=/opt/cuda/bin:$PATH
nvcc --version
```

Или `./run.sh setup-cuda`: та же явная установка через `pacman` с обычным sudo prompt; **драйвер не ставится**. Для давно не обновлявшегося Arch сначала выполните своё обычное полное обновление системы. Не делайте частичный `pacman -Sy` upgrade. Скрипт не запускает полный системный upgrade без команды пользователя.

### Debian/Ubuntu/другая система

Установите **toolkit-only** пакет из настроенного официального NVIDIA repository, а не driver meta-package. Нужны `nvcc`, development headers, cudart и cuBLAS, совместимый C++ compiler, CMake ≥3.24, curl, zlib headers. Имена пакетов и поддерживаемые версии compiler зависят от distribution/repository; launcher не угадывает их и не заменяет работающий драйвер.

Ссылки: [ArchWiki CUDA](https://wiki.archlinux.org/title/GPGPU#CUDA), [NVIDIA Linux installation guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/), [host compiler support](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/#host-compiler-support-policy).

### Неверный host compiler / свежая glibc

- `unsupported GNU version`: установите **параллельно** поддерживаемый g++ и передайте путь, например `CTX_CUDA_HOST_COMPILER=/path/to/supported/g++ ./run.sh build`. Не заменяйте системный compiler глобально и не используйте `--allow-unsupported-compiler` как доказательство корректности.
- `sinpi/cospi exception specification` при старом Toolkit и новой glibc: это конфликт SDK/system headers, не ошибка модели. При локальной compile-проверке Toolkit **12.9.86 + glibc 2.41** дал именно эту ошибку; Toolkit **13.0.88** с тем же GCC 14.2 скомпилировал native CUDA unit без правки NVIDIA headers. Не патчите CUDA/system headers вслепую.
- Не смешивайте `nvcc` одной версии с headers/libs другой. `CUDAToolkit_ROOT` / `CUDA_HOME` / PATH должны указывать на одну установку.
- После смены toolkit/compiler удалите только `~/.cache/contextlab/build-cuda-strict-v2` или используйте новый `CTX_CACHE_DIR`; модели/HH удалять не нужно.

## 4. RTX 4070: порядок запуска

Распакуйте **новый** архив в отдельную папку. Не продолжайте CPU-run в старом output. Модели и `.part` остаются в `~/.cache/contextlab/models`, HH в `.../data` — их можно повторно использовать без изменения путей; SHA-256 проверяется снова.

```bash
cd contextlab_cpp
nvcc --version
nvidia-smi

# RTX 4070 (в том числе Laptop) — compute capability 8.9.
export CTX_CUDA_ARCHITECTURES=89
# Если видна только одна NVIDIA GPU, это необязательно:
export CUDA_VISIBLE_DEVICES=0

./run.sh build
./run.sh test                  # reference/unit checks, НЕ реальная GPU-приёмка
./run.sh cuda-check            # numerical CUDA kernels + backward/Adam + replay
./run.sh preflight             # real GGUF tests: Smol 135M И Qwen 0.5B
./run.sh smoke                 # вся маленькая 21-mode training/eval matrix

# Только после успешной приёмки:
./run.sh night
# После безопасной остановки:
./run.sh night --resume
```

Для одиночного Qwen: `./run.sh qwen-night` и `./run.sh qwen-night --resume`. `./run.sh ui --port 8080` использует тот же strict JSON и `results/cuda-night`; веб-запуск не включает CPU fallback. CPU может быть занят компиляцией/обслуживанием, даже когда все model tensor kernels — GPU.

Default build architecture 89 предназначена для данной карты. Для другой NVIDIA GPU задайте действительный architecture до сборки; неверный arch даёт `no kernel image`/preflight failure, **не CPU retry**. Первый build компилирует полный pinned llama.cpp и может быть долгим. `CTX_BUILD_JOBS=1` бережёт RAM/температуру; увеличивайте только осознанно.

## 5. Какие файлы прислать при ошибке

- Вывод команды, error и exit code, `nvcc --version`, `nvidia-smi`, `cat /etc/os-release`.
- `results/cuda-check.json`.
- `results/cuda-preflight/cuda-math.json`, `acceptance.json`, `<model-id>/integration.json`, `<model-id>/cuda-preflight.json`.
- `results/cuda-smoke/manifest.json`, `events.jsonl`, `<model-id>/cuda-preflight.json`, `gate_*.training.json`.

`cuda-check` сравнивает gate logits и **все** parameter gradients с CPU mathematical oracle, BT steps, Adam resume, policy aggregation, normalization и sampling. Отдельный отрицательный тест реально создаёт CPU ADD graph и требует, чтобы output остался untouched после отказа scheduler — это не просто проверка строки `gpu_layers`.

`preflight` дополнительно проверяет real model forward, изменение logits маской, all-one identity, Q/K gradient, seeded replay, no-future-leak при одинаковой форме, actual KV deletion/position remap/physical packing/RoPE/decode, anchors и BT learning на real features. Приёмка не означает качество gate или human usefulness.

## 6. VRAM, температура и продолжение

8 GB — целевой объём, **не измеренный здесь** пик нового GPU-пути. Две маленькие модели исполняются последовательно. Профиль сохраняет context=768 / batch=32; dense attention не делает модель sparse. Если VRAM не хватает, код откажет/приостановится, не выгрузит слои на CPU. Изменение context/batch — новый scientific config и новый output.

NVML thresholds: GPU 82→72°C, CPU 95→85°C при наличии CPU sensor; VRAM used limit 7168 MiB, free minimum 512 MiB. Проверка между операциями, не аппаратный safety interlock. Компиляция находится вне native guard. Не отключайте охлаждение и не увеличивайте температурные пределы ради завершения серии.

New output: `results/cuda-night`. Fingerprint включает source/config/build (compiler flags/numerical ggml options) и GPU UUID/driver/runtime. Interactive trained gates тоже требуют совпадения execution identity; legacy/CPU checkpoint не разрешён даже при том же GGUF. Embedding caches разделены по numerical identity. Старые CPU checkpoints **не** переименовываются и не редактируются для bypass. Native optimizer state сохраняется в host JSON с payload hash / `.previous`; после обновления driver/runtime может потребоваться новый output, чтобы не смешивать разные backend conditions. Полная GPU pause/SIGTERM/resume equivalence должна быть отдельно подтверждена на GPU — старое CPU-доказательство этого не устанавливает.

`CTX_CPU_REFERENCE=1` существует для явных математических/CPU-регрессионных проверок разработчика. Чтобы исполнять модель в таком режиме, нужен **отдельный** явно CPU-reference JSON; ни один из пяти штатных профилей таким не является.
