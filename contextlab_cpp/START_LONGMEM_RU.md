# LongMemEval: новая общая память, C++ / strict CUDA

**Текущий пользовательский LongMemEval-запуск на паузе; получены 276/2000 ответов и 138/1000 snapshots, 69 полных QA.** [Результаты и границы аудита](../observed_results/longmem-b26536e3d9dd/README.md). Ниже — руководство frozen general-evidence реализации; конфиги, scientific C++/CUDA source, locks и launcher при обновлении репозитория не менялись. Reference-проверки и vocabulary-only workload относятся к приёмке кода. Полученный пользовательский экспорт не является новым независимым GPU-аудитом и не содержит полного run payload. Прежний малый anchors-тест хранится отдельно.

В repo-раскладке можно запускать корневой `./run.sh`, либо перейти в `contextlab_cpp/`. Указанное ниже имя старого standalone ZIP относится к первоначальной source-поставке; её неизменённое руководство сохранено в `docs/archive/START_LONGMEM_release_v1.md`. Текущая commit-поставка описана в `../docs/REPO_UPDATE_RU.md`.

## 1. Что сравниваем

**Qwen2.5-0.5B-Instruct Q4_K_M → память → та же Qwen** против **Qwen alone**. Никакого обучения, Smol в новой матрице, внешних API или более крупного answerer. В процессе находится один Runtime; извлечение и ответы выполняются последовательно.

| История | Baseline | Архитектура |
|---|---|---|
| `oracle_short` | Qwen + ограниченный transcript | Qwen extraction → deterministic memory/retrieval → Qwen |
| `long` | Qwen + rolling transcript window | Та же архитектура, извлечение из всей истории S |

Short — **только gold evidence-сессии из той же S-записи**. Это oracle-вариант, а не случайная короткая беседа. Long использует полную S на уровне приложения; **ни один метод не подаёт всю S в единственный Qwen prompt**. Извлекатель не получает вопрос, gold-answer, `has_answer` или evidence IDs. Oracle-фильтрация — явно обозначенное исключение для построения short; retrieval не использует эти labels.

## 2. Масштаб уже измерен — без model forward

Pinned cleaned LongMemEval S: **500 QA / 495 evidence-session groups**, 50 dev / 450 test, 30 abstention-вопросов. Corpus SHA и модель проверены независимо.

| Подсчёт | Значение |
|---|---:|
| Source-turn occurrences / oracle turns | 246 750 / 10 960 |
| Уникальные role/text turns | 189 522 |
| Chunk occurrences / уникальные extraction inputs | 296 311 / **226 707** |
| Уникальные extraction prompt tokens | **103 318 095** |
| Answer rows: 4 × 500 | **2 000** |
| Полная S: Qwen prompt min / median / max | 115 224 / 123 343 / 127 517 |
| Oracle-short: median / max Qwen prompt | 6 761 / 25 433 |
| Oracle-short помещается в cap | 484 / 500; test: **436 / 450** |

**Восемь часов — compute budget одного запуска, не обещание завершить 500 QA за ночь.** Даже smoke содержит полные S-истории. Для скорости нужен CUDA-пилот на вашей карте. Выходной верхний предел 58 036 992 extraction tokens — математический cap, не ожидаемая длина ответов.

`validation/longmem-v1/workload.json.gz` содержит lossless per-question Qwen counts; `WORKLOAD_RU.md` — читаемый итог. Повторить подсчёт можно `./run.sh longmem-size`: vocabulary/template/tokenization only, без `llama_context`, decode, embed или обучения.

## 3. Установить в новую папку

Полный **source-only** пакет `contextlab_longmem_cpp.zip` не содержит весов, downloaded corpus, старых checkpoints или научных результатов. Он содержит собственные C++/CUDA исходники всех веток, три web-интерфейса, configs, headers/locks/patches и доказательства доступных проверок. Большие зависимости скачиваются и проверяются по SHA.

```bash
unzip contextlab_longmem_cpp.zip
cd contextlab_longmem_cpp
chmod +x run.sh                 # обычно executable bit уже сохранён
./run.sh help
```

Не распаковывать поверх `project/`, работающего старого дерева или старых `results/`. В этой поставке **`./run.sh` без аргументов запускает `longmem`**. Исторические `night`, `anchors` и их UI остаются отдельными явными командами; их старые README описывают прежние поставки. По умолчанию новый output — `results/cuda-longmem`, сборка — отдельная `build-cuda-longmem-v1`.

Нужны работающий NVIDIA-драйвер **и CUDA Toolkit / nvcc**, совместимый host compiler, CMake ≥3.24, C++17 и zlib. `run.sh` проверяет/устанавливает обычные build dependencies, при необходимости bootstrap CMake; самовольно драйвер не заменяет. Opt-in Toolkit setup на Arch: `./run.sh setup-cuda`. Для RTX 4070 по умолчанию `CTX_CUDA_ARCHITECTURES=89`, один job сборки; детали — `docs/CUDA.md`.

Можно повторно использовать уже скачанные модель/данные через `CTX_MODEL_DIR`, `CTX_DATA_DIR`, `CTX_CACHE_DIR`. Проверка SHA сохраняется. Для pinned llama tar из предыдущего пакета:

```bash
export CTX_LLAMA_ARCHIVE=/полный/путь/vendor/llama.cpp-63412d8.tar.gz
```

Вес Qwen — 491 400 032 B; S — 277 383 467 B; llama tar — 38 558 581 B. Сборка и большой набор raw outputs / snapshots / однофайловый экспорт потребуют **дополнительных гигабайтов**; это не полный disk budget. На компьютере с неизвестным объёмом RAM нельзя заранее гарантировать отсутствие OOM. Не запускайте параллельные измерительные серии на той же карте.

## 4. Рекомендуемый запуск

```bash
./run.sh longmem-plan
./run.sh longmem-doctor           # discovery / NVML, не model acceptance

# Короткая аппаратная проба в ОТДЕЛЬНОЙ smoke-папке:
# preflight + 10 полностью сохранённых выходов; ожидаемый exit 2.
./run.sh longmem-smoke --stop-after-items 10
# При желании закончить 4 dev QA / 16 answer rows (это не 16 extraction calls):
./run.sh longmem-smoke --resume

# Основная неизменённая 500-QA конфигурация:
./run.sh longmem-pilot            # 100 новых durable outputs; ожидаемый exit 2
./run.sh longmem --resume         # следующая compute-сессия до 8 часов
# Повторять --resume, пока requested stage не станет complete.
```

При уже существующем main output пилот тоже запускается с `--resume`. Main и smoke имеют разные fingerprints и папки. Greedy seed 17 один; одинаковые greedy-повторы не объявляются независимыми seeds. У main по умолчанию `split=all`, `case_limit=0`: это **все 500**, не скрытая подвыборка. Изменённый config/source/build/GPU identity требует новой выходной папки.

Можно разделить работу:

```bash
./run.sh longmem --stage extract
./run.sh longmem --stage answer --resume
```

`all` работает по одному QA: полный source-only extraction/cache, два снимка памяти, четыре ответа, затем следующий QA. Так ответы появляются раньше завершения всего extraction-корпуса. `answer` требует уже готовые snapshots для всех выбранных QA; тайно правилами/пустой памятью ничего не заменяется.

### Интерфейс

```bash
./run.sh longmem-ui --port 8082
```

Открыть `http://localhost:8082` на том же компьютере. Есть all / pilot / prepare / extract / answer, resume, пауза, counters, последние RSS/VRAM/температуры, журнал, отчёт, сборка и скачивание файла результатов. Worker один на output; CLI/UI lock предотвращает одновременную запись. UI может показать план без GPU, но **forward worker без CUDA откажется**, не переключится на CPU. API использует per-process CSRF token; это не полноценная аутентификация для публичного Интернета. По умолчанию bind `0.0.0.0`; для чисто локального доступа добавьте `--host 127.0.0.1`.

## 5. Что прислать обратно

**Один файл: `results/cuda-longmem/RESULTS_FOR_ASSISTANT.md`.** Он создаётся автоматически после завершения, обработанной ошибки и безопасной паузы. Сначала читаемое резюме, далее lossless gzip/base64 JSONL payload. Размер может быть большим: внутри frozen выбранные истории, raw outputs, prompts, stores, answers, source hashes, model/dataset pins, CUDA audits, events и метрики.

Веса, исходный downloaded JSON-файл как отдельный дубликат, regenerable embedding vectors и дубликат HTML не вкладываются. Выбранные преобразованные истории, labels и embedding audit inventory сохраняются. Checksums доказывают согласованность, не подлинность запуска. Bundle содержит тексты публичных диалогов: перед публикацией repo/gist проверьте приватность и downstream data terms; отправка ассистенту и публичная публикация — разные действия.

Если процесс был убит `SIGKILL`, питание пропало или не хватило диска, финализация не гарантирована. Сохранённые атомарные outputs остаются. После освобождения ресурсов:

```bash
./run.sh longmem --resume
# либо, когда worker остановлен:
./run.sh longmem-bundle --out results/cuda-longmem
```

CPU-only импорт/проверка файла не повторяют инференс:

```bash
./run.sh longmem-unpack --bundle RESULTS_FOR_ASSISTANT.md --out EMPTY_DIRECTORY
./run.sh longmem-report --out EMPTY_DIRECTORY
```

Формат описан в `docs/LONGMEM_METHODS.md`. Native SHA sidecar — дополнительная проверка скачивания; для пересылки достаточно самого Markdown: checksum сжатого payload встроен внутрь.

## 6. Пауза, ресурсы и ограничения оценки

- `SIGINT` / `SIGTERM`, deadline / thermal / memory guard → durable prior outputs, status `paused`, exit **2**, затем CPU report/bundle. `--stop-after-items N` останавливается **после** записи нового выхода модели; counts — не число фактов и не число QA. Ошибка → exit **1**; inspect manifest/log, без удаления checkpoints.
- Один Qwen Runtime, full offload including embeddings; CUDA0 scheduler audit запрещает CPU tensor fallback. CPU strings/tokenization/I/O/controller/аналитика разрешены; CPU attention/модельное обучение не подставляются.
- GPU: 82→72 °C, CPU: 95→85 °C, cooldown ≤900 s; NVML обязателен. VRAM max 7168 MiB, free ≥512 MiB. Это операционные пороги, не сертификация безопасных температур. Compute budget начинается после data/model download; CPU reporting/export идут после освобождения Runtime и могут занять дополнительное время.
- Shared answer ceiling **16 384 Qwen tokens**; runtime context 20 480. Baseline — recent transcript до cap; memory — до 2 048 токенов quoted facts и до 12 288 recent tokens с тем же общим потолком. Это равный верхний ceiling, **не равная фактическая длина prompt**. Overflow и source retention записываются явно.
- Local normalized English EM / multiset token-F1, lexical refusal и evidence-source hits — **не official GPT-4o-judged LongMemEval accuracy** и не semantic entailment. Primary test: complete четыре клетки + oracle-short fits; 2 000-draw bootstrap по evidence-session groups, 10 000 paired sign flips, Holm для short/long/interaction F1. Shared filler всё ещё ограничивает независимость.
- Гипотеза «память мешает short, помогает long» не считается подтверждённой заранее. Ошибки JSON, пропущенные факты, stale updates, eviction и отрицательные результаты не скрываются.

## 7. Что проверено здесь

Историческая приёмка source-релиза (без нового model forward при упаковке repo): reference C++ build; CTest **3/3** (111 legacy + 75 anchors + **210 new checks**, включая множество UTF-8 chunks); живой native UI **15/15** HTTP/control checks; реальная подготовка frozen S-случаев, prepare/resume, lossless export/import и воспроизведение отчёта; полный vocabulary-only workload. Синтетические положительные audit fixtures в unit-тестах — **не измерения GPU**. Независимые actual LongMemEval CUDA build/model acceptance, полный target pause/resume и semantic-quality audit здесь **не выполнены**. Позже полученный paused CSV-export анализируется отдельно в `../observed_results/longmem-b26536e3d9dd/`.

Предыдущий отдельный результат: `observed_results/anchors-ce93ce38d947/RESULTS_RU.md`, 200 проверенных payloads / 168 recorded CUDA audits. Он не является новой LongMemEval серией. Текущая презентация поставляется отдельно; в неё уже включены и новые предварительные выводы LongMemEval.
