# Историческая CPU-проверка v0.1 — НЕ CUDA acceptance

Это сохранённый отчёт предыдущей поставки. Его код/config fingerprints относятся к v0.1. Числа ниже **не доказывают** работоспособность новой CUDA-ветки. GPU-прогоны здесь не выполнялись. Текущий статус: [VALIDATION.md](VALIDATION.md).

# Фактически выполненная проверка этой поставки

Это **инженерная CPU-валидация**, не результат большого обучения и не доказательство роста human usefulness. Все числа ниже получены запуском сохранённого C++ кода на настоящих GGUF, а не подставлены из старого проекта или статей.

## Среда и артефакты

Linux x86_64, 2 CPU, около 1.9 GiB RAM, без swap и GPU. Сборка g++ 14.2.0, CMake 3.31.6, `-O2`, compilation jobs=1; runtime threads=2. Полная информация и SHA-256 executable — `validation/legacy-cpu-v0.1/build_environment.json`. Пакеты браузера нужны только для нашей UI-проверки, не для использования стенда.

Зафиксированы:

- llama.cpp `63412d8737b3efa30748dd79ceb2c93487e19f2b`;
- SmolLM2-135M-Instruct Q4_K_M, 105454432 bytes, SHA-256 `2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d`;
- Qwen2.5-0.5B-Instruct Q4_K_M, 491400032 bytes, SHA-256 `74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db`;
- helpful-base HH train/test с проверкой полных SHA-256, revision указан в configs и prepared manifests.

Даты в machine-generated журналах — показания часов sandbox, не отдельное утверждение о календарной дате исследования.

## 1. Сборка и 91 C++ unit check — PASS

`./run.sh test` действительно прошёл установку/проверку зависимостей, configure, compilation и CTest. Внутренний executable выполнил **91 проверку**, включая:

- SHA-256: пустой ввод, abc, миллион байтов; streaming file hash;
- atomic JSON / fsync, repair только недописанного JSONL tail, отказ игнорировать внутреннюю порчу;
- single-writer lock;
- stable sigmoid/softplus, counter RNG, bootstrap, UTF-8 sanitization;
- Adam descent и точное восстановление optimizer;
- **finite differences всех параметров GateNet**, включая LN affine, первый/второй Linear и bias;
- BT-head learning и запрет считать tiny validation валидированной моделью оценки;
- checkpoint payload hashes, fallback `.previous`, отказ смешивать fingerprints;
- инвариант canonical source fingerprint при разном порядке создания файлов;
- user-only anchors, source byte spans, независимые dog/cat relations, updates, retraction, гипотетические/цитируемые/отрицательные фразы, русский текст, capacity, idempotence;
- все 21 mode и пять α; явный отказ от неподдерживаемых ST/learned pooling/KL;
- HH parser и проверка одинакового prompt в паре;
- lexical scoring и отдельная проверка «обнуление отрицательного score может повысить attention».

Логи: `validation/legacy-cpu-v0.1/logs/unit.txt`, `validation/legacy-cpu-v0.1/logs/build-launcher.txt`.

## 2. Две реальные LLM × 13 integration checks — PASS

| Проверка | 135M Q4 | 0.5B Q4 |
|---|---:|---:|
| Успешных checks | 13 / 13 | 13 / 13 |
| Max изменение logits при настоящей нулевой gate-маске | 16.6555 | 15.3011 |
| All-one mask совпала с full baseline | Да | Да |
| Fixed-shape seeded stochastic replay совпал | Да | Да |
| Изменение будущих 16 tokens: max diff на предыдущей позиции | 0.0 | 0.0 |
| Настоящее occupied-cell deletion, ID remap, contiguous positions | Да | Да |
| **Физически packed KV cells** после state round-trip | Да | Да |
| Decode после удаления / RoPE shift / compaction | Да | Да |
| Источники / исправление / query-conditioned vector retrieval | Да | Да |
| BT-head учится на настоящих hidden vectors | Да | Да |
| Peak RSS executable, MiB | 173.25 | 602.73 |

Это проверки функционального пути, а не доказательство точной ошибки RoPE до любого размера/числа удалений. Полные traces и assertions:

- `validation/legacy-cpu-v0.1/integration-smol/integration.json`;
- `validation/legacy-cpu-v0.1/integration-qwen/integration.json`;
- логи соответствующих команд в `validation/legacy-cpu-v0.1/logs/`.

### Не скрытый численный результат

Stochastic logits для batched prefill и one-token-at-a-time prefill **не совпали**: max difference 0.6552 для SmolLM2 и 0.8572 для Qwen. Эта разница не заменена ослабленным assertion, выдаваемым за битовую эквивалентность. Она сохранена как отдельная `numeric_diagnostics`. Причинность проверяется другим корректным тестом: одинаковый execution shape, меняются только будущие токены. Seeded replay подтверждён только для того же backend/shape.

## 3. Полная native smoke matrix — PASS

Фактически исполнена команда:

```bash
./run.sh smoke --out validation/legacy-cpu-v0.1/native-smoke
```

- **21 / 21 режим**, включая все α=.10/.25/.50/.75/.90, оба train recipe и anchors;
- **147 / 147 уникальных evaluation rows**: 6 memory diagnostics + 1 HH × 21 режима × 1 seed;
- **10 / 10 checkpoint обученных gate**, по 2 шага;
- на каждом из **20 / 20 обновлений** gradient привёл к ненулевому изменению весов;
- исходная BT стадия: 8 train / 4 validation / 2 eval пары; reward правильно помечен **unvalidated**;
- 2 gate training prompts, sequential rollouts, реальные local model outputs;
- первый полный C++ run занял примерно **377 s** в этой среде, с уже скачанными assets и собранным backend; это **не прогноз длительности night**;
- peak RSS полного smoke около **160.54 MiB** для процесса; это не системная память и не оценка GPU.

Результаты: `validation/legacy-cpu-v0.1/native-smoke/`; машинная проверка cardinality/updates — `validation/legacy-cpu-v0.1/smoke_audit.json`. Run fingerprint:

`ff1daee6aefe6a911cd615459bd4b74a48a84761c342bad41809437a098828ab`

### Smoke не подтвердил соблюдение бюджетов

Например, последняя **измеренная train m_all** proposed-native после двух шагов:

| target α | measured m_all |
|---:|---:|
| .10 | .10127 |
| .25 | .10478 |
| .50 | .50401 |
| .75 | .99493 |
| .90 | .99997 |

Нельзя заменить эти значения α и заявить «удерживается ровно заданный бюджет». Двух шагов и tiny reward недостаточно для обучения хорошей политики; annealing/thresholding могут приводить к collapse. В больших экспериментах сравнивайте фактические плотности, защищённую долю и независимые оценки качества. Ни superiority learned gate, ни прирост полезности anchors этим smoke не доказаны.

## 4. Checkpoint / SIGTERM / resume — PASS

В отдельном output с теми же данными и конфигурацией:

1. Остановить после первого gate update через `--stop-after-gate-updates 1`: **exit 2**, status paused, сохранён step=1.
2. Продолжить; после следующего сохранённого шага послать настоящий **SIGTERM**: **exit 2**, status paused.
3. Снова продолжить без scheduling-флага: **exit 0**.
4. Сравнить с непрерывным полным smoke: у **всех 10 gate** совпали weights, Adam first/second moments/step и все training metrics.
5. Более строго: **все 10 финальных checkpoint-файлов совпали по полным SHA-256, byte-for-byte**.
6. Повторный `run --resume` на уже завершённой матрице: **147 → 147**, тот же hash `results.jsonl`, ни одного дубля.
7. Изменить config и попытаться продолжить в тот же output: **exit 1** с fingerprint mismatch; смешанные результаты не созданы.

Аудит: `validation/legacy-cpu-v0.1/resume_equivalence.json`; логи: `validation/legacy-cpu-v0.1/resume-proof/`. Дублирующие большие checkpoint-файлы proof-run в поставке не нужны: сохранены полные hashes и основной native-smoke checkpoint set. Полный hash результатов до/после idempotent resume:

`dc94e86e430f27b6f0d793478eed4f6e0177790a0cd4e0c97cfbf3ad035a808a`

Пример самостоятельного повторения без копирования кэшей:

```bash
./run.sh train --config configs/smoke.json --out results/resume-test --stop-after-gate-updates 1
# Ожидаемо exit 2.
./run.sh train --config configs/smoke.json --out results/resume-test --resume
```

## 5. Resource guards и UI — PASS

- Принудительно исчерпанный time budget: exit 2 / paused.
- Принудительно слишком маленький RSS budget: exit 2 / paused.
- HTTP UI, 21 mode, CSRF guard, реальный ответ через API, исправленная user source с `Rex`, token cap ≤256: passed.
- UI обнаруживает CLI-worker по межпроцессному file lock и отказывает в параллельном chat compute в том же workspace.
- Настоящий Chromium: frontend → local C++ inference, active/superseded sources, 21-result report table, вкладки; нет JavaScript errors и horizontal overflow при 1440 и 390 px.

Доказательства: `validation/legacy-cpu-v0.1/resource_guards.json`, `ui_api.json`, `ui_concurrency.json`, `ui_browser.json`, desktop/mobile screenshots. Ни fake typing, ни заранее заготовленный ответ в UI не используются.

**Не проверено на железе:** CUDA build, RTX4070/другая GPU, actual NVML thermal cooldown, GPU memory threshold, длительная восьмичасовая нагрузка. Датчики отсутствующей GPU — `null`, а не успешный GPU acceptance.

Своя local-only запись `{id,path,local:true}` без URL / expected SHA также проверена: `prepare` с `CTX_OFFLINE=1` завершился 0, GGUF действительно загружен, его hash записан. Доказательство: `validation/legacy-cpu-v0.1/local_file_loading.json`.

Все 5 поставляемых config profiles проходят native `plan`: `validation/legacy-cpu-v0.1/config_profiles.json`.

## 6. Исходные материалы не изменены — PASS

Проверены **210 / 210 файлов v1.1**, а также SHA-256 PPTX / PDF / Markdown презентации и protected ZIP. Изменений нет. Аудит: `validation/legacy-cpu-v0.1/protected_artifacts.json`.

В частности, текущий PPTX по-прежнему:

`4dc77cce91436dc35fa346c435b53b3e3e05c20ef501ff92924a0fb5f7d1060a`

## Что остаётся сделать владельцу проекта

Большой `night` на выбранном hardware; независимая проверка reward proxy; больший не подогнанный под грамматику memory benchmark; реальные слепые human ratings. Если нужен именно **исходный LoRA/ST estimator**, это отдельная задача переноса/backprop backend: он не считается реализованным в данном frozen-GGUF рецепте. Презентацию обновлять только после отдельной команды, по фактически выполненному профилю и этим ограничениям.
