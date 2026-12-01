# ZIP для обновления llama-dynamic-context

## Назначение

Это **commit-ready overlay**, который распаковывается непосредственно в корень существующего `vifirsanova/llama-dynamic-context`. Внутри ZIP нет лишнего верхнего каталога.

База сверена по публичному `master`: **`43f1bda72c60349a3458fa0af1bac05762cec7b3`**, tree `8e5adfbbd153b3cc55959ce872006bb8cb8ff986`.

Включены актуальные **C++/CUDA исходники**, headers, CMake, runtime/config/model/dataset locks, patches, три web UI, тесты и выбранная историческая reference-validation. Полученные результаты двух серий сохранены в отдельных fingerprint-каталогах с provenance и SHA. **Презентация исключена по выбору пользователя.**

## Что меняется

Из существующих tracked-файлов указанной базы изменяются только:

1. `README.md` — актуальная навигация, strict-CUDA запуск, paused LongMemEval и принятые предварительные выводы.
2. `.gitignore` — сохранены прежние правила, добавлены scoped exclusions для native build/cache/assets/runtime outputs.

Добавляются `.gitattributes`, `run.sh`, `contextlab_cpp/`, `observed_results/`, `docs/`, `tools/`, `REPO_UPDATE_MANIFEST.json` и `REPO_UPDATE_SHA256SUMS.txt`.

`.gitattributes` сохраняет байты новых исходников/экспортов без автоматической CRLF-нормализации. Whitespace-проверки отключены только для frozen evidence, архивных документов, двух неизменённых third-party лицензий и двух исторических test logs. Их CRLF/пустые строки/пробелы сохранены ради точных SHA; текущие runtime/utility исходники проверяются обычно. Старые пути fork source вне overlay не получают новых attributes.

**Не меняются** старые корневые `CMakeLists.txt`, `src/`, `ggml/`, `include/`, `examples/`, `logs/`, `models/`, лицензия форка или ветка `reverse-attention-test`. Новые эксперименты используют отдельный pinned runtime внутри native build, а не собираются поверх старого fork source. Удалений из базового репозитория нет.

Прежние README/.gitignore форка сохранены побайтно в `docs/archive/`. Все 105 payloads последней source-поставки native-кода сохранены: научные `.cpp/.cu/.hpp`, config, patches, CMake, launcher и locks не изменены. У двух документов обновлён текущий статус, их исходные версии находятся в `contextlab_cpp/docs/archive/`. Старые source manifests остаются историческими снимками, новый manifest описывает текущую поставку.

## Применить и закоммитить

Сначала сохраните собственные изменения; не распаковывайте поверх грязного рабочего дерева или активного экспериментального output. Команды ниже выполняются **на вашем компьютере**:

```bash
cd /path/to/llama-dynamic-context
git status --short                  # ожидается пустой вывод
git rev-parse HEAD                  # сравнить с 43f1bda72c60349a3458fa0af1bac05762cec7b3
git switch -c update/contextlab-longmem

# Абсолютный путь к полученному архиву:
unzip /path/to/llama-dynamic-context_repo_update.zip -d .
chmod +x run.sh contextlab_cpp/run.sh tools/*.sh

# Только проверки файлов и CPU-постпроцессор, модель не запускается:
./run.sh verify-repo-update --with-observed
./run.sh help

git status --short
git diff -- README.md .gitignore

git add -- README.md .gitignore .gitattributes run.sh contextlab_cpp observed_results docs tools \
  REPO_UPDATE_MANIFEST.json REPO_UPDATE_SHA256SUMS.txt
git diff --cached --check
git diff --cached --stat
git commit -m "Add native CUDA memory experiments and preliminary LongMemEval results"
```

Пакет не делает commit/push автоматически и не требует подключённого аккаунта. Публикация ветки — отдельное ваше действие. Если HEAD отличается, выбрана другая ветка или эти новые пути уже существуют, сначала сравните изменения вручную. Не используйте `git reset --hard`, удаление существующего дерева или принудительный push ради установки архива.

## Запуск после commit

```bash
./run.sh help
./run.sh longmem-plan                  # требуется CUDA toolchain; без forward
./run.sh longmem-ui --port 8082
# Осознанный основной запуск на своей карте:
./run.sh longmem-pilot
./run.sh longmem --resume
```

Один `./run.sh` **действительно запускает основной LongMemEval**; не используйте его как безобидную проверку установки. Runtime outputs лежат в `contextlab_cpp/results/`; опубликованные `observed_results/` неизменяемы для runner. Присланный paused CSV-export не является resume bundle. Не копируйте в него checkpoints/manifest другого запуска и не редактируйте fingerprints для обхода проверок.

Документация обновления не меняет набор файлов `source_identity()` LongMemEval. Тем не менее compiler/build/GPU/config/assets проверяются самим runner: если идентичность не совпадает, нужен отдельный output, а не принудительное продолжение старого результата.

## Проверки пакета

- Распаковка в чистый checkout указанного commit; проверка набора новых/изменённых путей и отсутствия удалений/изменений старого fork source.
- SHA всех payloads и исходных экспортов; сохранность source identity, конфигов, launcher и сторонних dependency locks.
- `bash -n`, запуск help, executable modes, отсутствие build/cache/весов/toolkit/полного корпуса/private credentials.
- C++17-пересчёт 276 EM/F1, complete quartets, coverage/prompt-чисел, агрегатов, четырёх архивных совпадений и 14 review-текстов по включённым курируемым gold/witnesses.
- Записанные прежние 3/3 CTest и 15/15 UI HTTP checks приложены как исторические reference-проверки; при упаковке они не выдаются за новый GPU-прогон.

Новый инструмент не повторяет bootstrap/Monte Carlo CIs/p-values, не скачивает полный S, не аудирует недополученные stores/raw/prompts и не сертифицирует GPU. Новых neural inference, обучения, API judge или resume не выполнялось.

## Что не коммитить

Не добавляйте GGUF, скачанный 277-MB S, CUDA toolkit, upstream source tar, build/cache, действующие runtime outputs и checkpoint/resume-каталоги. Старый `project/`/Transformers v1.1 и крупные исторические дистрибутивы в overlay не включены и не заменяются. Старые CPU-checkpoints не смешиваются с CUDA. Презентация и переносимые исходники слайдов остаются отдельной поставкой.

`REPO_UPDATE_SHA256SUMS.txt` описывает доставленный снимок. После намеренных изменений кода/документов его проверка закономерно перестанет совпадать; не изменяйте экспериментальные fingerprints для маскировки правок.
