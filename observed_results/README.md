# Реестр полученных результатов

Здесь находятся **опубликованные наблюдения**, а не рабочие runtime output/checkpoint-каталоги. Каждый fingerprint и протокол хранится отдельно.

## 1. Текущая general-evidence серия — LongMemEval

[`longmem-b26536e3d9dd/README.md`](longmem-b26536e3d9dd/README.md) · [`DIAGNOSTICS_RU.md`](longmem-b26536e3d9dd/DIAGNOSTICS_RU.md)

- Статус внешнего запуска: **paused**; 276 ответов / 69 полных QA (63 test + 6 dev), все `single-session-user`.
- Переданные CSV/JSON/HTML сохранены побайтно в `received/`; курируемые gold/evidence и разборы — в `derived/`.
- На 60 answerable test QA source-turn hit **8/60 → 23/60 (+25 п.п.)**, средний answer prompt **−18,4%**. Дальность новых sources: **79–447 реплик**, медиана 290.
- Все 276 EM/F1 сверены с gold pinned public S. Четыре архивных эха и все 14 нетиповых ответов разобраны отдельно.
- Source coverage не означает правильный QA-ответ. Рост конечного качества пока не подтверждён; полного raw/store/packing payload и независимого runtime-аудита нет.

Проверка переданного CSV по включённым курируемым gold без модели/GPU:

```bash
./run.sh check-observed
```

Это офлайн C++-проверка опубликованных файлов; она не скачивает и не сертифицирует полный S или внешний runtime.

## 2. Прежняя 16-case anchors-диагностика

[`anchors-ce93ce38d947/RESULTS_RU.md`](anchors-ce93ce38d947/RESULTS_RU.md)

Получены обе порции: первоначальные manifest/events и затем native summary/CSV/HTML с 40 extraction + 32 store + 128 answer payloads. Проверены 200 SHA-256; parser/store/scorer и записанные 168 CUDA-audits сверены на уровне переданных записей. Это не независимая аппаратная сертификация. Полные байты восьми вложений второй порции сохранены в `source_batch2.zip`; в `batch1/` находится исторический промежуточный разбор.

Метрики этой серии не объединяются с LongMemEval. Сохранены исходные производные CSV/JSON и скрипты прежнего офлайн-аудита; Python-скрипты в её `analysis/` — архивные постпроцессоры, не backend модели или обучения. Актуальный native runner и новый проверяющий инструмент написаны на C++.

## Границы публикации

Новых нейронных запусков, обучения, API judge или возобновления экспериментов при сборке commit-пакета не было. Старые CPU reference / CUDA development validation и исходный Transformers-проект не смешаны с этими сериями. Датасетные тексты и фактические outputs имеют отдельное происхождение: [`DATA_NOTICES_RU.md`](DATA_NOTICES_RU.md).
