# LongMemEval general evidence — b26536e3d9dd

**Внешний запуск на паузе, данные неполные.** Эта папка публикует полученные файлы и отдельно обозначенный офлайн-разбор. Не используйте её как runtime `--out` и не пытайтесь продолжать из неё эксперимент: здесь нет полного payload/checkpoints.

## Состав

- `received/answers.csv`, `received/summary-2.json`, `received/index.html` — побайтные копии присланных файлов с первоначальными именами.
- `DIAGNOSTICS_RU.md` — полный углублённый отчёт: все важные числа, 17 gains / 2 losses, четыре архивных совпадения, все 14 индивидуальных разборов.
- `derived/deep_analysis.json` — курируемые 69 QA/gold/evidence/positions и производные наблюдения; полный S не включён.
- `derived/case_reviews.json` — 14 фактических нетиповых outputs, вопросы, gold и разборы.
- `derived/source_witnesses.json` — четыре полных исходных user-реплики с точными content SHA и признаками gold-session.
- `PROVENANCE.json` — размеры/SHA входов, идентичность датасета и границы аудита.
- `derived/repo_offline_check.json` — C++-проверка CSV/gold/metrics при упаковке этой редакции.

Упоминание в неизменённом `DIAGNOSTICS_RU.md`, что презентация не редактировалась, относится к моменту самого диагностического разбора. Позднее его выводы включены в отдельную финальную презентацию; в этом ZIP презентации нет.

## Поднабор и выводы

Fingerprint: `b26536e3d9ddf22d56a7f32fcf041223e46fcbc7a988a539de3823d25e6c1d5f`.

276 строк = 69 полных short/long × baseline/anchors QA: 63 test + 6 dev. Все `single-session-user`. Из 63 test 60 answerable и 3 abstention; вся текущая выборка содержит 64 answerable и 5 abstention.

На тех же 60 answerable test QA source-turn hit **8/60 → 23/60**, или **13,33% → 38,33% (+25 п.п.)**. Средний actual answer prompt **15956,48 → 13027,67 tokens (−18,355%)**. Прирост: 17 gains / 2 losses / 6 both / 35 neither; 17/52 baseline-missed случаев получили hit. Новые источники — за 79–447 реплик до конца полной истории S, медиана 290. Это расстояния в исходной S, не в фактически упакованном prompt.

Доступность источника, сохранность answer-bearing факта и правильное применение в ответе — разные проверки. Рост end-to-end QA-качества пока не подтверждён. Меньший answer prompt не доказывает меньшую суммарную extraction+answer стоимость, ускорение или экономию VRAM. Адаптивный recent/memory-бюджет — следующий проверяемый вариант, а не уже полученный результат.

## Повторная офлайн-проверка

Из корня репозитория:

```bash
./run.sh verify-repo-update
./run.sh check-observed
```

Вторая команда компилирует небольшой C++17-инструмент обычным `g++` и проверяет 276 EM/F1 по включённым курируемым gold, complete-cell pairing, точные coverage/prompt-числа, агрегаты, четыре архивных совпадения и 14 review-текстов. CUDA, модель, датасетные загрузки, CMake/llama.cpp и Python для неё не нужны. Нового inference нет.

Эта локальная проверка использует уже включённые gold/witnesses; она не повторяет независимое скачивание/хеширование 277-MB S. Полный pinned public S был скачан и сверен при исходном углублённом разборе. Полных raw extraction/store/packing records, бинарника внешнего запуска и независимой GPU-приёмки не получено. CIs/p-values в received summary сохраняются как записано; новый инструмент пересчитывает point estimates, но не повторяет Monte Carlo/bootstrap.
