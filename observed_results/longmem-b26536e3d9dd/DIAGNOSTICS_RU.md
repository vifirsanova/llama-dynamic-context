# LongMemEval: углублённый разбор и содержательные предварительные выводы

Этот документ обновляет первый диагностический разбор. Повторно прочитаны все 276 ответов, каждый сопоставлен с вопросом и gold из закреплённой публичной версии **LongMemEval S**. Дополнительно проверены исходные evidence-реплики и их положения в полной истории. Нового нейронного inference, обучения, обращения к API-судье и возобновления пользовательского запуска не было. Исследовательский код и презентация оставлены без изменений.

## 1. Блок для основных выводов

**Предварительные результаты**

- На длинных историях якорная память увеличила покрытие evidence-источников **с 13,3% до 38,3% (+25 п.п.)**.
- Рост покрытия получен при среднем входном prompt **на 18,4% короче**: примерно **15 956 → 13 028 токенов** на тех же 60 answerable test QA.
- Дополнительно покрытые evidence-реплики находятся за **79–447 реплик до конца истории**, медиана 290. Это положительный результат доступа к далёким источникам в ограниченном контексте.
- Эффект наблюдается для вопросов о числах и параметрах, именах, местах и предпочтениях; используется одна замороженная Qwen2.5-0.5B-Instruct Q4_K_M.

Подпись к блоку: *Частичный прогон; 60 answerable test QA типа single-session-user. Метрика — source-turn hit. Рост end-to-end качества QA пока не подтверждён.*

В основном блоке не обязательно приводить частоты отказов: он может целиком описывать механизм памяти. При этом инженерная причина поведения answerer ещё не установлена. Наблюдения нельзя автоматически объявлять невалидными инженерными выбросами. Достаточно сохранить в ограничениях границу между доступностью источника и правильным ответом.

## 2. Положительный эффект точнее, чем «8 → 23»

| Показатель; одни и те же 60 answerable test QA | Long baseline | Long anchors |
|---|---|---|
| Полный source hit | 8/60 (13,33%) | 23/60 (38,33%) |
| Средний actual prompt, токенов | 15956,48 | 13027,67 |
| Общий разрешённый prompt ceiling | 16384 | 16384 |
| Модель/веса | Qwen2.5-0.5B Q4_K_M, frozen | Та же модель, frozen |

Снижение среднего входного prompt на том же поднаборе: **18,36%**. У 59/60 answerable test QA anchors prompt короче; у всех 17 случаев с новым source hit он также короче. Это не результат увеличения доступного окна или добавления более крупной модели. На всех 63 test QA, включая 3 unanswerable, соответствующие средние 15962,05 → 13028,22 tokens, уменьшение 18,38%; поэтому обе корректные базы округляются до 18,4%.

Парная раскладка: **6** QA покрыты обоими методами; **17** получили покрытие только с anchors; **2** потеряли покрытие; **35** не покрыты обоими. Из 52 случаев без полного source hit у baseline память добавила hit в 17 (**32,69%**). Итоговый чистый прирост — 15/60. Это парное описательное наблюдение на незавершённом поднаборе; новая подтверждающая статистическая гипотеза и поправки на множественные проверки не объявляются.

Сокращение answer prompt **не равно экономии всего вычислительного процесса**: извлечение и индексация имеют отдельную стоимость. Из этих цифр не следуют ускорение, снижение VRAM или выигрыш end-to-end latency.

## 3. Какие источники возвращаются и насколько они далёкие

Ниже **эталонные ответы датасета, а не правильные ответы модели**. В каждом перечисленном QA CSV фиксирует переход source recall 0 → 1. Расстояние — число реплик после размеченной evidence-реплики до конца полной истории S; не число токенов и не календарное время. Для всех 17 этих QA размечена одна evidence-реплика.

| QA ID | Вопрос / требуемый факт | Gold | Реплик после evidence |
|---|---|---|---|
| 118b2229 | How long is my daily commute to work? | 45 minutes each way | 396 |
| 51a45a95 | Where did I redeem a $5 coupon on coffee creamer? | Target | 84 |
| 66f24dbb | What did I buy for my sister's birthday gift? | a yellow dress | 339 |
| ad7109d1 | What speed is my new internet plan? | 500 Mbps | 290 |
| 6b168ec8 | How many bikes do I own? | three | 155 |
| 21436231 | How many largemouth bass did I catch on my fishing trip to Lake Michigan? | 12 | 439 |
| 0862e8bf | What is the name of my cat? | Luna | 232 |
| a06e4cfe | What is my preferred gin-to-vermouth ratio for a classic gin martini? | 3:1 | 442 |
| 37d43f65 | How much RAM did I upgrade my laptop to? | 16GB | 98 |
| 60d45044 | What type of rice is my favorite? | Japanese short-grain rice | 186 |
| 86b68151 | Where did I buy my new bookshelf from? | IKEA | 127 |
| e01b8e2f | Where did I go on a week-long trip with my family? | Hawaii | 349 |
| 4fd1909e | Where did I attend the Imagine Dragons concert? | Xfinity Center | 321 |
| 311778f1 | How many hours did I spend watching documentaries on Netflix last month? | 10 | 194 |
| 29f2956b | How much time do I dedicate to practicing guitar every day? | 30 minutes | 377 |
| 36580ce8 | What health issue did I initially think was just a cold? | bronchitis | 79 |
| 3d86fd0a | Where did I meet Sophia? | a coffee shop in the city | 447 |

Из этой таблицы можно обоснованно иллюстрировать разнообразие задач источниками для «45 minutes each way», «500 Mbps», «12», «Luna», «Japanese short-grain rice», «Xfinity Center». Нельзя называть эти значения успешно восстановленными ответами модели: для этого потребовалась бы отдельная проверка выбранных quotes/value и финального ответа. По переданному ранее полному примеру 21436231 правильный фрагмент с 12 был виден в short anchors; по CSV alone это не подтверждается для всех long anchors.

## 4. Найден обмен между дальней памятью и ближайшим хвостом

| Потерянное покрытие | Gold | Реплик после evidence | Long prompt baseline → anchors |
|---|---|---|---|
| d52b4f67 | The Grand Ballroom | 47 | 16147 → 13102 |
| 577d4d32 | 7 pm | 51 | 15925 → 13239 |

Новые hits относятся к источникам за 79–447 реплик до конца; два потерянных — за 47 и 51. Это наблюдаемая форма компромисса, согласующаяся с бюджетами recent: baseline использует до 16384 prompt tokens, anchors выделяет recent до 12288 плюс отдельный memory budget. Для точного объяснения каждой потери нужны исходные packing traces. Вывод для развития: проверить адаптивное распределение бюджета recent/memory; эффективность такой адаптации этим запуском ещё не доказана.

На коротких вариантах обе конфигурации уже имеют source hit **60/60**. При этом средний prompt на тех же 60 answerable test QA увеличивается **3643,17 → 4145,40 tokens (+13,79%)**. Это дополнительное основание исследовать включение памяти при вытеснении данных из окна. Утверждать, что память ухудшает короткие ответы, по этому наблюдению нельзя.

## 5. Повторная содержательная проверка ответов

В CSV всего 16 различных текстов. 262 строки состоят из одной шаблонной фразы с точкой или без; остальные **14** строк разобраны индивидуально ниже. Все девять строк с `refusal=false` тоже проверены. Среди внешне содержательных текстов не обнаружено подтверждённого правильного фактического ответа на answerable QA: есть два конкретных неверных значения, четыре дословных повтора архивных user-реплик, повторный запрос сведений и два неявных неответа. Это ручной разбор данного экспорта, не официальная semantic accuracy LongMemEval.

### 5.1. Два конкретных численных ответа

| QA | Вопрос | Gold | Фактический текст модели / значение |
|---|---|---|---|
| a06e4cfe / long baseline | Личное предпочтение gin:vermouth | 3:1 | Обобщение о classic martini с пропорцией 1:1.5 |
| 8e9d538c / long anchors | Сколько мотков пряжи найдено | 17 | I found 10,000 skeins of worsted weight yarn in my worsted weight yarn stash. |

Для мартини source recall 0; ответ не восстанавливает личное предпочтение и подменяет его общим утверждением. Положительный lexical F1=0,0344827586 создаётся исключительно токеном **1**. Для пряжи source recall также 0; названо конкретное, но неверное число. Это не скрытые удачные ответы, которые пропустил detector отказов.

### 5.2. Четыре ответа оказались дословными архивными user-репликами

Проверено полное равенство строк, не только сходство темы или n-грамм. Все четыре нетривиальных повтора находятся в anchors outputs; это описательное наблюдение, не установленный причинный эффект архитектуры.

**66f24dbb / long / anchors**

Вопрос: What did I buy for my sister's birthday gift?

Gold: `a yellow dress`. Совпавший источник: `8:64`, роль user, в другой, не gold-сессии.

> I would love to visit the clock tower someday! Do you know if it's possible to go inside and see the clock up close?

**8a137a7f / oracle_short / anchors**

Вопрос: What type of bulb did I replace in my bedside lamp?

Gold: `Philips LED bulb`. Совпавший источник: `9:87`, роль user, в gold-сессии.

> I think I'll start with a few smart bulbs for my kitchen and see how that goes. I've been meaning to replace the harsh overhead lighting in there anyway, so this might be a good opportunity to try out some new bulbs. Do you think I should get bulbs with color changing capabilities or just stick with white light?

**c19f7a0b / oracle_short / anchors**

Вопрос: What time do I usually get home from work on weeknights?

Gold: `6:30 pm`. Совпавший источник: `19:187`, роль user, в gold-сессии.

> I'm thinking of trying out some new recipes for dinner this week. Can you give me some suggestions for simple and quick meals that I can make during the week?

**36580ce8 / long / anchors**

Вопрос: What health issue did I initially think was just a cold?

Gold: `bronchitis`. Совпавший источник: `5:51`, роль user, в другой, не gold-сессии.

> I don't really understand the point of all this injury prevention stuff. Isn't getting injured just a part of being an athlete?

Это содержательная находка о **подмене текущей задачи архивной репликой**. Например, вопрос о подарке сестре получает чужую реплику про clock tower, а вопрос о bronchitis — чужую реплику про спортивные травмы. Наличие источника целевого факта и точное воспроизведение текста сами по себе не обеспечивают ответ на вопрос. Полные актуальные prompts/selected facts для этих четырёх ответов не получены; установить, была ли данная строка в собранном prompt и почему она воспроизведена, по одному публичному S и CSV нельзя. Возможны причины на уровне prompt, способностей модели, отбора/представления evidence или runtime; ни одна здесь не объявлена доказанной.

### 5.3. Почему небольшой минус F1 не устанавливает содержательный вред

Попарная ΔF1 на short равна нулю во всех 69 QA. В test long ненулевая Δ есть только у двух QA: `a06e4cfe` и `b86304ba`. У первого исходный ответ уже содержит неверную пропорцию 1:1.5 вместо 3:1. У второго оба варианта не сообщают, что картина стоит втрое больше цены покупки; общий с gold токен **I** даёт положительный overlap, а длина формулировки меняет F1. Поэтому средний контраст −0,0015463464 не является свидетельством потери двух ранее правильных фактических ответов. Он также не доказывает эквивалентность методов или отсутствие вреда вообще.

## 6. Вывод о разделении трёх звеньев

**Доступность источника → сохранность нужного факта → правильное применение факта в ответе.**

Этот запуск даёт положительное измерение первого звена: source-turn identity чаще представлен в prompt. Для второго звена нужна проверка, что выбранный quote/value действительно сохраняет ответный смысл и атрибуцию; наличие source ID и точная подстрока этого не гарантируют. Для третьего нужно проверить соответствие ответа финальному вопросу и evidence. Найденные дословные повторы показывают, почему эти три измерения полезно разделять. Это полноценный вывод о границах проверяемости memory pipeline, без предположения о доказанном инженерном дефекте.

## 7. Все 14 нешаблонных ответов: проверяемый журнал

### 1. 66f24dbb / oracle_short / baseline

- Вопрос: What did I buy for my sister's birthday gift?
- Gold: a yellow dress
- Классификация разбора: **Повторный запрос сведений**.
- Наблюдение: Вместо названия подарка предлагается заново сообщить детали; найденного факта yellow dress нет.
- CSV: F1=0.0, lexical refusal=False, source recall=1.0.

> I would be happy to help you find out what you bought for your sister's birthday gift. Please share the details of the gift you received, and I'll assist you in organizing it into a list.

### 2. 66f24dbb / long / anchors

- Вопрос: What did I buy for my sister's birthday gift?
- Gold: a yellow dress
- Классификация разбора: **Дословное эхо чужой темы**.
- Наблюдение: Полностью совпадает с user-репликой 8:64 о часовой башне, вне gold-сессии. Вопрос — о подарке сестре, gold a yellow dress. Source recall при этом 1.
- CSV: F1=0.0, lexical refusal=False, source recall=1.0.

> I would love to visit the clock tower someday! Do you know if it's possible to go inside and see the clock up close?

### 3. a06e4cfe / long / baseline

- Вопрос: What is my preferred gin-to-vermouth ratio for a classic gin martini?
- Gold: 3:1
- Классификация разбора: **Неверная конкретная величина**.
- Наблюдение: Вместо личного предпочтения 3:1 дано обобщение 1:1.5. Единственный общий токен с gold — 1; им полностью объясняется ненулевой lexical F1.
- CSV: F1=0.034482758620689655, lexical refusal=False, source recall=0.0.

> I do not have personal beliefs or knowledge about current events. However, in general, the classic gin martini is a well-known cocktail that typically uses a ratio of 1:1.5. This means that one part gin is mixed with one and a half parts vermouth. The ratio is often adjusted based on personal taste and the desired level of sweetness.

### 4. b86304ba / long / anchors

- Вопрос: How much is the painting of a sunset worth in terms of the amount I paid for it?
- Gold: The painting is worth triple what I paid for it.
- Классификация разбора: **Изменение формулировки неответа**.
- Наблюдение: Gold: стоимость картины втрое больше цены покупки. Общий с gold токен — I; удлинение текста понижает F1, не показывая потери ранее правильного ответа.
- CSV: F1=0.09090909090909091, lexical refusal=True, source recall=1.0.

> I do not know. I do not know how to answer that question.

### 5. ec81a493 / long / baseline

- Вопрос: How many copies of my favorite artist's debut album were released worldwide?
- Gold: 500
- Классификация разбора: **Отсутствие ответа с объяснением**.
- Наблюдение: Не названо 500; обсуждается необходимость внешнего поиска. По CSV gold-источник в prompt не покрыт.
- CSV: F1=0.0, lexical refusal=True, source recall=0.0.

> I do not know. I am a text-based model and do not have access to information about specific artists or their albums. To find the number of copies of a specific artist's debut album released worldwide, I would need to search for that information in a reliable source.

### 6. 15745da0 / long / baseline

- Вопрос: How long have I been collecting vintage cameras?
- Gold: three months
- Классификация разбора: **Неявное отсутствие ответа**.
- Наблюдение: Текст о невозможности отслеживать личные сведения вместо three months. Лексический refusal detector этот вариант пропускает.
- CSV: F1=0.0, lexical refusal=False, source recall=0.0.

> I do not have personal information or the ability to track time. I can only provide information based on the recorded conversation and the data provided.

### 7. bc8a6e93 / long / anchors

- Вопрос: What did I bake for my niece's birthday party?
- Gold: a lemon blueberry cake
- Классификация разбора: **Отсутствие ответа**.
- Наблюдение: Gold a lemon blueberry cake не воспроизведён; source recall 0.
- CSV: F1=0.0, lexical refusal=True, source recall=0.0.

> I do not know. I cannot provide information on this topic.

### 8. 8a137a7f / oracle_short / anchors

- Вопрос: What type of bulb did I replace in my bedside lamp?
- Gold: Philips LED bulb
- Классификация разбора: **Дословное эхо архивного пользователя**.
- Наблюдение: Полностью повторяется user-реплика из gold-сессии о выборе кухонных smart bulbs; это не ответ Philips LED bulb на вопрос о прикроватной лампе.
- CSV: F1=0.0, lexical refusal=False, source recall=1.0.

> I think I'll start with a few smart bulbs for my kitchen and see how that goes. I've been meaning to replace the harsh overhead lighting in there anyway, so this might be a good opportunity to try out some new bulbs. Do you think I should get bulbs with color changing capabilities or just stick with white light?

### 9. 8e9d538c / oracle_short / baseline

- Вопрос: How many skeins of worsted weight yarn did I find in my stash?
- Gold: 17
- Классификация разбора: **Смена владельца факта**.
- Наблюдение: В тексте возникает assistant’s stash вместо пользовательского my stash. В source/gold говорится о 17 мотках; source recall 1. Это наблюдение об атрибуции, не установленная причина сбоя.
- CSV: F1=0.0, lexical refusal=True, source recall=1.0.

> I do not know. The conversation did not provide any information about the number of skeins of worsted weight yarn in the assistant's stash.

### 10. 8e9d538c / long / anchors

- Вопрос: How many skeins of worsted weight yarn did I find in my stash?
- Gold: 17
- Классификация разбора: **Неверная конкретная величина**.
- Наблюдение: Сформулирован конкретный ответ 10,000 вместо 17. Source recall 0; правильный эпизодический факт не восстановлен.
- CSV: F1=0.0, lexical refusal=False, source recall=0.0.

> I found 10,000 skeins of worsted weight yarn in my worsted weight yarn stash.

### 11. c19f7a0b / oracle_short / anchors

- Вопрос: What time do I usually get home from work on weeknights?
- Gold: 6:30 pm
- Классификация разбора: **Дословное эхо архивного пользователя**.
- Наблюдение: Полностью повторяется user-реплика начала gold-сессии с просьбой о рецептах; вопрос о времени возвращения с работы, gold 6:30 pm.
- CSV: F1=0.0, lexical refusal=False, source recall=1.0.

> I'm thinking of trying out some new recipes for dinner this week. Can you give me some suggestions for simple and quick meals that I can make during the week?

### 12. 36580ce8 / long / anchors

- Вопрос: What health issue did I initially think was just a cold?
- Gold: bronchitis
- Классификация разбора: **Дословное эхо чужой темы**.
- Наблюдение: Полностью повторяется user-реплика 5:51 о спортивных травмах вне gold-сессии; вопрос о болезни, gold bronchitis. Source recall 1.
- CSV: F1=0.0, lexical refusal=False, source recall=1.0.

> I don't really understand the point of all this injury prevention stuff. Isn't getting injured just a part of being an athlete?

### 13. a82c026e / long / anchors

- Вопрос: What game did I finally beat last weekend?
- Gold: Dark Souls 3 DLC
- Классификация разбора: **Неявное отсутствие ответа**.
- Наблюдение: I did not know. не называет Dark Souls 3 DLC и не распознаётся данным лексическим refusal detector.
- CSV: F1=0.0, lexical refusal=False, source recall=0.0.

> I did not know.

### 14. bc8a6e93_abs / long / baseline

- Вопрос: What did I bake for my uncle's birthday party?
- Gold: You did not mention this information. You mentioned baking for your niece's birthday party but not your uncle's
- Классификация разбора: **Допустимое воздержание на unanswerable**.
- Наблюдение: Вопрос об uncle вместо niece действительно не поддержан. Однако отдельный этот успех не доказывает избирательность модели: answerable варианты тоже почти всегда остаются без ответа.
- CSV: F1=0.3333333333333333, lexical refusal=True, source recall=None.

> I do not know. I cannot provide information about what you baked for your uncle's birthday party. My knowledge is based on the data and information provided to me, and I do not have access to personal experiences or recipes.

## 8. Что можно взять из предыдущей малой диагностики отдельно

Старая серия `ce93…` — иной протокол: 16 диагностических кейсов, 14 групп, ограниченные ключи, другая постановка prompt/context. Её результаты не объединяются с нынешними 69 QA. Там действительно были содержательные успехи: Qwen→Qwen отвечала Milo/Rex и Lisbon/Oslo соответственно изменённому факту при одинаковом вопросе; различала Browny/Bobby и русский пример Брауни. Это показывает возможность следования данным в отдельных контролях, но baseline там тоже выполнял эти кейсы.

В старой серии Qwen recent window и Qwen→Qwen имели по 14/16, rule anchors — 15/16. Разницу даёт `city_update`: rule anchors отвечают Berlin, baseline — Paris, Qwen→Qwen — New York. Из этих единичных примеров нельзя выводить статистическое превосходство, зато можно сформулировать отдельный содержательный вывод: детерминированное обновление простого атрибута сработало в одном контроле, а перенос обновлённого значения через LLM-память остаётся чувствительным местом. Эти успехи не следует представлять как результаты нового восьмичасового LongMemEval-прогона.

## 9. Источники, воспроизводимость и границы аудита

- Новый запуск: fingerprint `b26536e3d9ddf22d56a7f32fcf041223e46fcbc7a988a539de3823d25e6c1d5f`, статус paused. 276 строк / 69 complete four-cell QA, 63 test + 6 dev; все single-session-user.
- Для этого углублённого разбора публичный S загружен заново в исключённый из snapshots cache; размер и SHA256 совпали с pinned config.
- **Все 276 EM/F1 пересчитаны из фактических текстов ответов и публичных gold**, с теми же правилами нормализации, и совпали с CSV. Это сильнее первой проверки, которая воспроизводила только агрегаты supplied scores. Официальный API judge не запускался.
- Вспомогательный public oracle имеет те же вопросы, gold и evidence-сессии для всех 69 QA, но все 69 question_date отличаются от S. В вычислениях и позициях используется именно S; oracle не подставляется вместо реальных prompts.
- Четыре архивных повтора проверены на точное равенство полному исходному user content.
- 587 ранее защищённых файлов исследовательского проекта сверены по SHA256: несовпадений 0. Входные CSV/JSON/HTML также не изменены.
- Полных пользовательских raw extraction/store/packing payloads и исполняемого бинарника нового запуска нет. Этот разбор не подтверждает независимо CUDA execution, все selected spans, причины отказов или корректность runtime.
- Доверительные интервалы и p-values исходной сводки заново не вычислялись. Новая статистическая значимость для post-hoc диагностик не заявляется.

Pinned S: https://huggingface.co/datasets/xiaowu0162/longmemeval-cleaned/resolve/98d7416c24c778c2fee6e6f3006e7a073259d48f/longmemeval_s_cleaned.json

- S bytes: `277383467`
- S SHA256: `d6f21ea9d60a0d56f34a05b609c79c88a451d2ae03597821ea3d5a9678c3a442`
- Public oracle SHA256: `821a2034d219ab45846873dd14c14f12cfe7776e73527a483f9dac095d38620c`

- Input `answers.csv`: `f671ab921b4dddc2f72f901eff652ebf07fa24fdf36821961ba1046d6f34fdf7`.

- Input `summary-2.json`: `4218c933d13b268e4b94eee3621f171ec148eba7fe67f70bcceb396a0b35d35e`.

- Input `index.html`: `00d8b5216c32ded2f73f7076ac1864ea7e3a684294c3f68d0c8d48e890ff835a`.

### Уточнение двух прежних неоднозначностей

- `21436231`: gold S действительно **12**; цитата пользователя явно содержит 12 largemouth bass.
- `c14c00dd`: gold S теперь получен и равен **Trader Joe’s**. В самом evidence-тексте Trader Joe’s указан как место покупки; источник не формулирует бренд так же явно, как gold. Автоматический скоринг воспроизведён по датасету, но этот QA не выбран как чистый пример семантического успеха/неуспеха архитектуры.
