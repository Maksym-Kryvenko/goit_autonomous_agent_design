# Plan-and-Execute агент для планування подорожей

## 1. Опис проєкту

Агент на LangGraph з архітектурою **Plan-and-Execute**: спочатку складає план із кількох кроків, потім виконує його крок за кроком і після кожного кроку вирішує, чи продовжити, змінити план або завершити. Розширює ReAct-агента з ДЗ №1 (ті самі travel-tools) і додає:

- **Persistence** — стан зберігається в SQLite (`SqliteSaver`) після кожного вузла; виконання можна зупинити (навіть Ctrl+C) і продовжити в новому процесі за `thread_id`; різні `thread_id` — незалежні сесії з власною пам'яттю розмови.
- **Agentic RAG** — база знань ChromaDB із внутрішніми правилами туристичної агенції; агент сам вирішує, коли звертатися до неї, а коли — до інших tools.
- **Human-in-the-Loop** — перед бронюванням (незворотна дія) граф зупиняється через `interrupt()` і чекає рішення людини: approve / reject / edit.

LLM: Anthropic `claude-haiku-5-5` через `langchain-anthropic`.

## 2. Архітектура

```
START → planner ──→ executor ──┬──────────────────────────→ replanner ─┬─ continue / replan ─→ executor
           │                   ├─ ризиковий tool ─→ human_approval ─┘ └─ finish ─────────────→ END
           │                   └─ спрацював захист ─→ stop → END
           └─ задача неможлива ─→ END
```

Маршрутизація зроблена через **`Command` API** (`Command(goto=..., update=...)`), а не через `add_conditional_edges`: кожен вузол сам повертає наступний вузол разом з оновленням стану. Можливі переходи оголошені в типі результату (`-> Command[Literal["replanner", "human_approval", "stop"]]`), тому граф їх знає і правильно малює. Статичні ребра лише `START → planner` і `stop → END`.

| Вузол | Що робить |
|-------|-----------|
| `planner` | `with_structured_output(Plan)` → `goal` + `steps`. Отримує історію розмови й перетворює уточнення на кшталт «And in Warsaw?» на самодостатню ціль. Якщо задачу не виконати наявними tools — одразу завершує з поясненням. |
| `executor` | Виконує **один** крок плану: LLM з прив'язаними tools вибирає виклики, безпечні tools виконуються одразу (`ToolNode`, паралельно). Якщо серед викликів є ризиковий — передає їх у `human_approval`. |
| `human_approval` | Для кожного ризикового виклику — `interrupt()` з деталями дії; виконує лише підтверджені (або відредаговані) виклики, відхилені перетворює на повідомлення «Rejected by the user… NOT executed». |
| `replanner` | `with_structured_output(RePlan)` → `action`: `continue` / `replan` (нові `updated_steps`) / `finish`. На `finish` у тій самій відповіді пише фінальну відповідь (`final_answer`, `confidence`, `sources`) — окремого виклику LLM для форматування немає. |
| `stop` | Захисні механізми спрацювали: причина зупинки + часткові результати tools. |

**Structured outputs** (`src/schemas.py`):

- `Plan(goal, steps, possible)`;
- `RePlan(action, updated_steps, reasoning, final_answer, confidence, sources)` — аналог `ReplanDecision` зі специфікації; поля відповіді пласкі, бо вкладену модель Haiku іноді повертала рядком.

**State** (`PlanExecState`, Pydantic): `messages`, `plan`, `current_step_num`, `results`, `completed`, `goal`, а також службові `run_id`, `step_count`, `replan_count`, `trajectory_step`, `elapsed_seconds`, `stop_reason`, `response`.

**Пам'ять розмови.** Фінальні відповіді позначаються `AIMessage(name="final_answer")`. Planner і replanner отримують запитання користувача та фінальні відповіді попередніх запусків у цьому `thread_id` як справжні повідомлення (а не текст у промпті), обрізані до 2000 токенів через `trim_messages`. Внутрішні кроки (виклики tools, результати) в історію не потрапляють.

**Захисні механізми** (`src/safety.py`): `max_steps` = 10 кроків executor, `timeout` = 60 с **активного** часу агента, `LoopDetector` — той самий tool з тими самими аргументами 3 рази поспіль. Активний час рахує обгортка логера (сума тривалостей вузлів), тож ні перезапуск процесу, ні очікування рішення людини не зараховуються в тайм-аут.

**Логування:** кожен вузол пишеться в `data/trajectory.jsonl`; номер кроку зберігається в стані, тому після відновлення нумерація продовжується.

### Tools

| Tool | Призначення | Джерело | Ризиковий |
|------|-------------|---------|-----------|
| `search_web` | Публічна актуальна інформація: пам'ятки, події, візи | Tavily API | — |
| `get_weather` | Прогноз: мін./макс. температура, опади та їх тип, хмарність, вітер (до 15 днів) | Open-Meteo API | — |
| `find_flights` | Пошук рейсів за IATA-кодами | mock | — |
| `find_appartments` | Пошук житла за датами та бюджетом | mock | — |
| `search_knowledge` | Внутрішні правила агенції (RAG) | ChromaDB | — |
| `book_flight` | Бронювання та оплата рейсу | mock | **так** |
| `book_appartment` | Бронювання та оплата житла | mock | **так** |

Кожен tool має Pydantic v2 схему з `Field(description=...)` і валідаторами (дати, IATA-коди, ціни, ім'я та прізвище як у паспорті тощо).

## 3. Persistence: checkpointer і відновлення

- `SqliteSaver` на файлі `agent_state/agent_state.db` (не `:memory:`), граф компілюється з `checkpointer=saver`; checkpoint зберігається після кожного вузла.
- `invoke_agent()` для `thread_id` розрізняє три випадки:
  1. **новий** thread — старт із запиту;
  2. **незавершений** (`get_state(config).next` не порожній: процес упав, Ctrl+C або `--pause-after-step`) — продовження через `invoke(None)` з місця зупинки; якщо thread чекає рішення людини — `invoke(Command(resume=decision))`;
  3. **завершений** — новий запит у тій самій сесії (з пам'яттю попередніх відповідей).
- `--pause-after-step` використовує `interrupt_after=["executor"]`, щоб детерміновано зупинитися після першого кроку; `--show-state` друкує збережений стан (план, виконані кроки, результати, наступний вузол) без запуску.
- `agent_state.db` не зберігається в git і передається окремо.

## 4. База знань (Agentic RAG)

`data/knowledge.json` — 10 документів «довідника туристичної агенції» англійською (модель ембедингів ChromaDB за замовчуванням, `all-MiniLM-L6-v2`, англомовна): політика скасування житла, правила зміни/скасування квитків партнерських авіакомпаній, норми багажу, способи оплати й валюти, процес бронювання (кожне бронювання потребує підтвердження клієнта), документи, страхування, програма лояльності, стандарти житла, підтримка. Документи узгоджені з mock-даними tools (авіакомпанії Demo Air і Mock Airlines, валюти EUR/USD/UAH/PLN).

**Чому саме такі дані.** Базу знань свідомо відокремлено від `search_web` за принципом «чия це інформація»: у базі — **внутрішні** правила агенції, яких немає в інтернеті; у вебі — **публічна** інформація (пам'ятки, події, візи). Якби в базі були, наприклад, пам'ятки Львова, обидва tools підходили б до одного запиту, і вибір LLM був би випадковим. Описи tools посилаються один на одного: `search_knowledge` — «authoritative for the agency's own rules… do not use for public information», `search_web` — «do not use for the agency's own policies: use search_knowledge».

**Реалізація** (`src/rag.py`): `chromadb.PersistentClient(path="chroma_db")`, колекція створюється ліниво при першому пошуку (під `threading.Lock`, бо `ToolNode` може викликати кілька пошуків паралельно), документи завантажуються через `upsert` за `id`, видалені з JSON документи видаляються з колекції. `search_knowledge(query)` повертає топ-3 документи (id, назва, категорія, текст) у JSON.

## 5. Ризиковий tool і HITL flow

Ризикові tools — `book_flight` і `book_appartment`: бронюють і списують кошти (незворотна дія). Їхні описи вимагають викликати їх лише за явного прохання користувача, з повним ім'ям і точною пропозицією з `find_*`.

1. `executor` отримує від LLM виклик `book_*` і, не виконуючи його, передає відповідь LLM у `human_approval` (зберігається в checkpoint).
2. `human_approval` для кожного ризикового виклику викликає `interrupt({"tool", "args", "message", "options"})` — граф зупиняється, стан збережено.
3. Людина відповідає `Command(resume=...)`, рішення валідується моделлю `HumanDecision`:
   - `{"action": "approve"}` — tool виконується, результат позначається «Approved by the user»;
   - `{"action": "reject", "reason": "..."}` — tool **не** виконується, створюється `ToolMessage(status="error")` «Rejected by the user: … NOT executed»; replanner не повторює відхилену дію і пояснює користувачу, що бронювання не відбулося;
   - `{"action": "edit", "args": {...}}` — змінені аргументи перевіряються схемою tool, і tool виконується з ними; результат позначається як зміна, зроблена людиною свідомо.
   - Нечітка відповідь або невалідні зміни → безпечна поведінка: **reject**.

Чому окремий вузол: після `resume` LangGraph перезапускає **весь** вузол з `interrupt()`. Якби `interrupt()` був в executor, LLM викликалася б знову і могла б повернути інший виклик — людина підтвердила б не те, що бачила. `human_approval` бере виклики зі збереженого стану, тож вони ті самі.

## 6. Інструкція запуску

Потрібні Python 3.12+ та [uv](https://docs.astral.sh/uv/). Усі команди — з кореня репозиторію.

```bash
uv sync
cp .env.example .env        # вказати ANTHROPIC_API_KEY і TAVILY_API_KEY
uv run pytest tests         # unit-тести (без LLM; перший запуск завантажує модель ембедингів ~80 MB)
```

Один запит (в інтерактивному режимі запитує approve / reject / edit для бронювань):

```bash
uv run python main.py "What is the weather tomorrow in Lviv?"
uv run python main.py --thread-id my-session "Find flights from WAW to BCN on 2027-01-13 and book the one with luggage included for John Smith."
```

| Прапорець | Призначення |
|-----------|-------------|
| `--thread-id ID` | Сесія: продовжити розмову або відновити незавершене виконання |
| `--pause-after-step` | Зупинитися після першого виконаного кроку (стан збережено) |
| `--show-state` | Показати збережений стан `--thread-id` і вийти |
| `--max-steps N`, `--timeout S` | Захисні ліміти |

Усі демо-сценарії (результати дописуються в `data/demo_results.jsonl`):

```bash
uv run python demo.py all            # або окремо: plan rag hitl threads restart
```

## 7. Результати демонстрації

Фінальний прогін `uv run python demo.py all` (run tag `1214-222549`, 14 сценаріїв, усі ✅). Статус `success` — агент використав очікувані tools, не використав заборонені й не був зупинений захисними механізмами; для HITL — бронювання відбулося рівно тоді, коли людина його дозволила.

### Завдання 1. Plan-and-Execute

| ID | Запит | Складність | Кроків | Replan | Tools | Час |
|----|-------|------------|--------|--------|-------|-----|
| P1 | Погода у Львові завтра | simple | 2 | 0 | `get_weather` | 7,3 с |
| P2 | Порівняти погоду у Варшаві та Римі | medium | 2 | 0 | `get_weather` × 2 | 7,0 с |
| P3 | Поїздка Варшава → Барселона: рейси, житло ≤ 100 EUR, правила багажу | complex | 4 | 0 | `find_flights`, `find_appartments`, `search_knowledge` × 2 | 15,9 с |
| P4 | Погода у Львові через 40 днів | edge case | 1 | 0 | `get_weather` | 5,2 с |

Приклад плану (P2): `1. get_weather Warsaw → 2. get_weather Rome → 3. порівняти температури → 4. відповісти користувачу`. Кроки 3–4 не потребують tools, тому replanner завершив роботу (`finish`) одразу після двох викликів погоди — не виконуючи залишок плану, бо ціль уже досягнута.

**Replanning** у фінальному прогоні не знадобився, але спрацьовував у попередніх прогонах, коли крок завершувався помилкою:

- P3: `search_knowledge` повернув помилку (паралельна ініціалізація ChromaDB — див. нижче), replanner замінив залишок плану: «повторити пошук правил багажу; якщо база недоступна — `search_web`, з позначкою неперевірених даних».
- H3 (до виправлення): replanner вирішив, що бронювання на «Jane Smith» — помилка, бо не знав, що ім'я змінила людина, і додав крок попередити користувача.

### Завдання 2. Persistence

**Відновлення після перезапуску** (сценарій `restart`, три окремі процеси):

```
$ uv run python main.py --thread-id demo-restart-… --pause-after-step "Compare the weather tomorrow in Warsaw and Rome. Which city is warmer?"
Plan (1/4 steps done):
  x 1. Get the weather forecast for Warsaw on 2026-12-15 using get_weather …
    2. Get the weather forecast for Rome on 2026-12-15 using get_weather …
Results so far:
  - step 1: get_weather: {"location":"Warsaw","temperature_min":-3.0,"temperature_max":2.3,…}
Next node: ['replanner']
Paused. Resume with: uv run python main.py --thread-id demo-restart-…

$ uv run python main.py --thread-id demo-restart-…            # новий процес
Resuming an unfinished run from the saved state:
Plan (1/4 steps done) …
Rome is warmer tomorrow (Tuesday, 2026-12-15). …
```

Крок 1 (Варшава) не виконувався повторно: новий процес почав із `replanner`, де зупинився попередній. Те саме працює для Ctrl+C посеред виконання (перевірено вручну): `main.py` друкує команду для відновлення, а наступний запуск з тим самим `--thread-id` продовжує зі збереженого checkpoint. Під час розробки це спрацювало й на справжньому падінні: процес упав у `replanner` через помилку парсингу, і після виправлення коду той самий thread завершився з місця падіння.

**Незалежність thread_id** (сценарій `threads`): у thread A — «погода завтра у Львові», у thread B — «погода завтра в Римі», потім у thread A — «And what about the day after tomorrow?». Агент сформулював ціль «weather forecast for **Lviv** on the day after tomorrow, Wednesday 2026-12-16» — тобто бачив лише історію thread A, а не B:

```
thread A: questions = ['What is the weather tomorrow in Lviv?', 'And what about the day after tomorrow?']
thread B: questions = ['What is the weather tomorrow in Rome?']
```

### Завдання 3. Agentic RAG

| ID | Запит | Очікувано | Заборонено | Фактично |
|----|-------|-----------|------------|----------|
| R1 | Повернення коштів при скасуванні житла за 2 дні | `search_knowledge` | `search_web` | `search_knowledge` ✅ |
| R2 | Скільки багажу включено в квиток Demo Air | `search_knowledge` | `search_web` | `search_knowledge` ✅ |
| R3 | Що обов'язково подивитися у Львові | `search_web` | `search_knowledge` | `search_web` × 2 ✅ |
| R4 | Погода завтра в Барселоні | `get_weather` | `search_knowledge`, `search_web` | `get_weather` ✅ |
| R5 | Житло у Львові ≤ 80 EUR + умови скасування | `find_appartments` + `search_knowledge` | `search_web` | `find_appartments`, `search_knowledge` ✅ |

Агент сам обирає джерело: внутрішні правила — з бази знань, публічна інформація — з вебу, дані й дії — зі спеціалізованих tools; у змішаному запиті (R5) — комбінує в межах одного плану. Planner вже на етапі плану пише, яким tool виконувати крок (наприклад, «Find out from the agency's internal knowledge base whether…»).

### Завдання 4. HITL

Запит: «Find flights from WAW to BCN on 2027-01-13 and book the one with luggage included for John Smith.» Граф зупиняється перед бронюванням:

```
Approve the irreversible action?
Tool: book_flight
  passenger_name: John Smith
  origin: WAW
  destination: BCN
  datetime_origin: 2027-01-13T15:10
  company: Demo Air
  price: 90.0
  currency: EUR
```

| ID | Рішення людини | Запитів на підтвердження | Результат |
|----|----------------|--------------------------|-----------|
| H1 | `approve` | 1 | Заброньовано `FL-82038724` на John Smith ✅ |
| H2 | `reject` («too expensive for me») | 1 | Tool **не** виконано; відповідь: «No booking was made for John Smith…» + знайдені варіанти ✅ |
| H3 | `edit` (`passenger_name: Jane Smith`) | 1 | Заброньовано `FL-ADCB273A` на Jane Smith; агент пояснив, що ім'я змінив користувач ✅ |

`tests/test_hitl.py` перевіряє ці сценарії без LLM, а також: невалідні правки й нечіткі відповіді трактуються як reject; безпечний tool у тому самому кроці виконується без підтвердження; час очікування людини не враховується в тайм-аут.

## 8. Аналіз результатів

**Plan-and-Execute vs ReAct.** Для простих запитів (P1, R2, R4) Plan-and-Execute повільніший за ReAct з ДЗ №1 (4–7 с проти 3 с): спершу окремий виклик planner, потім executor і replanner на кожен крок. Виграш — на складних запитах: план явний і видимий заздалегідь (P3 — чотири кроки з різними tools), а replanner адаптує його, коли крок не вдався, замість того щоб модель «на льоту» забула частину задачі. Replanner також завершує раніше, коли залишок плану не потрібен (P2: 2 виконані кроки з 4).

**Кількість кроків і час** залежать від кількості залежних дій: 1–2 кроки для довідкових запитів, 4 — для поїздки та бронювання. Найдовше — пошук у вебі (R3, 13 с: два пошуки й об'ємні результати) та комбіновані запити (15–16 с). Кожен крок — це два виклики LLM (executor + replanner), тому час росте приблизно лінійно з кількістю кроків.

**Обмеження:**

- квитки, житло й бронювання — mock-дані;
- прогноз погоди — лише на 15 днів (P4: агент чесно повідомляє, що прогноз недоступний);
- `confidence` виставляє сама модель, це не точна метрика;
- для довідкових запитів Plan-and-Execute надлишковий (planner + replanner на один tool call);
- тайм-аут перевіряється між кроками й не перериває вже запущений виклик LLM;
- `LoopDetector` ловить лише однакові виклики поспіль.

## 9. Структура файлів

- `main.py` — CLI: один запит, відновлення, підтвердження ризикових дій
- `demo.py` — демо-сценарії ДЗ №2
- `src/agent.py` — граф, `SqliteSaver`, `invoke_agent()`, `describe_thread()`
- `src/nodes.py` — planner, executor, human_approval, replanner, stop
- `src/hitl.py` — ризикові tools, `interrupt()`, обробка рішень
- `src/rag.py` — ChromaDB і `search_knowledge`
- `src/tools.py` — інші tools
- `src/schemas.py` — Pydantic-схеми
- `src/safety.py`, `src/logger.py` — захисні механізми й логування
- `data/knowledge.json` — документи бази знань
- `tests/` — unit-тести (схеми, tools, RAG, HITL)
- генеруються, не в git: `agent_state/agent_state.db`, `chroma_db/`, `data/*.jsonl`
