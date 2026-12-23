# Travel Planner: Plan-and-Execute агент з ReAct-виконавцем

Практичне завдання №1, варіант 1 «Travel Planner». Агент на LangGraph планує подорожі: погода, визначні місця, рейси, житло, конвертація валют, бюджет, маршрут по днях. Розширює агента з ДЗ №2 (Plan-and-Execute, persistence, RAG, HITL).

## 1. Що реалізовано

| Вимога | Реалізація |
|--------|------------|
| Tools з Pydantic v2 | 9 tools, у кожного `BaseModel` з `Field` і `field_validator`; вихід — JSON `{status, data/error}` (розділ 3) |
| ReAct-агент із захисними механізмами | Підграф `agent ↔ tools` + `human_approval` + `stop`: `max_steps=10`, `timeout=120 с`, детекція повторів, JSON-лог траєкторії |
| Plan-and-Execute | `planner → executor → replanner`; executor виконує кожен крок плану ReAct-підграфом |
| Structured outputs | `with_structured_output(Plan)` і `with_structured_output(RePlan)` (`RePlan` — аналог `ReplanDecision`) |
| Checkpointer | `AsyncSqliteSaver` (`agent_state/travel.db`): збереження між запитами, відновлення після перезапуску, `aget_state()` |
| Agentic RAG | ChromaDB, 20 документів; агент сам вирішує, коли звертатися до бази знань |
| HITL | `book_flight`, `book_appartment` → вузол `human_approval` з `interrupt()`: approve / reject / edit (розділ 6) |
| Тести | 141 тест pytest, жоден не викликає справжню LLM |
| Бонуси | async-версія (`ainvoke`, `AsyncSqliteSaver`), візуалізація графа (`get_graph().draw_mermaid()`), порівняння ReAct vs Plan-and-Execute (розділ 10) |

Свідомі відхилення від специфікації:

- **Коментарі в коді англійською**, як і весь код (docstrings, описи tools, повідомлення). Українською — цей README.
- **HITL через `interrupt()` у вузлі, а не `interrupt_before`** — пояснення в розділі 6.
- **Лог траєкторії — `travel_planner/data/trajectory.jsonl`, а не `trajectory.json`** — пояснення в розділі 8.
- **Назви tools** залишено з попередніх ДЗ; відповідність назвам варіанту — у розділі 3.

LLM: Anthropic `claude-haiku-5-5` через `langchain-anthropic`.

## 2. Архітектура

Графи згенеровано через `get_graph(xray=True).draw_mermaid()` (`uv run python travel_planner/graphs.py`).

### Plan-and-Execute (з розгорнутим ReAct-підграфом усередині `executor`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	planner(planner)
	replanner(replanner)
	stop(stop)
	__end__([<p>__end__</p>]):::last
	__start__ --> planner;
	executor\3a__end__ -.-> replanner;
	executor\3a__end__ -.-> stop;
	planner -.-> __end__;
	planner -.-> executor\3a__start__;
	replanner -.-> __end__;
	replanner -.-> executor\3a__start__;
	stop --> __end__;
	subgraph executor
	executor\3a__start__(<p>__start__</p>)
	executor\3aagent(agent)
	executor\3atools(tools)
	executor\3ahuman_approval(human_approval)
	executor\3astop(stop)
	executor\3a__end__(<p>__end__</p>)
	executor\3a__start__ --> executor\3aagent;
	executor\3aagent -.-> executor\3a__end__;
	executor\3aagent -.-> executor\3ahuman_approval;
	executor\3aagent -.-> executor\3astop;
	executor\3aagent -.-> executor\3atools;
	executor\3ahuman_approval -.-> executor\3aagent;
	executor\3atools -.-> executor\3aagent;
	executor\3astop --> executor\3a__end__;
	end
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

### ReAct (той самий граф — і підграф executor, і окремий агент `main.py --react`)

```mermaid
---
config:
  flowchart:
    curve: linear
---
graph TD;
	__start__([<p>__start__</p>]):::first
	agent(agent)
	tools(tools)
	human_approval(human_approval)
	stop(stop)
	__end__([<p>__end__</p>]):::last
	__start__ --> agent;
	agent -.-> __end__;
	agent -.-> human_approval;
	agent -.-> stop;
	agent -.-> tools;
	human_approval -.-> agent;
	tools -.-> agent;
	stop --> __end__;
	classDef default fill:#f2f0ff,line-height:1.2
	classDef first fill-opacity:0
	classDef last fill:#bfb6fc
```

Пунктирні стрілки — переходи через **`Command` API**: кожен вузол повертає `Command(goto=..., update=...)`, а можливі переходи оголошені в типі результату (`-> Command[Literal["tools", "human_approval", "stop", "__end__"]]`), тому граф їх знає і малює. Статичні ребра — лише `START → planner` / `START → agent` і `stop → END`.

### Вузли

| Вузол | Що робить |
|-------|-----------|
| `planner` | `with_structured_output(Plan)` → `goal` + `steps`. Отримує історію розмови й перетворює уточнення («And what about the day after tomorrow?») на самодостатню ціль. Якщо задачу не виконати наявними tools (`possible=False`) — одразу завершує з поясненням. |
| `executor` | Виконує **один** крок плану: запускає ReAct-підграф з промптом «Execute the step: … Previous results: …» і чекає текстову відповідь. Результат кроку (разом з рішеннями людини щодо ризикових дій) додається до `results`. |
| `replanner` | `with_structured_output(RePlan)` → `continue` / `replan` (нові `updated_steps`) / `finish`. На `finish` у тій самій відповіді пише фінальну відповідь (`final_answer`, `confidence`, `sources`). |
| `stop` | Спрацював ліміт плану: причина зупинки + часткові результати. |
| `react.agent` | LLM з прив'язаними tools. Немає викликів tools → відповідь; спрацював захист → `stop`; є ризиковий виклик → `human_approval`; інакше → `tools`. |
| `react.tools` | `ToolNode` виконує виклики (паралельно); невалідні аргументи LLM повертаються як JSON-помилка, і LLM виправляє виклик. |
| `react.human_approval` | `interrupt()` для кожного ризикового виклику, виконує лише підтверджені / відредаговані (розділ 6). |
| `react.stop` | Ліміт ReAct-циклу: невиконані виклики отримують JSON-помилку «Not executed…», відповідь — причина + часткові результати. |

**ReAct як підграф.** `executor` викликає скомпільований підграф усередині вузла (`await react_subgraph.ainvoke(...)`). Підграф успадковує checkpointer батьківського графа, тому `interrupt()` у `human_approval` зупиняє весь Plan-and-Execute, а після `resume` підграф продовжує з того самого місця — LLM повторно не викликається (перевірено тестом `test_approval_inside_step_pauses_the_plan_and_resumes`).

**State.** `PlanExecState`: `messages`, `goal`, `plan`, `current_step_num`, `results`, `completed`, `response` + службові `run_id`, `step_count`, `replan_count`, `trajectory_step`, `elapsed_seconds`, `stop_reason`. `ReActState`: `messages`, `answer`, `step_count`, `elapsed_seconds`, `trajectory_step`, `run_id`, `stop_reason`.

**Захисні механізми** (`travel_planner/safety.py`), два рівні:

| Рівень | Ліміт | Значення |
|--------|-------|----------|
| ReAct-цикл (один крок плану або окремий ReAct-агент) | `MAX_STEPS` — викликів LLM | 10 |
| | `TIMEOUT_SECONDS` — активного часу | 120 с |
| | `LoopDetector` — той самий tool з тими самими аргументами поспіль | 3 рази |
| Plan-and-Execute | `MAX_PLAN_STEPS` — виконаних кроків плану | 10 |
| | `MAX_REPLANS` | 3 |
| | `PLAN_TIMEOUT_SECONDS` | 600 с |

Час рахує обгортка логера (сума тривалостей вузлів), тому ні перезапуск процесу, ні очікування рішення людини не зараховуються в тайм-аут.

**Async.** Усі вузли — `async def` з `ainvoke`; IO-tools асинхронні (`AsyncTavilyClient`, `httpx.AsyncClient`, ChromaDB через `asyncio.to_thread`); checkpointer — `AsyncSqliteSaver` на `aiosqlite`. Mock-tools синхронні: `ToolNode` запускає їх у потоці.

## 3. Tools

| Tool | Назва у варіанті | Призначення | Джерело | Ризиковий |
|------|------------------|-------------|---------|-----------|
| `get_weather(location, date)` | `weather_lookup` | Мін./макс. температура, опади та їх тип, хмарність, вітер (до 15 днів) | Open-Meteo API (справжні дані) | — |
| `convert_currency(amount, from_currency, to_currency)` | `currency_converter` | Конвертація EUR / USD / UAH / PLN | демо-курси | — |
| `search_knowledge(query)` | `attraction_search` | Путівники (Барселона, Лісабон), правила в'їзду, транспорт, правила агенції | ChromaDB (RAG) | — |
| `search_web(query)` | `attraction_search` (інші міста) | Публічна інформація, якої немає в базі: інші міста, події, новини | Tavily API | — |
| `calculate_budget(items, currency)` | `budget_calculator` | Бюджет: позиції `{name, cost, quantity, currency}` → розбивка + сума в одній валюті | демо-курси | — |
| `find_flights(origin, destination, departure_date, return_date)` | — (замість `distance_calculator`) | Рейси між містами за IATA-кодами | mock | — |
| `find_appartments(location, date_in, date_out, …)` | — | Житло за датами та бюджетом на ніч | mock | — |
| `book_appartment(...)` | `booking_confirm(hotel, dates, total_cost)` | Бронювання та оплата житла | mock | **так** |
| `book_flight(...)` | `booking_confirm` | Бронювання та оплата рейсу | mock | **так** |

`distance_calculator` не реалізовано: переміщення між містами покриває `find_flights` (маршрут, час, ціна), а транспорт у місті — база знань (`barcelona-transport`, `barcelona-airport-transfer`).

**Валідація.** Кожен tool має Pydantic v2 схему (`args_schema`) з `Field(description=...)` і `field_validator` / `model_validator`: формат і діапазон дат, IATA-коди, ціни ≥ 0, `min_price ≤ max_price`, нормалізація валют (`"eur" → "EUR"`, лише підтримувані), різні валюти для конвертації, 1–50 позицій бюджету, кількість 1–100, ім'я та прізвище як у паспорті для бронювання. Відповіді теж моделі (`CalculateBudgetResponse` перевіряє, що сума дорівнює сумі рядків).

**Формат виходу.** Кожен tool повертає `ToolResponse.to_json()`:

```json
{"status":"success","tool_name":"book_flight","data":{"booking_id":"FL-74226CFA","status":"confirmed","summary":"Demo Air flight WAW -> BCN on 2027-01-14T15:10 for John Smith","total_price":90.0,"currency":"EUR"},"note":"Approved by the user."}
{"status":"error","tool_name":"get_weather","error":"Forecast for 2027-01-24 is not available yet."}
```

`model_validator` гарантує узгодженість: `success` ⇒ є `data`, немає `error`; `error` ⇒ навпаки. У тому самому форматі повертаються невалідні аргументи від LLM (`ToolNode(handle_tool_errors=invalid_args_json)`: «Invalid arguments: field: msg. Fix them and call the tool again.»), відхилені людиною дії та виклики, скасовані вузлом `stop`. Примітка про рішення людини — в опційному полі `note`, тож кожне повідомлення tool — чистий JSON.

## 4. Persistence: checkpointer і відновлення

- `AsyncSqliteSaver` на файлі `agent_state/travel.db` (не `:memory:`); checkpoint зберігається після кожного вузла, включно з вузлами підграфа.
- `invoke_agent()` для `thread_id` розрізняє три випадки:
  1. **новий** thread — старт із запиту;
  2. **незавершений** (`aget_state(config).next` не порожній: процес упав, Ctrl+C або `--pause-after-step`) — продовження через `ainvoke(None)` з місця зупинки; якщо thread чекає рішення людини — `ainvoke(Command(resume=decision))`;
  3. **завершений** — новий запит у тій самій сесії з пам'яттю попередніх запитань і відповідей.
- **Пам'ять розмови.** Фінальні відповіді позначаються `AIMessage(name="final_answer")`; planner і replanner отримують запитання й фінальні відповіді попередніх запусків цього `thread_id` як справжні повідомлення, обрізані `trim_messages` до 2000 токенів.
- `--pause-after-step` — `interrupt_after=["executor"]`, детермінована зупинка після першого кроку; `--show-state` друкує знімок стану (`aget_state()`): план з позначками виконаних кроків, результати, наступний вузол, чи чекає агент рішення людини.

## 5. База знань (Agentic RAG)

`travel_planner/data/knowledge.json` — 20 документів англійською (модель ембедингів ChromaDB за замовчуванням, `all-MiniLM-L6-v2`, англомовна):

| Група | Документи |
|-------|-----------|
| Правила агенції (10) | скасування житла, зміна/скасування квитків, норми багажу партнерських авіакомпаній, оплата й валюти, процес бронювання, документи, страхування, програма лояльності, стандарти житла, підтримка |
| Путівники | Барселона: топ пам'яток, маршрут на 3 дні; Лісабон: пам'ятки й транспорт |
| Місцевий транспорт | Барселона: громадський транспорт; трансфер з аеропорту El Prat |
| Правила в'їзду до ЄС | в'їзд до Іспанії / Шенгену з українським паспортом; EES та ETIAS; митні норми ЄС |
| Поради мандрівникам | туристичний податок у Барселоні; практичні поради для Іспанії |

Ціни та правила в документах приблизні, про що сказано в самих документах.

**Як агент обирає джерело.** Теми не перетинаються, а описи tools посилаються один на одного: `search_knowledge` — правила агенції, путівники Барселони й Лісабона, правила в'їзду, поради для Іспанії; `search_web` — «other cities, events, news… Do not use it to double-check facts or prices already found with search_knowledge». Якби обидва джерела підходили до одного запиту, вибір LLM був би випадковим.

**Реалізація** (`travel_planner/rag.py`): `chromadb.PersistentClient(path="chroma_db")`, колекція створюється ліниво при першому пошуку (під `threading.Lock`, бо `ToolNode` може запускати кілька пошуків паралельно), документи завантажуються `upsert` за `id`, видалені з JSON — видаляються з колекції. `search_knowledge` повертає топ-3 документи (id, назва, категорія, текст) у JSON.

## 6. Human-in-the-Loop

Ризикові tools — `book_flight` і `book_appartment`: бронюють і списують кошти. Їхні описи дозволяють виклик лише за явного прохання користувача, з повним ім'ям і точною пропозицією з `find_*`.

1. `react.agent` отримує від LLM виклик `book_*` і, не виконуючи його, переходить у `human_approval` (стан збережено).
2. `human_approval` для кожного ризикового виклику викликає `interrupt({"tool", "args", "message", "options"})` — граф (разом із батьківським Plan-and-Execute) зупиняється.
3. Людина відповідає `Command(resume=...)`, рішення валідується моделлю `HumanDecision`:
   - `{"action": "approve"}` — tool виконується, `note: "Approved by the user."`;
   - `{"action": "reject", "reason": "..."}` — tool **не** виконується, `ToolMessage(status="error")` з «Rejected by the user: … NOT executed»; replanner не повторює відхилену дію;
   - `{"action": "edit", "args": {...}}` — змінені аргументи перевіряються схемою tool, tool виконується з ними, `note` пояснює, що зміни зробила людина свідомо;
   - нечітка відповідь або невалідні зміни → безпечна поведінка: **reject**.
4. Безпечні tools з тієї самої відповіді LLM виконуються без підтвердження.

**Чому `interrupt()`, а не `interrupt_before`.**

- `interrupt_before=["tools"]` зупиняв би граф перед **кожним** викликом tools, включно з погодою й пошуком. Тут пауза лише тоді, коли є ризиковий виклик: вузол `human_approval` — це і є «зупинка перед ризиковим вузлом».
- `interrupt_before` вміє лише «продовжити»: щоб відхилити чи змінити дію, треба вручну переписувати стан через `update_state` (підробляти `ToolMessage` або `tool_calls`). `interrupt()` повертає рішення людини просто у вузол: approve / reject / edit обробляються в одному місці й валідуються `HumanDecision`.
- Запит до людини (`interrupt` payload) містить tool і аргументи — CLI і демо показують їх без додаткового читання стану.
- Після `resume` LangGraph перезапускає **весь** вузол з `interrupt()`. Тому він окремий: `human_approval` бере виклики зі збереженого стану, і людина підтверджує саме те, що бачила. Якби `interrupt()` був у вузлі з LLM, модель викликалася б знову й могла повернути інший виклик.

`interrupt_after` теж використано — для `--pause-after-step`.

## 7. Тести

`uv run pytest tests -v` — 141 тест, жоден не викликає справжню LLM: `tests/fakes.py` (`ScriptedModel`) повертає заздалегідь задані відповіді й записує вхідні повідомлення; HTTP-виклики підміняються `httpx.MockTransport`.

| Файл | Тестів | Що перевіряє |
|------|--------|--------------|
| `test_schemas.py` | 61 | Коректні / некоректні входи всіх схем, `ToolResponse` (status ↔ payload, `note`), валюти й бюджет |
| `test_tools.py` | 29 | Tools: успіх, помилки сервісів, JSON-формат, невалідні аргументи від LLM → JSON-помилка |
| `test_rag.py` | 17 | Пошук у базі знань (14 запитів → очікуваний документ на першому місці), синхронізація колекції, паралельна ініціалізація |
| `test_react.py` | 15 | ReAct-цикл LLM → tool → LLM → відповідь; помилка tool повертається в LLM; `max_steps`, тайм-аут, детекція повторів; пауза перед ризиковим викликом |
| `test_hitl.py` | 14 | approve / reject / edit, невалідні правки й нечіткі відповіді → reject, безпечний tool без підтвердження |
| `test_agent.py` | 5 | Plan-and-Execute: кроки виконуються ReAct-циклами, approval всередині кроку зупиняє і відновлює план без повторного виклику LLM, reject доходить до replanner, ліміт replan, неможлива задача |

Вивід `pytest -v` фінального прогону — `travel_planner/data/pytest_output.txt` (передається окремо, див. розділ 12).

## 8. Логування траєкторії

Кожен вузол обох графів пишеться в `travel_planner/data/trajectory.jsonl` (`TrajectoryLogger.wrap`): `run_id`, наскрізний номер кроку (вузли підграфа мають префікс `react.`), вузол, вхід / вихід (до 500 символів), виклики tools, час, тривалість.

```json
{"run_id": "7e83363a-8638-40b0-a299-342bb8d505b6", "step": 2, "node": "react.agent", "input": "content='Execute the step: Call get_weather with location=\"Lviv\" and date=\"2026-…", "output": "Command(update={'messages': [AIMessage(…", "tool_calls": [{"name": "get_weather", "args": {"location": "Lviv", "date": "2026-12-16"}, "id": "toolu_01RBLS4SshK9wcF8J6RZtKBV", "type": "tool_call"}], "timestamp": "2026-12-15T13:03:14.698517+00:00", "duration_ms": 782}
```

**Чому JSONL, а не один `trajectory.json`:**

- **дописування без перезапису** — новий крок дописується в кінець файлу; один JSON-масив довелося б читати й переписувати цілком після кожного вузла;
- **стійкість до переривань** — якщо процес падає або зупиняється Ctrl+C, уже записані рядки лишаються валідними; обірваний JSON-масив зламав би весь файл;
- **відновлення продовжує той самий лог** — після перезапуску кроки того ж `run_id` дописуються з наступним номером;
- **кілька запусків в одному файлі** — фільтр за `run_id`; файл зручно читати потоково (`jq`, `grep`).

Якщо потрібен саме JSON-масив: `jq -s . travel_planner/data/trajectory.jsonl > trajectory.json`.

## 9. Інструкція запуску

Потрібні Python 3.12+ та [uv](https://docs.astral.sh/uv/). Усі команди — з кореня репозиторію.

```bash
uv sync
cp .env.example .env        # вказати ANTHROPIC_API_KEY і TAVILY_API_KEY
uv run pytest tests -v      # тести (без LLM; перший запуск завантажує модель ембедингів ~80 MB)
```

Plan-and-Execute (в інтерактивному режимі запитує approve / reject / edit для бронювань):

```bash
uv run python travel_planner/main.py "Plan a 3-day trip to Barcelona for two people, flying from Warsaw: weather, 5 attractions, a budget in UAH and a day-by-day route."
uv run python travel_planner/main.py --thread-id my-trip "Find flights from WAW to BCN on 2027-01-14 and book the one with luggage included for John Smith."
uv run python travel_planner/main.py --thread-id my-trip --pause-after-step "Compare the weather tomorrow in Warsaw and Rome."
uv run python travel_planner/main.py --thread-id my-trip --show-state
uv run python travel_planner/main.py --thread-id my-trip      # продовжити незавершений запуск
```

Окремий ReAct-агент:

```bash
uv run python travel_planner/main.py --react "What do I need to enter Spain with a Ukrainian passport?"
```

| Прапорець | Призначення |
|-----------|-------------|
| `--react` | Окремий ReAct-агент замість Plan-and-Execute |
| `--thread-id ID` | Сесія: продовжити розмову або відновити незавершене виконання |
| `--pause-after-step` | Зупинитися після першого виконаного кроку (стан збережено) |
| `--show-state` | Показати збережений стан `--thread-id` і вийти |
| `--max-steps N`, `--timeout S` | Ліміти ReAct-циклу (на один крок плану) |

Демо-сценарії (результати дописуються в `travel_planner/data/demo_results.jsonl`) і графи:

```bash
uv run python travel_planner/demo.py all     # або окремо: plan rag hitl threads restart barcelona
uv run python travel_planner/graphs.py       # mermaid-діаграми обох графів
```

## 10. Результати демонстрації

Фінальний прогін `uv run python travel_planner/demo.py all` на чистих `travel.db` і логах (run tag `1215-140312`): **18 сценаріїв, усі `success`**. Статус `success` — агент використав очікувані tools, не використав заборонені й не був зупинений захисними механізмами; для HITL — бронювання відбулося рівно тоді, коли людина його дозволила.

### Завдання варіанту: Барселона, ReAct vs Plan-and-Execute

Запит (`demo.py barcelona`, однаковий для обох агентів): «Plan a 3-day trip to Barcelona for two people from 2026-12-22 to 2026-12-24, flying from Warsaw: weather forecast for each day, 5 attractions, a budget in UAH (flights, apartment up to 120 EUR per night, food, transport, tickets) and a day-by-day route.» Якщо агент спробує щось забронювати, демо відхиляє дію (бронювання не входить у задачу); жоден агент не спробував.

| Метрика | Plan-and-Execute | ReAct |
|---------|------------------|-------|
| Кроків | план з 11 кроків, виконано 10, 0 replan | 3 виклики LLM |
| Викликів LLM | 32 (planner + 10 ReAct-циклів + 10 replanner) | 3 |
| Викликів tools | 13: `get_weather` × 3, `search_knowledge` × 6, `search_web`, `find_flights`, `find_appartments`, `calculate_budget` | 10: `get_weather` × 3, `search_knowledge` × 4, `find_flights`, `find_appartments`, `calculate_budget` |
| Запусків вузлів | 53 | 5 |
| Час (активний) | 66,1 с | 33,9 с |
| Бюджет | 28 320 UAH (найдешевші рейси й житло) | 43 968 UAH (зручніші рейси, житло 55 EUR/ніч, туристичний податок) |
| Якість | Усі 4 частини задачі; але обрано зворотний рейс о 07:30, а на ранок 24.12 запланована прогулянка (агент сам вказав на конфлікт); туристичний податок — окремо, не в сумі | Усі 4 частини; рейси підібрано під маршрут (виліт назад о 15:10, ранок дня 3 вільний), податок включено в бюджет, окремо позначено, що вартість їжі — оцінка |

ReAct за перший виклик LLM запустив 9 незалежних tools паралельно (погода × 3, рейси, житло, база знань × 4), другим — `calculate_budget` з уже відомими цінами, третім — відповідь. Plan-and-Execute розбив ту саму задачу на дрібні кроки (кожен день погоди й кожен пошук у базі — окремий крок), і кожен крок коштує щонайменше два виклики LLM (ReAct-цикл + replanner).

**Висновок.** На цій задачі ReAct удвічі швидший, у 10 разів дешевший за кількістю викликів LLM і дав навіть узгодженіший маршрут, бо бачив усі дані одночасно. Переваги Plan-and-Execute — у контрольованості: план видно наперед, прогрес по кроках зберігається (можна зупинити, подивитися `--show-state` і продовжити), невдалий крок переплановується, а контекст кожного кроку малий. Вони окупаються на довших і менш передбачуваних задачах — див. відповідь на питання 2.

### Plan-and-Execute

| ID | Запит | Складність | Кроків (план) | Replan | Tools | Час |
|----|-------|------------|---------------|--------|-------|-----|
| P1 | Погода у Львові завтра | simple | 1 (2) | 0 | `get_weather` | 5,2 с |
| P2 | Порівняти погоду у Варшаві та Римі | medium | 2 (3) | 0 | `get_weather` × 2 | 8,8 с |
| P3 | Варшава → Барселона: рейси, житло ≤ 100 EUR, правила багажу | complex | 5 (6) | 0 | `find_flights`, `find_appartments`, `search_knowledge` × 2 | 25,8 с |
| P4 | Погода у Львові через 40 днів | edge case | 1 (2) | 0 | `get_weather` → помилка «not available yet», агент чесно про це повідомив | 7,1 с |

Replanner завершує роботу, щойно ціль досягнута: у P1 і P4 останній крок плану («повідомити користувачу») не виконувався як окремий крок — відповідь написав replanner.

### Persistence

**Відновлення після перезапуску** (`demo.py restart`, три окремі процеси):

```
$ uv run python travel_planner/main.py --thread-id demo-restart-1215-140312 --pause-after-step "Compare the weather tomorrow in Warsaw and Rome. Which city is warmer?"
Plan (1/3 steps done):
  x 1. Get the weather forecast for Warsaw on 2026-12-16 using get_weather …
    2. Get the weather forecast for Rome on 2026-12-16 using get_weather …
    3. Compare the forecasted temperatures for the two cities …
Results so far:
  - step 1: The weather forecast for Warsaw on 2026-12-16 is: 2.8 °C minimum, 5.7 °C maximum …
Next node: ['replanner']
Paused. Resume with: uv run python travel_planner/main.py --thread-id demo-restart-1215-140312

$ uv run python travel_planner/main.py --thread-id demo-restart-1215-140312 --show-state     # знімок стану (aget_state)
Next node: ['replanner']; waiting for approval: False

$ uv run python travel_planner/main.py --thread-id demo-restart-1215-140312                  # новий процес
Resuming an unfinished run from the saved state: …
Rome is warmer tomorrow (Wednesday, 2026-12-16). …
Steps: 2, replans: 0, tools: ['get_weather', 'get_weather'], stop reason: None
```

Крок 1 (Варшава) не виконувався повторно: новий процес почав з `replanner`, де зупинився попередній. Так само працює Ctrl+C посеред виконання: `main.py` друкує команду для відновлення.

**Незалежність `thread_id`** (`demo.py threads`): thread A — «погода завтра у Львові», thread B — «погода завтра в Римі», потім у thread A — «And what about the day after tomorrow?». Planner сформулював ціль «Get the weather forecast for **Lviv** for the day after tomorrow, Thursday 2026-12-17…» — бачив лише історію thread A:

```
thread A: questions = ['What is the weather tomorrow in Lviv?', 'And what about the day after tomorrow?']
thread B: questions = ['What is the weather tomorrow in Rome?']
```

### Agentic RAG

| ID | Запит | Очікувано | Заборонено | Фактично |
|----|-------|-----------|------------|----------|
| R1 | Повернення коштів при скасуванні житла за 2 дні | `search_knowledge` | `search_web` | `search_knowledge` × 3 ✅ |
| R2 | Скільки багажу включено в квиток Demo Air | `search_knowledge` | `search_web` | `search_knowledge` ✅ |
| R3 | Що обов'язково подивитися у Львові (немає в базі) | `search_web` | `search_knowledge` | `search_web` ✅ |
| R4 | Погода завтра в Барселоні | `get_weather` | `search_knowledge`, `search_web` | `get_weather` ✅ |
| R5 | Житло у Львові ≤ 80 EUR + умови скасування | `find_appartments` + `search_knowledge` | `search_web` | `find_appartments`, `search_knowledge` ✅ |
| R6 | Що потрібно для в'їзду до Іспанії з українським паспортом | `search_knowledge` | `search_web` | `search_knowledge` × 3 ✅ |
| R7 | Як дістатися з аеропорту Барселони до Plaça de Catalunya і скільки це коштує | `search_knowledge` | `search_web` | `search_knowledge` × 2 ✅ |

Агент сам обирає джерело: правила агенції, путівники й правила в'їзду — з бази знань, інші міста — з вебу, дані й дії — зі спеціалізованих tools; у змішаному запиті (R5) комбінує їх в одному плані. Planner уже в плані пише, яким tool виконувати крок.

### HITL

Запит: «Find flights from WAW to BCN on 2027-01-14 and book the one with luggage included for John Smith.» Граф зупиняється перед бронюванням:

```
Approve the irreversible action?
Tool: book_flight
  passenger_name: John Smith
  origin: WAW
  destination: BCN
  datetime_origin: 2027-01-14T15:10
  company: Demo Air
  price: 90
  currency: EUR
```

| ID | Рішення людини | Запитів на підтвердження | Результат |
|----|----------------|--------------------------|-----------|
| H1 | `approve` | 1 | Заброньовано `FL-74226CFA` на John Smith ✅ |
| H2 | `reject` («too expensive for me») | 1 | Tool **не** виконано; відповідь: «I did not book a flight for John Smith…» + знайдені варіанти ✅ |
| H3 | `edit` (`passenger_name: Jane Smith`) | 1 | Заброньовано `FL-F665E060` на Jane Smith; агент пояснив, що ім'я змінено під час підтвердження ✅ |

## 11. Аналітичні питання

### 1. Як ReAct-агент вирішує, який інструмент викликати першим?

LLM отримує системний промпт (роль + сьогоднішня дата), повідомлення користувача та схеми всіх tools: назву, опис і JSON-схему аргументів з описами полів (з Pydantic `Field`). Вибір tool — це зіставлення частин запиту з описами tools, а порядок визначають залежності між даними:

1. **Розбір запиту** на потрібні дані: погода на 3 дні, пам'ятки, ціни рейсів і житла, бюджет, маршрут.
2. **Вибір tool для кожної частини** за описом: погода → `get_weather`; пам'ятки Барселони → `search_knowledge` (опис прямо називає путівник Барселони, а опис `search_web` каже не використовувати його для того, що є в базі); рейси / житло → `find_*`; бюджет → `calculate_budget`.
3. **Залежності.** Бюджету потрібні ціни, тому `calculate_budget` не може бути першим. Усе незалежне викликається одразу і паралельно.
4. **Аргументи** з запиту й промпту: дати — від «сьогодні» з системного промпту, IATA-коди міст — з прикладу в описі `find_flights`.
5. **Спостереження → наступна дія:** JSON-результати повертаються в LLM; помилка (`"status": "error"`) — сигнал виправити аргументи або змінити tool.

У демо Барселони це видно в траєкторії: виклик LLM 1 — 9 незалежних tools паралельно; виклик 2 — `calculate_budget` з цінами з результатів; виклик 3 — відповідь без tools (кінець циклу). Haiku не пише окремий текст «Thought:», міркування видно саме в послідовності викликів. Тому якість описів tools — головний важіль керування вибором: щоб R7 використав базу знань, а не веб, довелося прибрати з опису `search_web` «current prices» і додати заборону перевіряти ним факти з бази.

### 2. Чому Plan-and-Execute доцільніший для планування подорожі, ніж чистий ReAct?

Наше порівняння (розділ 10) чесно показує: на одній задачі середнього розміру ReAct швидший і дешевший. Перевага Plan-and-Execute — не в швидкості, а в керованості:

- **Явний план.** Подорож складається з багатьох залежних частин; план видно заздалегідь (його можна показати користувачу або залогувати), а нічого не «губиться» — ReAct може відповісти, забувши, наприклад, про маршрут.
- **Адаптація.** Якщо крок не вдався (немає рейсів, прогноз недоступний, бронювання відхилене), replanner змінює решту плану свідомо, а не модель «на льоту».
- **Малий контекст кожного кроку.** Executor бачить лише свій крок і стислі результати попередніх; ReAct тягне всі сирі результати tools в одному контексті, що на великих задачах дорожчає й погіршує якість.
- **Персистентність по кроках.** Checkpoint після кожного кроку: можна зупинити після кроку, подивитися прогрес (`--show-state`: «3/10 steps done») і продовжити, або змінити план з певного місця.
- **Ліміти на рівні плану** (`MAX_PLAN_STEPS`, `MAX_REPLANS`, `PLAN_TIMEOUT_SECONDS`) плюс ліміти ReAct на кожен крок — помилка в одному кроці не з'їдає весь бюджет.

Ціна — більше викликів LLM (planner + replanner на кожен крок) і надмірна деталізація плану в Haiku. Для довідкових запитів («погода завтра») достатньо ReAct.

### 3. Як checkpointer допоможе, якщо користувач хоче змінити дату поїздки після планування?

- **Той самий `thread_id` = та сама розмова.** Стан (запитання, фінальні відповіді) зберігається в `travel.db`. Наступний запит «Move the trip to 10–12 January» planner отримує разом з історією і формулює самодостатню ціль «Plan a 3-day trip to Barcelona for two from 2027-01-10…» — користувачу не треба повторювати місто, кількість людей і вимоги. Так само працює follow-up у демо T1 («And what about the day after tomorrow?» → ціль про Львів).
- **Нічого не загубиться між сеансами:** процес можна перезапустити, сесія продовжиться за `thread_id`.
- **Під час бронювання** граф стоїть на `interrupt()` і чекає скільки завгодно; людина може відхилити бронювання з причиною («change the date to …») або відредагувати аргументи (`edit` з новою датою) — замість повного перепланування.
- **Можливе розширення — «подорож у часі»:** `aget_state_history()` дає всі checkpoint'и; від checkpoint'а після планування можна відгалузитися з `aupdate_state()` (нові дати в `goal` / кроках) і перезапустити лише залежні від дати кроки (погода, рейси, житло, бюджет), не повторюючи пошук пам'яток. У цьому проєкті не реалізовано, але checkpointer це підтримує.

### 4. Приклад запиту, де агент має звернутися до бази знань, а не до інструмента

«I have a Ukrainian passport. What do I need to enter Spain for a week in Barcelona?» (R6). Тут немає дії чи живих даних, які повертає спеціалізований tool (погода, рейси, бюджет): потрібне правило — безвіз до 90 днів у 180, вимоги до паспорта, EES / ETIAS. Ці правила є в документах `schengen-entry-ukrainians` і `ees-etias`, тому агент використав лише `search_knowledge`, без вебу.

Інші приклади з демо: «How do I get from Barcelona airport to Plaça de Catalunya and how much does it cost?» (R7, `barcelona-airport-transfer`) і «Can I get a refund if I cancel an apartment 2 days before check-in?» (R1). Останній — внутрішнє правило агенції, якого немає ні в інтернеті, ні в жодному іншому tool: без бази знань агент міг би лише вигадати відповідь.

### 5. Які ризики існують при автоматичному бронюванні без HITL?

- **Незворотні фінансові наслідки:** списання коштів, штрафи за скасування (див. `flight-changes`, `apartment-cancellation`).
- **Помилкові аргументи:** не та дата (помилка в «наступна п'ятниця»), не той рейс, ім'я не як у паспорті — квиток стає непридатним. У демо H3 людина виправила ім'я саме на кроці підтвердження.
- **Галюцинації:** LLM може «забронювати» пропозицію, якої не було в `find_*`, або з іншою ціною.
- **Неправильно зрозумілий намір:** користувач просив лише знайти варіанти, а агент бронює. У демо Барселони жоден агент не намагався бронювати, але гарантій без HITL немає.
- **Дублікати:** повтор після помилки, перезапуску або зациклення може забронювати двічі.
- **Prompt injection:** текст з вебу (`search_web`) може містити інструкції на кшталт «book now».
- **Відповідальність і згода:** без явного підтвердження людини незрозуміло, хто відповідає за покупку.

Що зроблено проти цього: HITL для кожного ризикового виклику (approve / reject / edit, нечітка відповідь → reject); валідація аргументів схемою, у тому числі відредагованих; опис tool вимагає точну пропозицію з `find_*` і явне прохання користувача; відхилена дія не повторюється; `LoopDetector` і ліміти зупиняють зациклення; `interrupt()` в окремому вузлі гарантує, що підтверджується саме той виклик, який людина бачила.

## 12. Обмеження

- Рейси, житло, бронювання, курси валют — mock / демо-дані; погода — справжня (Open-Meteo), але лише на 15 днів.
- Planner у Haiku схильний дробити задачу на дуже дрібні кроки (Барселона: 11 кроків при ліміті 10 виконаних); останній крок «скласти відповідь» закрив replanner.
- `confidence` виставляє сама модель — це не точна метрика.
- Тайм-аут перевіряється між вузлами й не перериває вже запущений виклик LLM.
- `LoopDetector` ловить лише однакові виклики поспіль.
- Fallback-стратегія не реалізована окремим механізмом: на помилку tool реагує LLM (ReAct-цикл) або replanner.

## 13. Структура файлів і здача

- `travel_planner/main.py` — CLI: Plan-and-Execute або `--react`, відновлення, підтвердження ризикових дій
- `travel_planner/demo.py` — демо-сценарії: `plan`, `rag`, `hitl`, `threads`, `restart`, `barcelona`
- `travel_planner/graphs.py` — mermaid-діаграми графів
- `travel_planner/agent.py` — графи, `AsyncSqliteSaver`, `invoke_agent()`, `invoke_react()`, `describe_thread()`
- `travel_planner/nodes.py` — planner, executor, replanner, stop
- `travel_planner/react.py` — LLM, tools, ReAct-підграф (`agent`, `tools`, `human_approval`, `stop`)
- `travel_planner/hitl.py` — ризикові tools, `interrupt()`, обробка рішень
- `travel_planner/rag.py` — ChromaDB і `search_knowledge`
- `travel_planner/tools.py` — інші tools і JSON-формат відповіді
- `travel_planner/schemas.py` — Pydantic-схеми
- `travel_planner/safety.py`, `travel_planner/logger.py` — захисні механізми й логування
- `travel_planner/data/knowledge.json` — документи бази знань
- `tests/` — тести

Згенеровані файли не зберігаються в git і передаються ментору окремо: `agent_state/travel.db` (checkpoint'и фінального прогону), `travel_planner/data/trajectory.jsonl` (лог траєкторії), `travel_planner/data/demo_results.jsonl` (результати демо), `travel_planner/data/pytest_output.txt` (вивід `pytest -v`). `chroma_db/` створюється автоматично при першому пошуку.
