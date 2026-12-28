# Руководство: запуск моделей на DGX Spark (GB10)

Это руководство для того, кто получил этот репозиторий и хочет запустить
одну из подготовленных здесь моделей на DGX Spark: что поставить, что
скачать, какой командой запустить, как проверить, что всё работает, и как
выжать из машины максимум. Подробности, замеры и обоснования каждого
значения лежат в [`README.md`](README.md) и
[`results/RESULTS.md`](results/RESULTS.md); здесь — порядок действий.

Все команды выполняются из каталога `native/` репозитория.

---

## 1. Что здесь есть

Движки:

- **SGLang 0.5.21** (нативно, без Docker; 27B и Flash-Next перешли с 0.5.20, `SGLANG_VERSION=0.5.20` возвращает) — почти все модели. Одна
  команда `./serve.sh <профиль>`; профиль — это файл `models/<профиль>.sh`
  с путями к весам и флагами модели.
- **llama.cpp** (отдельная сборка в `llamacpp/`) — только GLM-5.3-Flash в
  GGUF, которую SGLang не обслуживает.
- **vLLM в Docker** (`vllm-b12x/`) — Flash-Next FP4-Local от NVIDIA.
- **SGLang в Docker** (`sglang-inkling/`) — Inkling-2-Mini от Thinking
  Machines: её поддержка пока только в открытом PR SGLang, поэтому образ
  LMSYS, а не наш venv.
- **SGLang в Docker** (`sglang-inkling-diffbot/`) — та же Inkling-2-Mini на рецепте Diffbot
  (их ядра поверх того же образа, их драфт t5a для агентного кода), скачивается на
  зафиксированной ревизии; наш переключатель рассуждений добавлен (§4.11a).
- **vLLM в Docker** (`vllm-inkling/`) — та же Inkling-2-Mini на vLLM, для
  сравнения движков.
- **vLLM в Docker** (`vllm-ling/`) — Ling-3.2-air (NVFP4 W4A16).
- **SGLang в Docker** (`sglang-gigachat4/`) — GigaChat 4 37B-A4B от Сбера:
  модель есть в main SGLang, но не в релизе, поэтому ночной образ LMSYS.
- **SGLang в Docker** (`sglang-qwen4/`) — Qwen4 35B-A3B на образе LMSYS
  `qwen4` из кукбука; та же модель нативно на SGLang 1.0.1 — профиль `qwen4-35b`.
- **vLLM в Docker** (`vllm-muse-glimmer/`) — Muse Glimmer 1.5 30B NVFP4 от Meta с LoRA-адаптерами
  поверх официальных весов и обучением своих LoRA на Spark; всё по модели — справочник
  [`docs/muse-glimmer.md`](docs/muse-glimmer.md).
- **vLLM в Docker** (`vllm-muse-diffbot/`) — та же модель на стеке Diffbot (FP8/NVFP4-ядра для
  длинных промптов, их черновик с деревьями, LoRA через vLLM), скачивается на зафиксированной
  ревизии. Что выбрать — Diffbot или наш — [`docs/muse-glimmer.md`](docs/muse-glimmer.md) §3а:
  коротко, до 4 сессий с длинными промптами — Diffbot, больше потоков или много адаптеров — наш.
- **vLLM в Docker на двух Spark** (`vllm-ernie/`) — ERNIE 5.5 Flash Preview, с рантаймом jjang-ai или без.
- **vLLM в Docker** (`vllm-flash-ar/`) — Flash-Next в int4 AutoRound от Intel
  (рецепт blazux → Saren-Arterius, ваша копия).
- **vLLM 0.34 в Docker** (`vllm-flash-v034/`) — та же модель и те же веса на
  выпуске vLLM 0.34 вместо августовской сборки; второй движок рядом, испытание.
- **TensorFold в Docker** (`tensorfold-dsv41/`) — DeepSeek-V4.1-Flash на двух
  Spark.
- **Настроенный vLLM в Docker** (`vllm-dsv41/`) — та же DeepSeek на двух Spark,
  другой движок (для сравнения и для картинок).
- **TensorFold в Docker** (`tensorfold-glm53/`) — GLM-5.3-Flash на двух Spark
  (рецепт MiaAI-Lab).

| Профиль | Модель | Веса на диске | Скорость, 1 поток | Состояние |
|---|---|---:|---:|---|
| `qwen3.8-27b` | Qwen3.8-27B + драфт DFlash2 | 22–29 ГБ + 3 ГБ | **94.2 ток/с** (NVFP4 RadixArk) | основная модель, измерена |
| `qwen3.8-27b-single` | то же, настроено на 1–2 пользователя | | 70.9 (драфт 16, замер до FP8-драфта) | измерена |
| `qwen3.8-27b-throughput` | то же, до 32 одновременных запросов | | 597.8 ток/с суммарно на 32 потоках | измерена |
| `qwen3.8-27b-longctx` | то же, 6 сессий по 262K | | | не проверялась целиком |
| `qwen3.8-27b-dspark` | то же с драфтом DSpark | +3.7 ГБ | | не измерена |
| `qwen3.8-27b-ablated` | то же, абляция векторами отказа на лету (msuiche, GGUF) | +1 МБ | 83.6 (GLP-63) | измерена |
| `daisyrose-27b` | DaisyRose-27B: 27B после RL от RadixArk, NVFP4 + DFlash2 | ~22 ГБ | 90.6 | измерена |
| `zen6` | Zen 6 (те же веса RadixArk + YaRN ×4, контекст 1M) | ~25 ГБ | 80.0 (драфт 11) | измерена, качество = базовой |
| `meerkat-triz` | Qwen3.8-27B + LoRA по ТРИЗ (слитая), FP8 при загрузке | ~54 ГБ | ~30 | измерена, HumanEval не хуже базы |
| `qwen3.8-flash-next` | Qwen3.8-Flash-Next 176B MoE, NVFP4 | 126 ГиБ | **65.8** | измерена |
| `qwen3.8-flash-next-abliterated` | то же, abliterated-веса Huihui | 126 ГиБ | | работает |
| `qwen3.8-flash-next-ablated` | то же, веса RadixArk + абляция векторами отказа на лету | 126 ГиБ | | работает |
| `ornith-1.5-35b` | Ornith 1.5 35B-A3B FP8 + драфт DFlash | ~35 ГБ + драфт | **97.6** | измерена |
| `gemma4-31b` | Gemma 4 31B BF16 + MTP | ~62 ГБ | | не измерена |
| `mimo-v2.6-flash` | MiMo-V2.6-Flash 309B MoE (MXFP4) + DFlash, **на двух Spark**, SGLang 0.5.21 | ~165 ГиБ на каждом | | не измерена |
| `ling-3.0-flash` | Ling-3.0-flash 124B MoE (5.1B акт.), текст, FP8-голова, SGLang 0.5.21 | ~66 ГиБ | 44 у NVIDIA без MTP, 54–103 с MTP (на их ветке SGLang) | не измерена: ответы — мусор (NaN), ищем причину |
| `ling-3.0-flash-vl` | Ling-3.0-flash-VL 125B MoE (5.1B акт.), картинки и видео, SGLang 0.5.21 | ~70 ГБ (оценка) | ~33 по рецепту SGLang (FP4) | рецепт проверен на Spark, у нас не измерена |
| `vllm-b12x/` | Qwen3.8-Flash-Next-FP4-Local (QAD от NVIDIA), vLLM в Docker | ~96 ГиБ | 61.0 (MTP 3) | измерена, качество не сравнивали |
| `sglang-inkling/` | Inkling-2-Mini 26B MoE (3.4B акт., 5.4B с петлёй), картинки, драфт DFlash2 (или встроенный DSpark), SGLang в Docker | ~19 ГиБ | 74,5 код / 39,2 русский | измерена, HumanEval 159/164 |
| `vllm-inkling/` | та же Inkling-2-Mini, те же веса, vLLM в Docker (для сравнения движков) | те же ~18 ГиБ | 50 код / 20 русский | измерена, HumanEval 98.2% (161/164, с оговорками) |
| `sglang-gigachat4/` | GigaChat 4 37B MoE (4B акт.), GDN + MLA/DSA, FP8, драфты MTP и DFlash2, русский токенизатор; некоммерческая лицензия; SGLang nightly в Docker | ~41 ГБ | 64,1 код / 46,7 русский (MTP + словарь черновика; русский в токенах Qwen ≈ 53) | измерена, HumanEval 97.0% с размышлениями, 87.8% без |
| `sglang-qwen4/` | Qwen4 35B MoE (3B акт.), GDN + QSA, n-gram эмбеддинги, картинки и видео, FP8 / NVFP4 / BF16, драфты MTP и DFlash2; SGLang `qwen4` в Docker | ~44 ГиБ (NVFP4) | 128,8 код / 83,0 русский (NVFP4 + FP8, MTP + словарь); 134,2 код с DFlash2 + FP8 | измерена, HumanEval 93,9% без мышления |
| `vllm-ling/` | Ling-3.2-air 124B MoE (5.5B акт.), картинки и видео, эксперты NVFP4 W4A16, vLLM в Docker | ~73 ГиБ | 42.3 с MTP (`SPEC_TOKENS=1`), 22.7 без; 296 суммарно на 24 с MTP | измерена, HumanEval 93.9% без размышлений, 98.2% с ними |
| `vllm-ernie/` | ERNIE 5.5 Flash Preview 280B MoE (14B акт.), MXFP4 + FP8, DSpark, **на двух Spark**, vLLM 0.32 + vLLM-ERNIE в Docker | ~80 ГиБ на каждом | 84 код / 43 текст у автора рантайма | ещё не запускали |
| `vllm-flash-ar/` | Qwen3.8-Flash-Next, int4 AutoRound (Intel) + int8 голова + FP8, vLLM в Docker | ~67 + ~49 ГиБ (таблица) | 65.8 (MTP 3), 259 суммарно на 8 | измерена в рецепте, долго в работе |
| `vllm-flash-v034/` | та же модель и веса на vLLM 0.34 (Docker), таблица PLE читается с диска средствами vLLM | те же + ~48 ГиБ (очищенная таблица) | 79.8 (MTP 4, этап 1 + `ABLATE=1`; русский 49.3) | декод вровень с `vllm-flash-ar`, 1–4 потока +3–10%, префилл +16–29%, паузы 2.5 с вместо 6–11 |
| `tensorfold-dsv41/` | DeepSeek-V4.1-Flash-1017, EXL3 2.9 бит, контекст 1M, TensorFold в Docker, **на двух Spark** (TP=2) | 196 + 189 ГиБ на каждом | 92 код / 57 текст (по рецепту) | у нас не измерена |
| `vllm-dsv41/` | та же DeepSeek, те же веса, настроенный vLLM (sudoingX + styles01) в Docker, **на двух Spark**, 262K, картинки | те же папки + дерево из жёстких ссылок | 94 код / 52 текст (по рецепту) | у нас не измерена |
| `tensorfold-glm53/` | GLM-5.3-Flash 321B, EXL3 4 бит + DFlash2, контекст 1M, TensorFold в Docker, **на двух Spark** | ~205 ГБ на каждом | 114 коротко / 50 текст / 70 код (по замерам LimeChain) | у нас не измерена |
| `llamacpp/` | GLM-5.3-Flash 320B, GGUF 3.0/3.5 бит | 117 / 137 ГБ | | на одном Spark — проверка, на двух — рабочий вариант |

Главное правило: **одна модель за раз**. Память GPU и оперативная память на
Spark — одна и та же (128 ГБ), и каждая модель занимает её почти всю.

---

## 2. Подготовка машины (один раз)

Нужен DGX Spark с DGX OS (Ubuntu 24.04, драйвер 580.x / CUDA 13.0).

```bash
git clone https://github.com/reproart/gb10-repo-modified.git
cd gb10-repo-modified/native

sudo apt install python3.12-venv python3.12-dev build-essential
sudo mkdir -p /models && sudo chown $USER /models

./scripts/00-check-host.sh     # драйвер, CUDA, Python, память, earlyoom
./serve.sh install             # venv ~/spark/venv-sglang-0.5.21 со SGLang 0.5.21 и hf CLI (~10 ГБ)
./scripts/00-check-host.sh     # ещё раз: теперь проверит, что torch видит GPU
./scripts/host-tuning.sh       # по желанию: память хоста, earlyoom, без swap (раздел 5); --undo откатывает
./scripts/mem-prep.sh sudoers  # по желанию: сброс кэша и уплотнение памяти перед стартом без пароля (раздел 5)
```

`./serve.sh install` ставит пакеты строго по lock-файлу
`requirements/sglang-<версия>-aarch64-py312.txt` (для версии без него, как
0.5.21, пока его lock не закоммичен, зависимости разрешаются при установке и
lock записывается туда же): ничего не компилируется при
установке, версии совпадают с теми, на которых всё измерено. Утилита для
скачивания весов после этого лежит в `~/spark/venv/bin/hf`:

```bash
HF=~/spark/venv/bin/hf        # дальше в руководстве используется так
```

Веса всех моделей публичные, токен не нужен (кроме Gemma: см. ниже).
Скачивайте в `/models/...` — именно эти пути прописаны в профилях. Если
веса лежат в другом месте, путь передаётся переменной `MODEL_DIR=...`.

---

## 3. Как устроен запуск (общее для всех SGLang-моделей)

```bash
./serve.sh <профиль>                       # запуск в терминале, Ctrl-C — стоп
curl -s localhost:8888/v1/models           # сервер готов, когда отвечает
```

- **Адрес:** `http://<машина>:8888/v1`, совместим с OpenAI и Anthropic API.
  Имя модели для клиентов печатается при старте (`listen ... as "<имя>"`).
- **Первый запуск долгий.** Компилируются и подбираются ядра (от 5 минут до
  часа для первой FP8-модели). Не прерывайте «тихий» первый старт: всё
  кэшируется в `~/.cache/flashinfer` и `~/.triton`, следующие старты быстрее.
- **Строки при старте** — первое, что стоит читать: профиль, каталоги весов
  с ревизией (`revision unknown` — каталог без метаданных `hf download`),
  одна строка `model ...` со всеми включёнными оптимизациями.

**Настройки** бывают двух видов:

- **Машина** — в `serve.sh` (порт `PORT`, `HOST`, ключ `API_KEY`, привязка к
  ядрам `CPUSET`, `JIT_JOBS`, профиль по умолчанию `PROFILE`, псевдонимы
  модели `SERVED_ALIASES`). Эти значения экспортируются как записаны в файле:
  меняйте их в самом `serve.sh`.
- **Псевдоним `qwen`** (`SERVED_ALIASES="qwen"` по умолчанию): любой профиль
  SGLang отвечает и под своим именем, и под `qwen`, а `/v1/models` показывает
  оба. В клиенте достаточно указать модель `qwen`: при смене профиля на сервере
  ничего менять не надо. Пусто — только имя профиля.
- **Модель** — в `models/<профиль>.sh`. Каждое значение вида
  `${VAR:-default}`, поэтому для разового эксперимента файл править не
  нужно:

  ```bash
  DRAFT_TOKENS=11 MAX_RUNNING=12 ./serve.sh qwen3.8-27b
  ```

  Постоянные изменения — правкой профиля (удобно держать их отдельным
  локальным коммитом поверх репозитория).

**Как службу** (запуск при загрузке, перезапуск при сбое):

```bash
./scripts/install-service.sh <профиль>     # просит sudo; одна служба — одна модель
journalctl -u gb10-sglang -f               # лог загрузки
sudo systemctl restart gb10-sglang         # после правки serve.sh или профиля
sudo systemctl stop gb10-sglang            # перед запуском другой модели вручную
```

Служба запускает профиль с его значениями по умолчанию: переменные из
командной строки на неё не действуют, только правка профиля.

**Перед запуском** `serve.sh` проверяет, что порт свободен и что свободной
памяти не меньше 40 ГиБ (`MIN_FREE_GIB`). Если нет — печатает, какие
процессы её держат: чаще всего это забытая служба `gb10-sglang` или
предыдущий эксперимент.

---

## 4. Модели

### 4.1. Qwen3.8-27B — основная модель

Плотная 27B с гибридным вниманием (GDN) и спекулятивным декодированием
DFlash2: маленький драфт предлагает до 15 токенов, большая модель проверяет
их за один шаг. Ответы при этом те же, что без драфта.

**Веса** (две цели на выбор + драфт):

```bash
# по умолчанию: быстрее (~40% на одном потоке, в 2.5 раза быстрее prefill), 93.9–95.1% без размышления:
$HF download RadixArk/Qwen3.8-27B-NVFP4 --revision 554ebba9b5f1b79dc11246341960360e6ef05ef4 \
  --local-dir /models/RadixArk/Qwen3.8-27B-NVFP4
# точнее (HumanEval 97.6% без размышления), медленнее:
$HF download Qwen/Qwen3.8-27B-FP8 --revision 017b9c7af6b5689d5dd426a76e0bc077eb5ca20a \
  --local-dir /models/Qwen3.8-27B-FP8
# драфт (обязателен):
$HF download z-lab/Qwen3.8-27B-DFlash2 --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  --local-dir /models/Qwen3.8-27B-DFlash2
```

С размышлением (`reasoning_effort` medium) обе цели ошибаются в HumanEval не
больше одного раза — тогда выгоднее быстрая NVFP4.

**Запуск:**

```bash
./serve.sh qwen3.8-27b                                  # цель NVFP4 (RadixArk) по умолчанию
MODEL_DIR=/models/Qwen3.8-27B-FP8 ./serve.sh qwen3.8-27b # цель FP8 Qwen
```

Чтобы целью всегда была FP8 — поменяйте `MODEL_DIR` в
`models/qwen3.8-27b.sh`; варианты `-single`, `-throughput`, `-longctx`,
`-dspark`, а также `zen6` и `daisyrose-27b` берут остальное оттуда же.

**Варианты под нагрузку:**

| Профиль | Запросов одновременно | Драфт | Когда |
|---|---:|---:|---|
| `qwen3.8-27b` | до 16 | 15 | по умолчанию: один пользователь с кодом, агенты, до ~16 параллельных; ~995K токенов KV — три сессии по 262K |
| `qwen3.8-27b-single` | до 16 | 16 | 1–2 пользователя |
| `qwen3.8-27b-throughput` | до 32 | 10 | много коротких параллельных запросов |
| `qwen3.8-27b-longctx` | 6 | 10 | несколько сессий по 262K токенов |
| `qwen3.8-27b-dspark` | до 16 | DSpark γ 7 | сравнение с другим драфтом (`$HF download RadixArk/Qwen3.8-27B-DSpark --local-dir /models/Qwen3.8-27B-DSpark`) |

**Главные ручки:**

- `DRAFT_TOKENS` — самый сильный рычаг одного потока. 15 (по умолчанию)
  даёт 94.2 ток/с на NVFP4 и выигрывает на 1–8 потоках; если обычно идёт
  10–12 запросов разом, `DRAFT_TOKENS=11` даёт +14% суммарно на 12.
- `MAX_RUNNING` — сколько запросов реально идёт одновременно (16 по
  умолчанию). Резервирует память под состояние GDN заранее: больше, чем
  нужно, — меньше KV-кэша.
- `CHUNKED_PREFILL=2048`, `PREFILL_DECODE_INTERVAL=1` (по умолчанию) — пока
  один запрос префиллит длинный промпт, остальные потоки замирают на ~1–2 с,
  а не на весь префилл (14 с на 32K при 8192 без интервала). Больше
  интервал — больше скорости остальным, дольше TTFT длинного промпта.
- `FP8_DRAFT=1` (по умолчанию) — драфт в FP8, ответы не меняет, +4%.
- `ABLATE=1` — абляция векторами отказа на лету поверх тех же весов NVFP4,
  как у Flash-Next (векторы msuiche для Qwen3.8-27B, один раз:
  `$HF download msuiche/Qwen3.8-27B-abliterated-cyber-GLP-49 --revision
  5f1be31cfde653f24fe74c71047433012b8ede9e --local-dir
  /models/qwen3.8-27b-refusal-vectors`). То же отдельным профилем:
  `./serve.sh qwen3.8-27b-ablated` (своё имя модели, годится для systemd).
  По умолчанию файл `…GLP-63-L1-63-a1.gguf` (один общий вектор на слоях
  1–63, то же, что их LoRA): 83.6 ток/с на одном потоке против 93.8 без
  абляции, на 8–16 потоках как без неё. `ABLATE=/models/qwen3.8-27b-refusal-vectors/…GLP-49-L10-58-a1.gguf`
  — свой вектор на каждом слое 10–58: 75.2 ток/с, и на вопросе, где GLP-63
  ответил, отказал на середине ответа. Скорость теряет не сам хук, а драфт:
  он видит состояния после абляции, на которых не учился. `ABLATE_ALPHA`
  оставьте 1.0: по карточке 2 отражает направление (отказы на безобидные
  вопросы), 4 ломает модель; слабее — файл с меньшим числом слоёв. В логе:
  `GB10_ABLATE: 63 layers 1..63, alpha 1, ...`.
- `LORA=ablit` — LoRA-адаптеры поверх той же модели, адаптер выбирается в
  каждом запросе: `"model": "qwen3.8-27b-sglang:ablit"` (или `qwen:ablit`),
  а простое имя — стоковая модель, так что один сервер отвечает и так, и так.
  `ablit` — та же абляция msuiche, но в виде PEFT LoRA ранга 1 (файлы
  `adapter_config.json` и `adapter_model.safetensors` из того же скачивания,
  что и векторы для `ABLATE`; по их карточке 81% против 84% у вектора на
  наборе отказов, безобидные 100%). Свои адаптеры:
  `LORA="ablit mine=/models/my-adapter"`. Адаптер действует только на основную
  модель, драфт DFlash2 работает без него (SGLang 0.5.21 это разрешает), так
  что accept_len может упасть, как с `ABLATE`. Обучать адаптеры на BF16
  `Qwen/Qwen3.8-27B` на модулях `q/k/v_proj`, `o_proj`, `in_proj_qkvz`,
  `out_proj`, `gate/up_proj`, `down_proj` (их SGLang поддерживает для этой
  модели). С LoRA выключается слитое SiLU + квантование FP4 перед `down_proj`
  (`SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1`): оно отдаёт `down_proj` упакованный
  FP4, а LoRA-обёртке нужен обычный тензор. Загрузка строгая: адаптер с
  несовпадающими именами или размерами не даёт серверу стартовать
  (`LORA_STRICT=0` — не строгая). Проверка: `python3 bench/lora_check.py` —
  загружен ли адаптер и выбирается ли по имени, чем отличаются ответы, скорость
  против стоковой. Замер (2026-12-03): с `LORA=ablit` запросы без адаптера
  идут как без LoRA (89.7 / 21.6 ток/с код / русский против 87.5 / 22.4), с
  `:ablit` — 81.9 / 20.0 (−9% / −7%). Но LoRA-вариант абляции отказывал там,
  где хуки (`ABLATE=1`) отвечают: MLP у RadixArk — NVFP4 W4A4 (входы тоже в
  4 битах), и поправка, посчитанная по BF16-весам, не гасит то, что записало
  FP4-умножение. Для абляции — `ABLATE=1`; вместе с `LORA=` для других
  адаптеров они совместимы.
- `FP8_GEMM_TUNE=exact` (по умолчанию) — тактики FP8-умножений подбираются на
  тех размерах, на которых работает проверка драфта (15, 30, …, 240 строк).
  Штатный автотюн подбирал их на 16, 32, …, 256 строках, и номер тактики на 15
  строках мог указать на медленное ядро: отсюда «медленные» загрузки (88–89.5
  против 93.8–94.2 ток/с на одном потоке). `heuristic` — без автотюна для FP8
  (выбор cuBLASLt), `stock` — как в SGLang.
- `FP8_SIDE`, `FP4_GEMM_BACKEND` — измерены, выигрыша почти нет; оставьте
  как есть.
- `SPEC=mtp` — вместо драфта DFlash2 встроенная MTP-голова модели (NEXTN,
  3 шага, 4 токена; отдельный драфт не нужен). На Spark не измерена; скорее
  всего медленнее DFlash2 на одном потоке.

**Проверка:** в логе `FP8 side (DFlash draft): N linear layers ...`, затем
`curl`-вопрос и `python3 bench/perf.py`.

### 4.2. Zen 6 — та же 27B с контекстом 1M

`zenlm/zen6` — это веса RadixArk NVFP4 и драфт DFlash2 байт в байт, плюс
YaRN ×4 в конфиге (контекст 1 048 576 токенов).

```bash
$HF download zenlm/zen6 --local-dir /models/zenlm/zen6     # драфт внутри, в dflash2/
./serve.sh zen6
```

- Контекст берётся из YaRN в `config.json` сам; без YaRN профиль откажется
  ставить больше 262K.
- Скорость как у `qwen3.8-27b` на NVFP4. Качество на обычных задачах не
  хуже исходной модели (проверено), хотя YaRN статический и действует на
  все запросы.
- В логе посмотрите `KV Cache is allocated ... #tokens`: для одного запроса
  на 1M нужно не меньше 1 048 576. Если меньше —
  `MEM_FRACTION=0.85 MAX_RUNNING=6 ./serve.sh zen6`.
- Длинные промпты (100K+) нагревают GPU до 79–87 °C — это в пределах
  нормы; важен запас до собственного предела GPU (T.Limit), perf.py его
  показывает.

### 4.3. DaisyRose-27B — 27B после RL от RadixArk

`RadixArk/DaisyRose-27B-NVFP4` — Qwen3.8-27B, дообученная только
обучением с подкреплением на длинных агентных задачах (по карточке Terminal
Bench 4.1: 5.6 → 12.0, на остальных тестах немного лучше базы). Замена базы
один в один.

```bash
$HF download RadixArk/DaisyRose-27B-NVFP4 --revision c4d85c5dfad123426555c22f4e24bb15381f0bdb \
    --local-dir /models/RadixArk/DaisyRose-27B-NVFP4      # ~22 ГБ, драфт DFlash2 тот же, что у 27B
./serve.sh daisyrose-27b
```

- Сверено с `RadixArk/Qwen3.8-27B-NVFP4` по файлам: те же 2194 тензора и
  то же квантование (MLP в NVFP4, проекции GDN и внимания в FP8), токенизатор,
  шаблон чата и параметры сэмплирования совпадают байт в байт. `config.json`
  записан более новым transformers (5.19); SGLang 0.5.21 его читает
  (проверено). В логе может быть `Missing validation function ... 'axial'` —
  безвредно.
- Всё остальное — из `qwen3.8-27b.sh`: DFlash2 на 15 токенов, FP8-драфт,
  `FP8_GEMM_TUNE=exact`, до 16 запросов. Имя модели `daisyrose-27b`, плюс
  алиас `qwen`, как у всех профилей.
- Оба драфта обучены на базовой Qwen3.8-27B, не на DaisyRose. По умолчанию
  DFlash2; `SPEC=dspark ./serve.sh daisyrose-27b` — драфт DSpark, который
  советует карточка (скачать: `$HF download RadixArk/Qwen3.8-27B-DSpark
  --local-dir /models/Qwen3.8-27B-DSpark`). Замер на GX10 (2026-11-19): с
  DFlash2 90.6 ток/с на одном потоке против 93.8 у базы, на 8 и 16 потоках
  343 и 430 ток/с (как база), префилл как у базы; с DSpark ~50 ток/с на одном
  потоке. Так что DFlash2.
- Из рецепта карточки не взяты `--mamba-ssm-dtype float32` (здесь bfloat16,
  как измерено на базе; их вариант — `EXTRA_ARGS="--mamba-ssm-dtype
  float32"`) и настройки памяти под 4 GPU.
- Модель думает по умолчанию на максимальном усилии; на сложных задачах
  размышление идёт десятки тысяч токенов, `max_tokens` не ограничивайте.

### 4.4. Meerkat-TRIZ — 27B, дообученная на ТРИЗ

LoRA-адаптер, слитый с исходной BF16-моделью; при загрузке переводится в
FP8. Владеет методологией ТРИЗ заметно лучше базы, HumanEval не хуже.

```bash
$HF download Qwen/Qwen3.8-27B --local-dir /models/Qwen3.8-27B                       # ~54 ГБ, BF16
$HF download Meerkat-AI/Meerkat-TRIZ-v1-Qwen3.8-27B --local-dir /models/Meerkat-TRIZ-v1-Qwen3.8-27B
# сервер остановлен; Python из venv SGLang:
~/spark/venv-sglang-0.5.20/bin/python3 scripts/merge-lora.py /models/Qwen3.8-27B \
    /models/Meerkat-TRIZ-v1-Qwen3.8-27B /models/Meerkat-TRIZ-v1-Qwen3.8-27B-merged
./serve.sh meerkat-triz
```

- **FP8-чекпойнт вместо перевода при каждой загрузке** (рекомендуется):
  тот же формат, что у официального `Qwen/Qwen3.8-27B-FP8` (блоки 128×128),
  ~29 ГБ вместо 54, загрузка быстрее, ядра — те же, что у FP8-цели 27B.
  Сначала `check`: квантует исходную BF16 Qwen и сравнивает с официальным
  FP8 побайтно (≈100% одинаковых байт — значит, метод тот же):

  ```bash
  PY=~/spark/venv-sglang-0.5.20/bin/python3     # сервер остановлен
  $PY scripts/fp8-like-reference.py check /models/Qwen3.8-27B /models/Qwen3.8-27B-FP8
  $PY scripts/fp8-like-reference.py convert /models/Meerkat-TRIZ-v1-Qwen3.8-27B-merged \
      /models/Qwen3.8-27B-FP8 /models/Meerkat-TRIZ-v1-Qwen3.8-27B-FP8
  ./serve.sh meerkat-triz      # сам возьмёт FP8-каталог, если он есть (WEIGHTS=bf16 — по-старому)
  ```
- `merge-lora.py` должен напечатать `name mapping: 496 model.* ->
  model.language_model.*` и закончить на `496/496`. Он ничего не пишет, если
  хоть одна пара не нашла свой вес.
- Первый старт дольше: SGLang читает 54 ГБ BF16 и квантует в FP8.
- Сравнить с исходной моделью на одних и тех же вопросах — раздел 6.

### 4.5. Qwen3.8-Flash-Next — 176B MoE на одном Spark

MoE на 125B + таблица n-грамм 51B, 6B активных параметров, NVFP4, свой MTP-
драфт. Помещается в 121.6 ГиБ только потому, что таблица на 47.7 ГиБ
читается прямо с NVMe (патч `gb10_ple_mmap`), а не копируется при каждом
старте.

```bash
$HF download RadixArk/Qwen3.8-Flash-Next-NVFP4 --local-dir /models/RadixArk/Qwen3.8-Flash-Next-NVFP4
./serve.sh qwen3.8-flash-next
```

Загрузка весов ~7 минут. **~70 ток/с** на одном потоке, 224–234
суммарно на 8; префилл 2K / 8K / 32K / 101K — **2150–2310 / 2260–2310 /
2270–2300 / 2110–2140 ток/с** (выше vllm-flash-ar), стабильно от прогона к
прогону; HumanEval 97.6% без размышления, 99.4% с medium. Всё это уже включено по умолчанию: FP8 для BF16-слоёв (`FP8_SIDE`,
на префилле W8A8: `FP8_SIDE_PREFILL`), чтение таблицы n-грамм на префилле
потоками CPU (`PLE_GATHER=cpu`), обеих голов (`FP8_HEAD`,
`FP8_DRAFT_HEAD`) и hyper-connections (`FP8_HC`), эксперты черновика MTP в
NVFP4 (`MTP_EXPERTS`), словарь драфта на 65K токенов (`DRAFT_VOCAB`).

**При первом старте** в логе должно быть `PLE table: ... read in place ...,
nothing written` и `... shard tensors left in place`, затем строки `FP8 side`,
`FP8 HC`. Если ответы — мусор, `PLE_TABLE=file` даёт стоковое поведение для
сравнения.

**С 2026-11-07 по умолчанию:** `MTP_EXPERTS=fp4` (декод 69.3–69.9 ток/с
против 66.7–67.5, принятие то же; `MTP_EXPERTS=bf16` возвращает как было).
512 экспертов черновика MTP хранятся в чекпойнте в BF16 (5 ГиБ, ~2.3 мс на
шаг). Эта опция квантует их в NVFP4 при загрузке средствами самого SGLang и
гоняет через Marlin MoE (W4A16). Может сдвинуться только принятие, ответы не
меняются. Подробности и бенчмарк `patches/bench_sglang_gb10_gpu.py` — в
README.

`FP8_SIDE_PREFILL=w8a8` (включено по умолчанию; `marlin` выключает): на префилле большие
FP8-слои идут через FP8 W8A8 вместо Marlin. На чанк 4096 токенов боковые слои
занимают 186 мс против 364. Вес восстанавливается из раскладки Marlin на
каждый вызов, вторая копия в памяти не хранится. Активации префилла
квантуются в FP8. HumanEval с medium, когда каждый промпт шёл через W8A8
(`FP8_SIDE_PREFILL_ROWS=64`): 98.2% и 99.4% в двух прогонах, как раньше.
Префилл 2K–101K: 1696 / 1907 / 1965 / 1853 ток/с.

Таблицу n-грамм (47.7 ГиБ, читается прямо с диска) на префилле читают потоки
CPU (`PLE_GATHER=cpu`, по умолчанию). Когда её читал сам GPU, префилл скакал
от прогона к прогону между 1.2K и 2.0K ток/с: каждая страница не из кэша
стоила GPU ~35 мкс ожидания диска, по одной. С потоками CPU — 2.1–2.3K
стабильно. Пока префиллится длинный промпт, остальные потоки больше не стоят
всё это время: `PREFILL_DECODE_INTERVAL=1` (по умолчанию) вставляет шаг
декода после каждого чанка, и самая длинная пауза — ~1.85 с вместо 12–25 с
на промпте 32K. Подробно, с тем, как это измерить и что не помогло, — в
[docs/gpu-file-reads.md](docs/gpu-file-reads.md): полезно для любой новой
интеграции, где ядро читает файл на месте.

**Abliterated-вариант** (без отказов, веса Huihui):

```bash
$HF download edp1096/Huihui-RadixArk-Qwen3.8-Flash-Next-abliterated-NVFP4 \
  --local-dir /models/edp1096/Huihui-RadixArk-Qwen3.8-Flash-Next-abliterated-NVFP4
./serve.sh qwen3.8-flash-next-abliterated
```

**Абляция векторами на лету** (без отдельных весов, с регулируемой силой).
Векторы скачиваются один раз; путь к ним — `ABLATE_VECTORS` в профиле
(по умолчанию `refusal_directions-v4-late.npz` из этого каталога):

```bash
$HF download Mambavtt/qwen3.8-flash-next-refusal-ablation-vectors \
  --local-dir /models/qwen3.8-flash-next-refusal-ablation-vectors
ABLATE=1 ./serve.sh qwen3.8-flash-next      # имя модели прежнее
./serve.sh qwen3.8-flash-next-ablated       # то же отдельным профилем: своё имя
                                            # модели, годится для systemd
```

`ABLATE=0` или пусто — стоковая модель; `ABLATE=/путь/другой.npz` — другой
файл векторов. `ABLATE_ALPHA` (1.0 — по умолчанию карточки, 0 — стоковая модель, 1.5 —
сильнее), `ABLATE_AT=output|input`, `ABLATE_STREAMS=each|mean`. В логе:
`GB10_ABLATE: 43 layers, alpha 1, ...`. Только для весов RadixArk; с
abliterated-весами смысла не имеет. Содержимое файла векторов можно
проверить до шестиминутной загрузки:

```bash
~/spark/venv-sglang-0.5.21/bin/python3 -c "import numpy as np; z=np.load('/models/qwen3.8-flash-next-refusal-ablation-vectors/refusal_directions-v4-late.npz'); print({k: z[k].shape for k in z.files})"
```

### 4.6. Ornith 1.5 35B-A3B — быстрая MoE с размышлением

Дообученная Qwen3.5-35B-A3B (256 экспертов, ~3B активных), FP8-чекпойнт
Ornith AI с их драфтом DFlash.

```bash
$HF download ornith-ai/Ornith-1.5-35B-A3B-FP8 --local-dir /models/Ornith-1.5-35B-A3B-FP8
$HF download ornith-ai/Ornith-1.5-35B-A3B-DFlash --local-dir /models/Ornith-1.5-35B-A3B-DFlash
./serve.sh ornith-1.5-35b
```

**97.6 ток/с** на одном потоке, ~345–360 суммарно на 16; HumanEval 98.2% с
medium. `SPEC=off` — без драфта (39.8), `SPEC=mtp` — встроенная MTP-голова.
`WEIGHTS=bf16` берёт исходные BF16-веса (`ornith-ai/Ornith-1.5-35B-A3B`,
67 ГБ) и квантует при загрузке. `WEIGHTS=w4a16` (NVFP4 r0b0tlab) на SGLang
0.5.20 выдаёт мусор — не используйте. Настройка ядер MoE под эту машину
(`MOE_TUNED=1`) описана в README; выигрыша не дала.

### 4.7. Gemma 4 31B — не измерена

```bash
$HF download google/gemma-4-31B-it --local-dir /models/gemma-4-31B-it
$HF download google/gemma-4-31B-it-assistant --local-dir /models/gemma-4-31B-it-assistant
./serve.sh gemma4-31b
```

BF16, ~62 ГБ: ожидайте низкую скорость. Репозиторий может быть закрыт
лицензией (ошибка 401/403 → принять лицензию на странице модели и
`hf auth login`). Размышление по умолчанию выключено.

### 4.8. GLM-5.3-Flash 320B на llama.cpp

Отдельный стек в `llamacpp/` (подробно — [`llamacpp/README.md`](llamacpp/README.md)).
Сервер SGLang перед этим остановите. Порт — 8889.

```bash
cd llamacpp
./build.sh                       # llama.cpp на нужном коммите + патч, ~10–20 мин
$HF download pfeifferj/GLM-5.3-Flash-GSQ-RCO-GGUF GLM-5.3-Flash-GSQ-RCO-3.0bit.gguf \
  GLM-5.3-Flash-GSQ-RCO-3.5bit.gguf GLM-5.3-Flash-mmproj-BF16.gguf \
  --local-dir /models/GLM-5.3-Flash-GSQ-RCO-GGUF
```

**Один Spark — только проверка, что работает.** Влезает лишь 3.0-бит
(109.4 ГиБ), без картинок, с коротким контекстом:

```bash
./serve-single.sh                # откажется, если после весов останется < 6 ГиБ
```

**Два Spark — рабочий вариант** (3.5-бит + картинки, 32K на 4 слота).
Соедините машины одним QSFP-кабелем, задайте адреса на этом линке (пример
netplan — в `llamacpp/README.md`), соберите llama.cpp на обеих:

```bash
BIND=10.10.10.2 ./rpc-worker.sh        # на второй машине, первым
WORKER=10.10.10.2 ./serve-dual.sh      # на первой (там же лежат GGUF)
```

Второй кабель или агрегация линков ничего не дают: по сети на токен идут
килобайты, важна задержка. Два Spark дают память, а не скорость:
`SPLIT_MODE=tensor` — эксперимент, который может ускорить декод.

### 4.9. MiMo-V2.6-Flash 309B — на двух Spark (SGLang)

Xiaomi MiMo-V2.6-Flash: MoE 309B / 15B активных, эксперты в MXFP4,
остальное в блочном FP8, роутеры в BF16, драфт DFlash в `dflash/`. Чекпойнт
~165 ГиБ, на один Spark (~121 ГиБ) не помещается: профиль делит модель на
две машины, TP=2 (EP=2), по ~83 ГиБ на каждую. Нужен **SGLang 0.5.21**: в
нём есть загрузка MXFP4-экспертов MiMo (в 0.5.20 нет). На GB10 пока не
проверялась.

```bash
# на ОБЕИХ машинах (веса нужны целиком на каждой):
$HF download XiaomiMiMo/MiMo-V2.6-Flash --local-dir /models/XiaomiMiMo/MiMo-V2.6-Flash
sudo apt install ffmpeg                     # библиотеки FFmpeg для torchcodec
./serve.sh mimo-v2.6-flash install          # venv SGLang 0.5.21 + torchcodec

# Spark A (на нём будет API, :8888), 10.10.10.1 — его адрес на прямом линке:
NODE_RANK=0 HEAD_ADDR=10.10.10.1 ./serve.sh mimo-v2.6-flash
# Spark B (рабочий узел, API нет):
NODE_RANK=1 HEAD_ADDR=10.10.10.1 ./serve.sh mimo-v2.6-flash
```

Порядок запуска любой, узлы ждут друг друга. Линк тот же, что для
GLM на llama.cpp (QSFP-кабель, адреса из `llamacpp/README.md`). NCCL и Gloo
профиль привязывает к интерфейсу этого линка сам (`LINK_IF`, чтобы задать
вручную). Проверить, что NCCL пошёл по RDMA, а не по TCP: `NCCL_DEBUG=INFO`,
в логе должно быть `NET/IB`. Здесь, в отличие от llama.cpp, по линку на
каждом слое идёт all-reduce, так что задержка и RoCE важнее.

Отличия от рецепта SGLang (H200/B300): эксперты на Marlin (W4A16), внимание
на Triton (FA4 и DeepGEMM — только SM100), без DeepEP. Основные настройки:

- `DRAFT_TOKENS=8` — как в рецепте; на 27B лучшим оказалось 15, попробуйте
  12 и 16. `DFLASH=0` — без драфта.
- `MOE_RUNNER_BACKEND=flashinfer_mxfp4` — второй кандидат (MXFP8×MXFP4).
- `EP=1` — эксперты делятся по столбцам, а не целиком.
- `WEIGHTS=rl` — MiMo-V2.6-Flash-RL из `/models/XiaomiMiMo/MiMo-V2.6-Flash-RL`.
- `MEM_FRACTION` 0.80 — под KV остаётся ~14 ГиБ на машину; смотрите в логе
  `KV Cache is allocated ... #tokens`. `CONTEXT_LENGTH` по умолчанию 262144
  (модель умеет 1M, если хватит пула). `KV_CACHE_DTYPE=fp8_e4m3` вдвое
  уменьшает KV, но с этими ядрами не проверено.

Профиль заранее проверяет, что половина весов помещается в `MEM_FRACTION`
и что `HEAD_ADDR` — адрес этой машины (на A) или до него есть маршрут (на B).
Для службы systemd задайте `NODE_RANK` и `HEAD_ADDR` через `export` в
`serve.sh` на каждой машине.

### 4.10. Ling-3.0-flash 124B (текст, MTP) и Ling-3.0-flash-VL (картинки и видео)

**Текстовая Ling-3.0-flash** — та же основа (MoE 124B / 5.1B активных,
KDA + MLA), но со встроенным слоем MTP: черновая модель бесплатно, без
отдельной загрузки. Родной контекст 256K. NVIDIA на одном Spark намерила
36 ток/с по рецепту cookbook и 103 ток/с с тремя приёмами (ядра Humming,
FP8-голова, MTP) на синтетике; на GSM8K — 38 → 54 ток/с без потери точности.
Это было на их собственных ветках SGLang; профиль работает на релизе 0.5.21:

```bash
scripts/mem-prep.sh idle && $HF download inclusionAI/Ling-3.0-flash-fp4 --local-dir /models/inclusionAI/Ling-3.0-flash-fp4
./serve.sh ling-3.0-flash install      # тот же venv, что у VL и Qwen
./serve.sh ling-3.0-flash
```

- **MTP** (3 шага, 4 токена) — `MTP=1`, по умолчанию выключен: на стоковом
  SGLang 0.5.21 черновик почти всегда отвергается (принятие 1.02–1.12, декод
  19–24 ток/с против 44.5 без MTP), с FP8-головами и без них, так что дело не в
  нашем патче. У NVIDIA MTP работал на ветке SGLang от inclusionAI.
- **Внимание: цифры ниже недействительны** (2026-11-04). `bench/consistency.py`
  на той же конфигурации получил на все вопросы `!!!!…` и пустые логпробы:
  логиты модели — NaN. `perf.py` текст не проверял, так что это скорость мусора
  (и, возможно, причина приёма MTP ≈ 1). Ищем причину; `perf.py` теперь
  помечает такие ответы.
- **Скорость** (GX10, 2026-11-04): 44.5–44.7 ток/с на одном потоке без MTP, с
  FP8-головой, — как у NVIDIA (43.9). Внимание — на flashinfer со страницами
  по 64 токена, как в блокнотах inclusionAI (`ATTENTION_BACKEND`, `PAGE_SIZE`):
  без флага SGLang берёт triton, и длинный префилл ползёт. Префилл 3257 / 3775 /
  3791 / 2963 ток/с на 2K / 8K / 32K / 101K против 3019 / 3479 / 1222 / 442 на
  triton (тот прогон был ещё с MTP).
- **FP8-голова** (`FP8_HEAD=1`, по умолчанию) — наш патч
  `patches/gb10_fp8_side.py`, как у Flash-Next; черновая модель получает
  ту же FP8-голову, так что ловушка из статьи NVIDIA (приём падает до 1.00)
  здесь не возникает. С потерями в принципе: проверяйте ответы.
- **Humming и Marlin профиль не запускает.** У Ling в слоях 35–41
  активации экспертов обрезаются после SiLU (предел 4), а раннеры Humming
  (0.5.21 и 0.5.22) и Marlin этот предел теряют. Работают flashinfer_mxfp4
  (FP4, по умолчанию) и triton (`WEIGHTS=int4`). Поэтому и у VL-профиля
  `WEIGHTS=int4` теперь идёт через triton.
- **Сэмплинг.** В репозитории нет `generation_config.json`, и запрос без
  параметров идёт с temperature 1.0. Рекомендуемые 0.6 / 0.95 / 20 станут
  умолчанием сервера после одной команды (она в шапке профиля).
- **Первый старт** компилирует ядро MoE FlashInfer (один раз, потом из
  кэша). `JIT_JOBS=2` держит компиляцию в рамках памяти; у inclusionAI
  компиляция рядом с загрузкой весов вешала драйвер.

**Ling-3.0-flash-VL** — ниже.

inclusionAI Ling-3.0-flash-VL: MoE ~125B / 5.1B активных (гибрид линейного
внимания KDA и MLA), с энкодером для картинок и видео, размышлением и
вызовом инструментов. Драфта нет. В рецепте SGLang для неё есть **проверенные
ячейки DGX Spark**: FP4 — ~33 ток/с на одном потоке (TPOT 30 мс, вход 8K),
~1070 ток/с суммарно на 16 потоках; INT4 — ~23 ток/с. Нужен SGLang 0.5.21.

```bash
scripts/mem-prep.sh idle && $HF download inclusionAI/Ling-3.0-flash-VL-fp4 --local-dir /models/inclusionAI/Ling-3.0-flash-VL-fp4
./serve.sh ling-3.0-flash-vl install
./serve.sh ling-3.0-flash-vl
```

- `WEIGHTS=int4` — GPTQ-версия (`/models/inclusionAI/Ling-3.0-flash-VL-int4`):
  медленнее, на бенчмарках чуть точнее (MMMU-Pro 77.5 против 76.2; мерили на
  B300, где MoE идёт через triton — так профиль и запускает её на Spark).
- `YARN=0` — родной контекст 128K без YaRN (по умолчанию 256K через YaRN ×2,
  как в рецепте; YaRN статический и действует и на короткие запросы).
- `MAX_RUNNING=16` — потолок одновременных запросов. Картинка 720p — ~880
  токенов, видеоклип — несколько тысяч.
- Размышление выключается в запросе:
  `"chat_template_kwargs": {"enable_thinking": false}`.

Картинки — `image_url`, видео — `video_url` в сообщении (формат OpenAI).
Аудио модель не принимает.

### 4.11. Qwen3.8-Flash-Next-FP4-Local на vLLM (Docker)

Версия Flash-Next от NVIDIA, квантованная с дообучением (QAD): по карточке
почти без потерь (GPQA 91.5 против 92.2 у BF16). SGLang её не загружает
(новый сжатый формат масштабов NVFP4 и таблица n-грамм в NVFP4), поэтому
запуск — в контейнере vLLM с ядрами b12x, как в карточке
(подробно — [`vllm-b12x/README.md`](vllm-b12x/README.md)). Порт тот же,
8888, так что `bench/` работает без изменений. Сервер SGLang перед этим
остановите.

```bash
cd vllm-b12x
$HF download nvidia/Qwen3.8-Flash-Next-FP4-Local --local-dir /models/nvidia/Qwen3.8-Flash-Next-FP4-Local
./pull.sh                  # контейнер, закрепляется по дайджесту в image.lock
./serve.sh                 # Ctrl-C останавливает
MAX_NUM_SEQS=4 MTP_TOKENS=4 ./serve.sh     # параметры — как у serve.sh (MTP 3 по умолчанию)
YARN=1 ./serve.sh          # контекст больше 262144: YaRN ×4, до 1 048 576
PLE_OFFLOAD=none ./serve.sh   # таблица n-грамм в памяти GPU (по умолчанию disk; ещё cpu)
./show-env.sh PLE          # какие переменные PLE понимает vLLM в контейнере
```

Таблица n-грамм (~29 ГБ в NVFP4): `PLE_OFFLOAD=disk` (по умолчанию, как в
карточке для Spark) читает её с диска, `cpu` держит в обычной памяти, `none`
загружает в память GPU вместе с весами. `none` на Spark на пределе: с MTP 4
и контекстом 262144 ядро убило vLLM по OOM, поэтому в этом режиме MTP по
умолчанию выключен, а контекст — 65536. Только для замера, не для работы.

YaRN строится из настроек RoPE самого чекпойнта и действует на все запросы,
включая короткие (возможна небольшая потеря качества). Включайте его, только
когда сессии нужно больше 262 144 токенов. Предел можно задать ниже:
`YARN=1 MAX_MODEL_LEN=524288`.

`image.lock` стоит закоммитить: тогда `serve.sh` всегда запускает ту же
сборку, даже если `:latest` на Docker Hub обновится. Перейти на новую
сборку — `rm image.lock && ./pull.sh`.

### 4.11a. Inkling-2-Mini на SGLang (Docker)

Модель Thinking Machines: MoE на 26.4B параметров, из них 3.4B активных
(5.4B «эффективных» с учётом трёх проходов петли, как считает карточка),
принимает текст и картинки. Слои 6–17 проходятся трижды на каждый
токен («петля»), драфт DSpark для спекулятивного декодирования встроен в
чекпойнт. Веса ~18 ГиБ. Поддержка в SGLang пока только в открытом PR
#51926, в релизе её нет, поэтому запуск — в образе LMSYS
`lmsysorg/sglang:inkling-2-mini`, закреплённом по дайджесту в `image.lock`
(подробно — [`sglang-inkling/README.md`](sglang-inkling/README.md)). Порт
тот же, 8888. Сервер SGLang перед этим остановите.

```bash
cd sglang-inkling
../scripts/mem-prep.sh idle && $HF download thinkingmachines/Inkling-2-Mini \
  --revision ed40e7da625f594fc9c4990f5f66be24873c22d7 \
  --local-dir /models/thinkingmachines/Inkling-2-Mini
../scripts/mem-prep.sh idle && $HF download incoai/Inkling-2-Mini-DFlash2 \
  --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 \
  --local-dir /models/incoai/Inkling-2-Mini-DFlash2
./pull.sh                       # образ (~15 ГБ), дайджест уже в image.lock
./serve.sh                      # драфт DFlash2 (8 токенов); Ctrl-C останавливает
STRATEGY=dspark ./serve.sh      # рецепт DSpark из кукбука, без доп. скачивания
STRATEGY=balanced ./serve.sh    # без спекулятивного декодирования
MEM_FRACTION=0.7 ./serve.sh     # больше памяти под KV, чем 0.45 из рецепта
```

Флаги — ровно рецепт SGLang для DGX Spark (`MAX_JOBS=4`,
`--mem-fraction-static 0.45`, FA4, `--page-size 128`, парсеры `inkling` и
`inkling2`), добавлены только имя модели и `--enable-metrics`. 0.45 —
единственное значение, проверенное SGLang на Spark, но для 18 ГиБ весов это
мало: стоит замерить 0.6–0.85. Флаги петли (`--inkling2-loop-*`) к этому
чекпойнту не применимы: в нём `is_varloop: false`, SGLang откажет при
старте. Когда поддержка выйдет в релиз, модель станет обычным профилем
`models/inkling-2-mini.sh`.

По умолчанию с 2026-11-28 — отдельный драфт `incoai/Inkling-2-Mini-DFlash2`
(~1 ГБ, Apache-2.0) с их патчем для SGLang (лежит в `patches/`, проверяется
по sha256, применяется в контейнере при каждом старте). В одной сессии:
74,5 tok/s на коде против 55,3 у vLLM с DSpark и 59,7 у SGLang с DSpark,
39,2 против 21,6 на русской прозе, 565 против 377 tok/s на 32 потоках,
HumanEval 159/164 (у vLLM 158). Минус SGLang: пока идёт длинный префилл
(32K), остальные потоки стоят ~9,6 с (у vLLM 2,6 с). Веса без цензуры
(LoRA от OpenUncensored, слитая в `/models/OpenUncensored/Inkling-2-Mini-Uncensored`,
см. `vllm-inkling/README.md`) запускаются через `MODEL_DIR=...` в обоих
движках.

**Рецепт Diffbot рядом** ([`sglang-inkling-diffbot/`](sglang-inkling-diffbot/README.md)).
Тот же образ и те же веса. Сверху их ядра и их драфт t5a: DFlash2, дообученный на агентном коде.
По их карточке (у нас ещё не замерено): префилл 35K 5827 tok/s, у стокового SGLang 3205;
декод 101 tok/s при 2K и 71 при 32K. Памяти они берут 0.82, хосту остаётся ~20 ГБ. Порт,
имя модели и отсутствие ключа как здесь, переключатель рассуждений наш:

```bash
cd sglang-inkling-diffbot
./fetch.sh                      # их репозиторий (~1,6 ГБ) и база 1fb4134b: жёсткие ссылки на наши веса
./serve.sh                      # PROFILE=agentic (262K); первый старт компилирует 15–25 мин
PROFILE=long ./serve.sh         # 1M контекста и картинки
MEM=0.6 ./serve.sh              # меньше памяти под SGLang
```

Русскую прозу и паузы других потоков во время длинного префилла они не мерили:
это замерить `../bench/perf.py` рядом с нашим.

### 4.11b. Inkling-2-Mini на vLLM (Docker)

Та же модель и те же веса на другом движке, чтобы сравнить SGLang и vLLM на
одной модели. Порт (8888) и имя модели (`inkling-2-mini`) те же, поэтому
`bench/` сравнивает их без изменений. Поддержка нужна в vLLM ≥ 0.35.0,
которая ещё не вышла, поэтому запуск — в образе `vllm/vllm-openai:inkling-2-mini`,
закреплённом в `image.lock` (подробно и сравнение двух рецептов —
[`vllm-inkling/README.md`](vllm-inkling/README.md)).

```bash
cd vllm-inkling
# веса — те же, что для sglang-inkling (скачивать второй раз не нужно)
./pull.sh                          # образ (~10.5 ГБ), дайджест уже в image.lock
./serve.sh                         # DSpark, 7 токенов, probabilistic; Ctrl-C останавливает
SPEC_TOKENS=0 ./serve.sh           # без спекулятивного декодирования
GPU_UTIL=0.9 ./serve.sh            # ровно рецепт (умолчание vLLM)
```

Флаги — рецепт vLLM для `dgx_spark_gb10`: TP1, контекст 262144, DSpark с 7
черновыми токенами и вероятностной выборкой черновика, парсеры `inkling`.
Отличия: `--gpu-memory-utilization 0.8` вместо умолчания vLLM 0.9 (на
единой памяти Spark безопаснее, как в `vllm-b12x/`), вызовы инструментов
включены, как в SGLang-версии, и нет `--privileged`. Для честного сравнения
запускайте оба с одинаковой долей памяти и контекстом.

### 4.11c. Ling-3.2-air на vLLM (Docker)

Сборка `primitive-ai/Ling-3.2-air-NVFP4A16`: эксперты NVFP4, активации BF16.
FP8-оригинал (129 ГБ) на один Spark не помещается. Подробно —
[`vllm-ling/README.md`](vllm-ling/README.md). Доля памяти 0.7: при 0.8 системе
оставалось 3.4 ГиБ.

```bash
cd vllm-ling
./pull.sh                          # образ (~12.2 ГБ), дайджест в image.lock
./serve.sh                         # контекст 32K, с MTP (SPEC_TOKENS=0 без него); Ctrl-C останавливает
MODEL_DIR=/путь/к/весам ./serve.sh # если веса не в /models/primitive-ai
python3 ../bench/consistency.py    # сначала ответы (у Ling-3.0 были NaN), потом perf.py
```

### 4.11d. ERNIE 5.5 Flash Preview на двух Spark (vLLM)

TP=2 + EP=2 через кабель CX7; веса 154,5 ГиБ, одни и те же пути на обеих
машинах. `PROFILE=spark` — рантайм jjang-ai (`ernie-5.5-dgx-spark`, 18 патчей,
его же скрипт запуска), `PROFILE=stock` — vLLM-ERNIE как есть, для сравнения.
Веса: `WEIGHTS=dealign` (по умолчанию, abliterated-версия; лицензия запрещает
давать доступ другим) или `WEIGHTS=baidu` (официальные, Apache-2.0). Подробно —
[`vllm-ernie/README.md`](vllm-ernie/README.md). Ещё не запускали.

```bash
cd vllm-ernie
cp config.local.sh.example config.local.sh   # адреса пары, если не как в tensorfold-dsv41
./build.sh                                   # образ здесь и копия на вторую машину
./serve.sh                                   # рантайм, 1M контекст, DSpark
PROFILE=stock ./serve.sh                     # без патчей
```

### 4.11e. GigaChat 4 37B-A4B на SGLang (Docker)

Модель Сбера: MoE на 37B параметров, из них 4B активных, гибрид из 24 слоёв
Gated DeltaNet и 8 слоёв MLA с разреженным вниманием DeepSeek (DSA),
контекст 1M, режимы с рассуждениями и без в одном чекпойнте. Веса FP8,
~41 ГБ, драфты MTP и DFlash2 в том же репозитории. Токенизатор русский: на
русский абзац уходит 63 токена против 72 у Qwen3.8. **Лицензия
некоммерческая** — только для себя, исследований и проверок. В релизе SGLang
модели нет (есть в main с 26 ноября), колёса nightly только под x86_64,
поэтому запуск — в ночном образе LMSYS
`lmsysorg/sglang:nightly-dev-cu13-20261203-daba845f`, закреплённом в
`image.lock` (подробно — [`sglang-gigachat4/README.md`](sglang-gigachat4/README.md)).

```bash
cd sglang-gigachat4
../scripts/mem-prep.sh idle && $HF download ai-sage/GigaChat4-37B-A4B \
  --revision 1b4ca599016ae8171b67e288811146219c93eea7 \
  --local-dir /models/ai-sage/GigaChat4-37B-A4B
./pull.sh                     # образ (~16 ГБ), дайджест уже в image.lock
./serve.sh                    # драфт MTP, рецепт карточки; Ctrl-C останавливает
STRATEGY=dflash2 ./serve.sh   # драфт DFlash2 из того же скачивания
python3 ../bench/perf.py --only decode decode-ru decode-en
```

- Два патча применяются в контейнере при каждом старте. Первый открывает
  GigaChat 4 ядро разреженного MLA для GB10 (sm_120/121): в SGLang оно
  разрешено только моделям GLM, а геометрия внимания у GigaChat 4 та же, что
  у DeepSeek, под которую ядро и писалось; KV-кэш при этом FP8. Второй
  связывает `enable_thinking` с переключателем шаблона `reasoning`: иначе
  «thinking off» от клиента и от `bench/` ничего не выключал.
- Если ядро не подойдёт (ошибка при старте или мусор в ответах):
  `DSA_SM12=0 DSA_PREFILL=tilelang DSA_DECODE=tilelang ./serve.sh`. Какие
  ядра выбраны, видно в логе: `Set DSA backends ...`.
- Замер (2026-12-03, один поток, без рассуждений): с MTP 58.7 ток/с на коде,
  43.3 на русском, 40.8 на английском. Русский черновику не дороже
  английского, а токенов на тот же текст на 13% меньше, чем у Qwen: по
  скорости русского текста вровень с Flash-Next и вдвое быстрее 27B. DFlash2
  угадывает больше, но шаг у него втрое дороже (28.4 / 14.6 / 12.3) — пока
  не разобрались почему; по умолчанию MTP.

- **Короткий словарь черновика MTP** (`DRAFT_VOCAB`): черновик считает не
  все 128K строк головы, а только частые токены; проверка идёт по полному
  словарю, ответы не меняются. Список собирается из ответов самой модели при
  работающем сервере:
  ```bash
  python3 ../bench/draft_vocab.py --tokenizer /models/ai-sage/GigaChat4-37B-A4B/tokenizer.json \
    --out draft-vocab-{n}.json --n 16384 32768 65536
  ./serve.sh                       # DRAFT_VOCAB=auto: берёт draft-vocab-32768.json, если он лежит в линии
  ```
  Замер со списком 32K: 64.1 / 46.7 / 43.3 ток/с (код / русский / английский)
  против 58.7 / 43.3 / 40.8, +6–9%. Покрытие 94% — данных мало, `--rounds 8`
  или свои `--prompts` его поднимут.
- HumanEval (без абляции): с размышлениями 97.0–98.8% (159–162/164), без — 87.8%
  (144/164). Быстрый режим заметно слабее, как и в карточке модели; для кода
  размышления лучше оставить включёнными (в шаблоне они включены по умолчанию).
- **Абляция и векторы стиля** (хуки, веса не меняются, на весь сервер; черновик
  не трогается):
  ```bash
  ABLATE=1 ./serve.sh              # абляция Lucid от kabachuha (скачать: config.sh)
  STEER=optimism:1.5 ./serve.sh    # вектор стиля + debias его оси автоматически
  ABLATE=1 STEER=simple:1.0 ./serve.sh
  ```
  `ABLATE` повторяет правку Lucid W' = W − s·P·Pᵀ·W, но на реально посчитанных
  выходах (внимание, общий эксперт, маршрутизируемые эксперты), поэтому
  FP8-квантование не оставляет остатка, как было у LoRA-абляции на 27B. В
  логе — отпечаток Lucid; у правки kabachuha `60f8aabf82092cf7`. `STEER`
  прибавляет векторы llama.cpp к потоку после слоя, как
  `--control-vector-scaled`. Оси kabachuha: optimism/nihilism,
  compassion/sadism, empathy/sociopathy, honesty/machiavellianism,
  humility/narcissism, simple/ornate. Замер: с `ABLATE=1` 48.4 / 39.5 / 36.6
  ток/с (код / русский / английский) против 58.7 / 43.3 / 40.8 — черновик не
  правится и принимается на ~6% реже, остальное — хуки. `STEER=simple:1.0`
  вместе с абляцией работает, стиль заметно меняется.

### 4.11f. Qwen4 35B-A3B на SGLang (Docker)

Справочник по модели (опыт, замеры, мануал, запуск как сервис):
[`docs/qwen4-35b.md`](docs/qwen4-35b.md). Сервис: `cd sglang-qwen4 && ./install-service.sh`.

MoE на 35B параметров, из них ~3B активных: 40 слоёв, Gated DeltaNet и
разреженное внимание QSA в пропорции 3:1, таблица n-gram эмбеддингов (PLE,
~20B параметров), голова MTP, картинки и видео. Лицензия Apache-2.0. В SGLang
модели пока нет ни в релизе, ни в main; кукбук SGLang даёт образ
`lmsysorg/sglang:qwen4` и рецепт для DGX Spark, линия запускает этот образ,
закреплённый в `image.lock`, с рецептом в виде ручек (подробно —
[`sglang-qwen4/README.md`](sglang-qwen4/README.md)).

```bash
cd sglang-qwen4
../scripts/mem-prep.sh idle && $HF download RadixArk/Qwen4-35B-A3B-NVFP4 \
  --revision b5e5f103d0413640b83981af5b9cb932fd0e6d53 \
  --local-dir /models/RadixArk/Qwen4-35B-A3B-NVFP4
./pull.sh                        # образ (~16 ГБ), дайджест уже в image.lock
./serve.sh                       # NVFP4 + FP8 для BF16-слоёв и голов, MTP 3/1/4; Ctrl-C останавливает
python3 ../bench/perf.py --only decode decode-ru decode-en
DRAFT_VOCAB=ru ./serve.sh        # черновик MTP на русском списке Flash-Next
```

- Веса (`WEIGHTS`): `nvfp4` от RadixArk (~44 ГиБ, таблица PLE в памяти GPU;
  по умолчанию с 24 декабря, вместе с FP8-хуками `FP8_*=auto`), `fp8` (~56 ГиБ;
  нужен для `ABLATE`), `nvidia` — NVFP4 от NVIDIA той же раскладки, что у RadixArk
  (своя калибровка; в карточке вровень с BF16 или выше), всё для nvfp4 к нему
  подходит; замер: та же скорость (126,4 / 84,3 / 87,0), HumanEval 95,7% с мышлением и
  93,3% без него против 97,6% и 93,9% у RadixArk — в пределах шума, но не лучше,
  поэтому по умолчанию остаётся RadixArk:
  `$HF download nvidia/Qwen4-35B-A3B-NVFP4 --revision 00b1f612ea8c24739c2fc38d010d92ce54349e22 --local-dir /models/nvidia/Qwen4-35B-A3B-NVFP4`, `bf16` (~106 ГиБ, таблица читается с
  NVMe). NVFP4 (ревизия `b5e5f103...`, команда скачивания — в README линии):
  в 4 битах только маршрутизируемые эксперты, таблица PLE в FP8, остальное
  (внимание, общий эксперт, MTP, зрение) в BF16; по карточке на GB300 качество
  вровень с BF16, на GB10 не проверяли. Доля памяти берётся из кукбука: 0.60 / 0.65 / 0.70 (FP8 с DFlash2 —
  0.65); `MEM_FRACTION` её переопределяет.
- Драфт (`STRATEGY`): `mtp` (по умолчанию), `dflash2` — драфт
  `RadixArk/Qwen4-35B-A3B-Dflash2` (только fp8 / nvfp4, скачать отдельно), `off`.
- Токенизатор у Qwen4 тот же, что у Flash-Next (те же 248 044 id), поэтому
  его списки черновика подходят как есть: `DRAFT_VOCAB=ru` (65 536 id, из них
  16 384 русских) или `en`. Проверка идёт по полному словарю, ответы не
  меняются. По умолчанию включён `ru` (`DRAFT_VOCAB=auto`), `DRAFT_VOCAB=0` выключает.
- LoRA: `LORA="random zero" ./serve.sh`, затем `python3 ../bench/lora_check.py`. Это
  проверочные адаптеры на внимание и GDN: случайный должен
  немного менять ответы, нулевой — не менять их вовсе. Свои адаптеры —
  `LORA="имя=/путь"`, запрос к `qwen4-35b:имя`. Обучение: transformers 5.26.0
  уже знает `qwen4_moe`, а в FP8-чекпойнте Qwen эти слои лежат в BF16 (в FP8
  только эксперты и таблица PLE), так что учить можно поверх того же FP8.
  Проверено: адаптеры на внимание и GDN грузятся и выбираются по имени, вместе с
  MTP; цена — 3–5% скорости для запросов с адаптером, стоковые не замедляются.
  Для этого линия накладывает патч на SGLang и переписывает GDN-проекции
  адаптера в слитую `in_proj_qkvz` (`scripts/lora-fuse-gdn.py`, точно, ранг ×2);
  адаптеры на gate/up/down не делать: SGLang отводит под них буферы на все
  256 экспертов (десятки ГБ).
- Обучение: `train/probe.sh` (подробно — [`train/README.md`](train/README.md))
  проверяет, учится ли LoRA на Qwen4 на одном Spark — FP8-чекпойнт в
  transformers 5.26, LoRA на внимание и GDN, несколько шагов на 512 / 2048 /
  4096 токенах, память и скорость; затем `compare` сверяет logprob с SGLang, а
  обученный адаптер можно сразу подать через `LORA=`. Сервер на время пробы
  остановить. Замер: всё работает (FP8-эксперты через Triton, GDN через fla,
  130 модулей, 14,3M параметров), ~390 ток/с обучения на 4K токенах при
  пике 69,5 ГиБ — около 1,4M токенов в час; logprob transformers и SGLang
  расходятся не больше, чем SGLang сам с собой при смене ядра GDN.
- Обучение по-настоящему: `train/sft.py` через `train/run.sh` — данные в
  JSONL (диалоги в формате OpenAI с рассуждениями и вызовами инструментов, loss
  только на словах ассистента по шаблону Qwen4, или простой текст), смесь
  источников с весами, расписание WSD; в начале спада сохраняется `fork/` —
  «середина», от которой ветвятся нишевые расширители (`--fork`, по желанию
  `--grow-rank N`: ранг растёт точно, функция в точке форка не меняется).
  Дымовой тест: `./run.sh sft.py --data examples/smoke.jsonl --tokens 60000
  --batch-tokens 4096 --name smoke` (пара минут), подробно — `train/README.md`.
- Все идеи и находки по ходу этой работы (концепция зацепок, форки из середины,
  замеры, грабли, очередь) — в [`docs/research-notes.md`](docs/research-notes.md).
- Замер (2026-12-04, FP8, MTP, один поток, без размышлений): со словарём `ru`
  65.4 / 46.7 / 48.7 ток/с (код / русский / английский), без него 52.7 / 37.1 /
  40.7, то есть +20–26%. Свой список Qwen4 на 32K (`draft_vocab.py`, файл
  `draft-vocab-32768.json` в линии, `auto` берёт его сам): 65.0 / 47.0 / 51.4 —
  вровень на коде и русском, +5% на английском; размер ниже 65K уже почти не
  важен.
- DFlash2 от RadixArk (`STRATEGY=dflash2`): 91.4 ток/с на коде (+40% к MTP,
  угадывает ~5 токенов за шаг), но 32.1 на русском и 39.9 на английском (на
  прозе угадывает хуже MTP). Ответы те же, так что выбор — по работе: для кода
  `dflash2`, для текста и смешанной работы MTP (по умолчанию). С размышлениями
  то же: DFlash2 89.0 / 38.4 / 44.0, MTP 64.8 / 47.9 / 50.2.
- (4 декабря, старая голова MTP; с новой по умолчанию снова 3 / 4, см. ниже.) MTP 2 шага / 3 токена вместо 3 / 4 из кукбука: на коде вровень
  (64.8), на русском 50.9 (+6%), на английском 51.8 (+3%) — на прозе третий шаг
  черновика почти всегда пропадал. Рецепт кукбука: `MTP_STEPS=3 MTP_DRAFT_TOKENS=4`. Черновик MTP читает ту же голову на 248 320 строк
  (1 ГБ за шаг), список из 65 536 строк — 0,27 ГБ. С MTP образ сам ставил KV-кэш
  в FP4; с 24 декабря по умолчанию FP8 (`KV_DTYPE=fp8_e4m3`, ~10 КБ на токен) и окно
  262K (`CONTEXT_LENGTH=262144`), см. замер ниже; `KV_DTYPE=bf16` — прежний вариант,
  `KV_DTYPE=auto` — выбор образа (FP4).

- Флаги из рецепта sojufx (24 декабря; там на NVFP4 + DFlash2 на том же образе
  182 ток/с на коде и 79 на английском тексте, один поток): ReplaySSM-проверка
  черновика (`REPLAYSSM`), чекпойнты состояния GDN для кэша префиксов раз в 1024
  токена и на границах кусков префилла (`MAMBA_TRACK`, `CACHE_LEVEL`), отчёт о
  кэше, сон планировщика без запросов (`SLEEP_ON_IDLE`), строгий бюджет
  размышлений (`STRICT_THINKING`), окружение 12.1a для JIT (`ARCH_ENV`) и наш
  патч, после которого текст `<image>` в чате больше не считается картинкой
  (`IMAGE_FIX`). Всё включено по умолчанию, `0` выключает; `./test-lane.sh`
  проверяет команду на заглушках.
- Голова MTP обновилась: Qwen 7–8 декабря выложил новые веса MTP («1207»),
  шаблон и кодировщик, в FP8 и NVFP4. Замеры выше — на старой голове.
  Закрепление теперь FP8 `96ea0a85`, NVFP4 `b5e5f103`, DFlash2 `162f0a55`
  (команды скачивания — в README линии; поверх старой папки докачиваются
  только изменённые файлы).
- Замер NVFP4 (24 декабря, новая голова MTP, флаги sojufx, один поток, без
  размышлений): DFlash2 — 120,6 ток/с на коде, 42,3 на русском, 56,7 на
  английском; MTP 2/1/3 со своим словарём — 83,0 / 60,5 / 64,2. Это +28–42% к
  FP8 по всем строкам; по-прежнему DFlash2 для кода, MTP для текста (60,5 на
  русском — лучший русский среди MoE-линий). Качество NVFP4 здесь ещё не мерили.
- Второй круг (память очищена и уплотнена перед каждым стартом): DFlash2
  114,9 / 42,1 / 55,0 — очистка памяти разрыв с sojufx не объясняет;
  без ReplaySSM 111,2 / 40,8 / 55,9 (на одном потоке около +3%, оставлен
  включённым); MTP 3/1/4 с новой головой — 93,2 / 61,3 / 63,2, на коде +12% к
  2/1/3 при той же прозе, поэтому 3/1/4 теперь по умолчанию
  (`MTP_STEPS=2 MTP_DRAFT_TOKENS=3` возвращает прежнее).
- Профиль декода (DFlash2, 45,7 мс раунд): плотные BF16-слои и две полные головы
  `lm_head` читаются уже на пределе памяти, ускорить можно только меньшим числом
  байт. FP8 без нового чекпойнта (патч `patches/gb10_fp8_side.py` с Flash-Next, тот
  же класс): `FP8_SIDE=1` (проекции GDN, внимания, PLE, общий эксперт),
  `FP8_HEAD=1` (головы, только с MTP), `FP8_DFLASH=1` (MLP драфтера DFlash2).
  По умолчанию выключено; с потерями, проверять HumanEval
  (`./scripts/run-humaneval.sh` в корне репозитория).
- Замер FP8 (24 декабря, NVFP4, один поток): DFlash2 + `FP8_SIDE=1 FP8_DFLASH=1` —
  134,2 / 49,0 / 68,3 ток/с (код / русский / английский, +17–24%); MTP 3/1/4 +
  `FP8_SIDE=1 FP8_HEAD=1` — 128,8 / **83,0** / **87,2** (+35–38%). MTP с FP8 теперь
  лучший вариант для всего: самый быстрый текст на этой машине и код почти как у
  DFlash2. HumanEval с MTP + FP8 без мышления: 93,9% (154/164), уровень 27B
  (93,9–95,1%); с мышлением (`think`) 97,6% (160/164), 98,2% без одной обрезанной на
  16 384 токенах, ~515 токенов на задачу, 6,7 минуты (у 27B 97,0% за 19 минут).
  Прогон без FP8 для сравнения ещё не делали.
- FP8 KV и окно 262K (`KV_DTYPE=fp8_e4m3 CONTEXT_LENGTH=262144`): `bench/needle.py`
  нашёл 8 фактов из 8 на 252 806 токенах (глубина 5–95%), префилл ~3 150 ток/с;
  пул KV вмещает ~1,27 млн токенов, то есть ~5 потоков по 254K. Бюджет на
  размышление (`"custom_params": {"thinking_budget": N}`, `bench/think_budget.py`)
  соблюдается и с MTP: 128 → 129 токенов, 0 → 1; после обрезки модель
  доразмышляет в ответе, так что бюджет сокращает блок размышления больше, чем
  ответ целиком. Декод с FP8 KV 125,2 / 84,1 / 87,5 — вровень с BF16, поэтому FP8 KV
  и окно 262K теперь по умолчанию (в обеих линиях Qwen4).
- Префилл (24 декабря): эксперты MoE на FP4 тензорных ядрах (`MOE_BACKEND=flashinfer_cutlass`,
  W4A4 вместо Marlin) и FP8 W8A8 для плотных слоёв на префилле (`FP8_SIDE_PREFILL=w8a8`): 8K / 32K /
  100K — 4 527 / 4 645 / 4 207 ток/с против 3 520 / 4 036 / 3 666 (+15–29%), декод тот же,
  HumanEval с мышлением 96,3% (97,5% без двух обрезанных) против 97,6% — в пределах шума.
  С тех пор это умолчание для NVFP4 без адаптера; `MOE_BACKEND= FP8_SIDE_PREFILL=marlin` —
  прежний вариант.

### 4.11g. Qwen4 35B-A3B без Docker (SGLang 1.0.1)

SGLang 1.0.1 (22 декабря) — первый релиз с Qwen4, в его кукбуке есть DGX
Spark. Профиль `models/qwen4-35b.sh` ставит его нативно, как остальные
профили, в свой venv; папки с весами те же, что у Docker-линии.

```bash
scripts/test-qwen4-profile.sh       # профиль на заглушках
./serve.sh qwen4-35b install        # SGLang 1.0.1 в venv-sglang-1.0.1
./serve.sh qwen4-35b                # NVFP4 + FP8-хуки, MTP 3/1/4, флаги sojufx; "qwen4-35b" на :8888
STRATEGY=dflash2 ./serve.sh qwen4-35b   # драфт DFlash2 (для чистого кода)
python3 bench/perf.py --only decode decode-ru decode-en
```

- По умолчанию NVFP4 от RadixArk (с новой головой MTP), MTP 3/1/4 и FP8 для
  BF16-слоёв и голов (`FP8_*=auto`, как в Docker-линии); `WEIGHTS=nvidia|fp8`, `STRATEGY=dflash2|off`, те же ручки флагов, что у Docker-линии;
  `LORA="имя=/путь"` (патч размерностей LoRA — import-хук `patches/gb10_qwen4.py`).
- CUDA: 1.0.1 стоит на PyTorch 2.15 для CUDA 13.4, а тому нужен nvJitLink
  не ниже 13.2, поэтому этот профиль ставится без удержания CUDA 13.0 и с
  индексом cu134. Драйвер остаётся 580 (CUDA 13.0): PyTorch на CUDA 13.4 на
  нём уже работал (`vllm-ling/`), JIT-ядра собираются nvcc 13.0 с хоста.
  Упасть может код, который компилируется в PTX новее драйвера
  (`cudaErrorUnsupportedPtxVersion`): это покажет первый запуск.
- Нужен `python3.12-dev` (Python.h для Triton), в DGX OS его нет:
  `sudo apt install python3.12-dev build-essential`.
- Работает на драйвере 580 (24 декабря): PyTorch на CUDA 13.4, JIT-ядра собраны
  nvcc 13.0 с хоста, ошибок PTX нет. Скорость (один поток, без размышлений):
  DFlash2 — 98,5 / 40,2 / 56,8 ток/с (код / русский / английский), MTP 3/1/4 —
  88,6 / 58,5 / 61,4. Docker-образ на тех же весах и флагах быстрее: на коде с
  DFlash2 на 14% (1.0.1 принимает меньше токенов черновика: ~4,3 против ~5,2 при
  том же времени раунда), с MTP на 3–5%. Разрыв с sojufx версия SGLang не
  объясняет.

### 4.12. DeepSeek-V4.1-Flash-1017 на двух Spark (TensorFold)

Большая модель DeepSeek в квантовании EXL3 2.9 бит: 196 ГиБ весов плюс
189 ГиБ Engram-таблиц, которые читаются с NVMe. Работает сразу на **обеих**
машинах (TP=2 по кабелю ConnectX-7), контекст 1M. Движок — TensorFold
(Python-ветка) с портом V4.1 от bertholomus, из форка Elevatormusic: там
добавлены принудительные вызовы инструментов, JSON schema и regex вместе со
спекулятивным декодом, изоляция ошибок. Это рецепт Elevatormusic
(Apache-2.0), переложенный под наш проект: настройки в `config.sh` вида
`${VAR:-default}`, запуск — `./serve.sh`. Подробно —
[`tensorfold-dsv41/README.md`](tensorfold-dsv41/README.md).

По рецепту (у нас пока не мерили): декод 92 ток/с на коде и 57 на тексте,
до 4 запросов разом (140 ток/с суммарно), префилл ~2 000–2 200 ток/с до 128K,
промпт на 1M — 13.6 минуты до первого токена. Качество ответов рецепт не
проверяет. Обе машины заняты целиком: никакой другой модели рядом ни на
одной из них.

```bash
cd tensorfold-dsv41
cp config.local.sh.example config.local.sh   # адреса CX7, RDMA-устройства, ssh на вторую машину
./download.sh              # ~400 ГБ, докачивается; sha256; копия на вторую машину (или вручную, ниже)
./patch-template.py --worker   # шаблон чата по закреплённому коммиту + правка
./build.sh                 # образ движка, копия на вторую машину (~10 мин)
./host-tuning.sh           # один раз, sudo на обеих: без swap, sysctl памяти, earlyoom; --undo откатывает
../scripts/mem-prep.sh sudoers 10.100.80.2    # один раз (адрес второй машины): память перед стартом без пароля, раздел 5
./serve.sh                 # проверки, ранг 0 здесь, ранг 1 там; первый старт ~15 мин, дальше 2–4
./verify.sh                # пять настоящих запросов
./stop.sh                  # остановить оба ранга, логи — в logs/
MAX_RUNNING=2 ./serve.sh   # параметры — как у наших serve.sh (config.sh)
```

**Веса вручную** — две обычные папки `hf download`, как у остальных моделей:
их удобно качать по отдельности и переносить на вторую машину копированием.

```bash
HF=~/spark/venv/bin/hf
# веса EXL3 2.9 бит (196 ГиБ, 43 шарда)
$HF download LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw --revision afc7aa0aab98ee735c0f54e0a122019af1ac08f1 \
  --exclude 'assets/*' --local-dir /models/LibertAIDAI/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw
# Engram-таблицы (189 ГиБ: два шарда базового репозитория, индекс, config.json)
$HF download deepseek-ai/DeepSeek-V4.1-Flash-1017 --revision 1bae0e1088993b9b82de08f59de5be5a34e42170 \
  model-00047-of-00048.safetensors model-00048-of-00048.safetensors model.safetensors.index.json config.json \
  --local-dir /models/deepseek-ai/DeepSeek-V4.1-Flash-1017-engram
cd tensorfold-dsv41 && ./download.sh verify   # sha256 всех 53 файлов по списку автора (~385 ГиБ чтения)
```

На вторую машину — те же пути (`cp -a`, `rsync`, диск), там тоже
`./download.sh verify`. Шарды Engram весят ~101 ГБ: файлы больше 50 ГБ хаб
отдаёт только через `hf_xet`, которому на Spark может не хватить памяти —
качайте, пока модели не запущены. Если `hf download` откажется,
`./download.sh engram` скачает те же файлы в ту же папку через `curl` с
докачкой. Шаблон чата `./patch-template.py --worker` кладёт в папку весов;
`preflight.sh` проверяет его sha256.

Оба ранга по умолчанию закреплены на быстрых ядрах Cortex-X925
(`CPUSET=5-9,15-19`, как у нашего `serve.sh`; `preflight.sh` сверяет их с
частотами на обеих машинах). Автор рецепта подозревал, что его медленные
прогоны (на 10–20%) — это главный поток на медленном ядре; `CPUSET=` для
сравнения запускает как у автора.

`host-tuning.sh` меняет настройки памяти системы целиком: они действуют и для
SGLang-профилей, пока не сделать `--undo`. У earlyoom пороги становятся 1 и
0.5 ГиБ (SIGTERM и SIGKILL). Никогда не делайте `docker exec` в ранг, пока он
работает. Не останавливайте дисплейный менеджер на Spark: на машинах автора
это выключило узел.

---

### 4.13. DeepSeek-V4.1-Flash-1017 на двух Spark (настроенный vLLM)

Та же модель и те же две папки весов, что в 4.11, но другой движок: vLLM от
sudoingX (22 патча и плагин для EXL3) с доработкой styles01 под выпуск 1017,
из их готового образа на GHCR (дайджест закрепляется в `image.lock`).
Подробно — [`vllm-dsv41/README.md`](vllm-dsv41/README.md). Адреса пары
берутся из `tensorfold-dsv41/config.local.sh`, порт 8888 и имя модели те же,
что у TensorFold, так что клиенты и `bench/` не меняются. Одновременно
работает только один из двух.

По их замерам (у нас пока не мерили), тем же клиентом `kit_bench`, что у
TensorFold: код 88–94 ток/с, текст 49–52, структурированный вывод 106–127.
Против TensorFold: код наравне, текст и JSON медленнее на 10–15%, контекст
262K вместо 1M, 2 запроса вместо 4. Зато картинки у них проверены.

```bash
cd vllm-dsv41
./pull.sh          # образ на обе машины, дайджест — в image.lock (закоммитьте)
./repack.sh        # дерево для движка на обеих машинах из папок весов (секунды, жёсткие ссылки)
./serve.sh         # проверки, ранг 1 на второй машине, ранг 0 здесь; ~13 мин
./status.sh / ./stop.sh
MAX_NUM_SEQS=1 GPU_UTIL=0.88 ./serve.sh   # параметры — как у наших serve.sh (config.sh)
```

**Перепаковка.** Движку нужен свой вид чекпойнта: другой `quant_method`, план
с черновой моделью, Engram-таблицы в общем индексе. `repack.py` — их скрипт с
двумя исправлениями: оригинал через жёсткие ссылки переписывал `config.json` и
индекс в папке Engram (от них зависит TensorFold и проверка sha256) и падал на
папке `.cache` от `hf download`. Наша версия строит то же дерево, исходные
папки не трогает.

**Таблица глубины черновика.** Глубина DSpark выбирается на каждом раунде по
таблице стоимости раунда (`ROUND_MS`). Таблица, снятая на чужой машине,
занижает глубину: у них структурированный вывод падал со 127 до 106 ток/с.
Переснять на своей паре:

```bash
DEPTH_PROBE=1 ./serve.sh && python3 depth-sweep.py   # печатает ROUND_MS=...
./stop.sh && ROUND_MS=<таблица> ./serve.sh           # или в config.local.sh
```

---

### 4.14. GLM-5.3-Flash на двух Spark (TensorFold)

Рецепт MiaAI-Lab (TensorFold 0.6.0 и 123 патча, Apache-2.0): эксперты в EXL3
4 бита, остальное BF16, черновик DFlash2, контекст 1M, картинки. Мы не
копируем его код, а держим их репозиторий на закреплённом коммите
(`KIT_COMMIT`) и запускаем их скрипты с нашими адресами пары, папкой весов и
портом 8888. Подробно — [`tensorfold-glm53/README.md`](tensorfold-glm53/README.md).

По сравнению LimeChain на одном железе (у нас пока не мерили): один короткий
запрос 114 ток/с (текст 50, код 70 без рассуждений), 8 запросов — 528 суммарно,
префил 128K — ~1700 ток/с. vLLM с NVFP4 на тех же машинах: 37 и 185. Нужно
~205 ГБ диска и ~110 ГиБ свободной памяти на каждой машине, поэтому вместе с
DeepSeek не запускается.

```bash
cd tensorfold-glm53
./setup.sh                    # один раз: их репозиторий, образ на обе машины, веса (~176 ГБ) и копия на вторую
./serve.sh                    # первый старт ~10 мин, дальше меньше минуты
./status.sh / ./stop.sh
PARALLEL=8 ./serve.sh restart # 8 запросов: так у LimeChain в работе (минимум памяти ~7 ГиБ на head)
```

Черновик DFlash2 — под CC BY-NC-ND 4.0, только некоммерческое использование.
`DRAFTER=mtp` — встроенная MTP-голова: медленнее и по одному запросу.
Уровень рассуждений по умолчанию `EFFORT=high`: у LimeChain с ним вызовы
инструментов 40/42 против 36/42 на «max» (их значение по умолчанию).

Веса лежат в кэше Hugging Face (`/models/huggingface`), один путь на обеих
машинах. Скачать вручную или перенести на другую машину:

```bash
HF_HOME=/models/huggingface hf download Mia-AiLab/GLM-5.3-Flash-EXL3-4bpw-TensorFold \
  --revision 078455ffe6472f9a52fbc1139f58b9db2881b25c
HF_HOME=/models/huggingface hf download incoai/GLM-5.3-Flash-DFlash2 \
  --revision bf582e4eacc1810f76656d1811693ff6c6737d2a
rsync -a /models/huggingface/hub/models--Mia-AiLab--GLM-5.3-Flash-EXL3-4bpw-TensorFold \
  /models/huggingface/hub/models--incoai--GLM-5.3-Flash-DFlash2  вторая-машина:/models/huggingface/hub/
```

---

### 4.15. Qwen3.8-Flash-Next в int4 AutoRound на vLLM (Docker)

Рецепт, который вы долго использовали (blazux → Saren-Arterius → ваша копия,
Apache-2.0), теперь в `vllm-flash-ar/` и запускается как остальные серверы
проекта. Подробно — [`vllm-flash-ar/README.md`](vllm-flash-ar/README.md).

- **Веса:** эксперты в int4 от Intel (AutoRound, ядра GPTQ-Marlin),
  lm_head в int8, боковые слои в FP8, таблица n-грамм в FP8 читается с NVMe
  через `mmap`. В памяти ~68 ГиБ.
- **Что умеет сверх нашего SGLang-профиля** `qwen3.8-flash-next`:
  исправленный кэш префиксов, закрепление длинного системного промпта
  (`PIN_PROMPT`: его KV не вытесняется никаким трафиком), детерминированный
  top-k в разреженном внимании, сайдкар Prometheus с метриками таблицы.
- **Скорость** (замеры рецепта): 65.8 ток/с на одном потоке (как наш SGLang),
  259 суммарно на 8 потоках (у SGLang 212–224), префил 2100–2300 ток/с (у
  SGLang 1450–1660). HumanEval без размышления 96.3% (у SGLang 97.6%).

```bash
cd vllm-flash-ar
./build.sh                 # образ: официальный vLLM для Flash-Next + патчи рецепта
./download.sh              # готовый чекпойнт (~67 ГиБ) и таблица (~49 ГиБ), закреплённые ревизии
./serve.sh                 # проверки, подготовка памяти, контейнер, ждёт, пока API ответит
./status.sh / ./stop.sh
MTP=2 SEQS=16 ./serve.sh   # любые параметры из config.sh
GB10_METRICS_PORT=18400 python3 ../bench/perf.py
python3 ../bench/consistency.py
```

**Что изменилось при переносе** (подробно — в README папки):

- **Патчи парсера инструментов 12–13 от blazux** — для этого же базового
  образа: пример вызова в блоке кода больше не превращается в вызов,
  съедающий остаток ответа. Нужно пересобрать образ (`./build.sh`); на
  старом образе запуск об этом предупреждает.
- **Порт 8888** и имя модели `qwen3.8-flash-next`; старое имя `qwen` тоже
  принимается. Старые клиенты на порту 8000 — `PORT=8000` в `config.local.sh`.
- **`RESTART=no`** по умолчанию: контейнер не поднимается сам после
  перезагрузки, как и остальные серверы проекта. Если это единственный
  сервер на машине, `RESTART=unless-stopped` в `config.local.sh` вернёт
  прежнее поведение.
- **Новые настройки:** `BATCHED_TOKENS` (чанк префила, был жёстко 8192),
  `MARLIN_ATOMIC_ADD` (был всегда включён; влияет только на плотные
  Marlin-слои, MoE суммирует без атомиков всегда), `CPUSET`, `EXTRA_ENV`.
- **`DET_MOE_ALIGN=1`** (по умолчанию включён с 2026-11-01, патч 15 в README папки):
  детерминированная раскладка токенов по экспертам перед MoE. Три холодных
  прогона одного жадного промпта расходились уже в первом токене
  (`../bench/consistency.py`, 0.16–0.45 nats), а у CUDA-ядра
  `moe_align_block_size` порядок маршрутов внутри эксперта зависит от
  порядка `atomicAdd`. Идея и реализация — prestonlogan (Flint). С ним холодные
  прогоны и попадания в кэш совпали полностью (разница 0.0000 на 4K и 32K).
  `DET_MOE_ALIGN_MIN_TOKENS=auto` (SEQS × (1 + MTP) + 1, то есть 33) включает его
  только на шагах с префилом; декод остаётся на штатном ядре. Цены не видно:
  декод одного потока 66.4 против 65.4 ток/с без него, в потоках разница
  меняет знак от уровня к уровню (шум одного прогона). `DET_MOE_ALIGN=0`
  возвращает штатное ядро.
- **`IDLE_RELEASE_SEC=60`** (по умолчанию): после минуты без запросов движок
  отдаёт системе свободные блоки аллокатора PyTorch (`torch.cuda.empty_cache()`).
  На GB10 это оперативная память, которую PyTorch держит на уровне пика
  последнего большого запроса: после работы в несколько потоков с длинным
  контекстом — 8 ГиБ при ~2 ГиБ доступных и пороге earlyoom 1 ГиБ. Память
  CUDA-графов не трогается; в `docker logs` — строка о каждом возврате.
  Отдельно: в простое сервер теряет ~7 МиБ в минуту вне аллокатора PyTorch
  (2026-11-02; причина пока не найдена, без сервера не течёт).
  `../scripts/mem-watch.sh` показывает и это, и память GPU по процессам.
- **Сторож `WATCHDOG=1`** (по умолчанию выключен): `./serve.sh` запускает
  `./watchdog.sh` в фоне, `./stop.sh` его останавливает. Он перезапускает
  сервер, когда доступной памяти меньше `WATCHDOG_MIN_AVAIL_MB` (2048) **и**
  `WATCHDOG_IDLE_MIN` (5) минут не было запросов (по `/metrics` vLLM, ещё раз
  перед остановкой); не чаще раза в `WATCHDOG_COOLDOWN_MIN` (60) минут.
  Остановленный сервер не поднимает; если перезапуск не удался — выключается.
  Перезапуск стоит кэша префиксов и ~5 минут. Порог должен быть выше порога
  earlyoom (1 ГиБ после `host-tuning.sh`, ~8 ГБ без него — тогда ~10240).
  Лог: `~/.cache/gb10/vllm-flash-ar-watchdog.log`; `./watchdog.sh` можно
  запустить и вручную, на переднем плане.
- **Русский словарь черновика `DRAFT_VOCAB=ru`** (по умолчанию с 2026-11-22, без
  пересборки образа): штатный набор на 65 536 токенов собран по английскому тексту
  и коду и покрывает только 47–54% токенов русской прозы. Токен вне набора черновик
  предложить не может. В `ru` 16 384 русских токена заменили редкие английские,
  размер тот же. Замер на GX10 (MTP=4): русская проза **50.2 ток/с против 29.4**
  (+71%; черновик угадывает 40% против 13%), код 79.6 против 80.1 — в пределах
  разброса. `ru-wide` (штатный набор плюс русские токены, 81 920) на русском не
  лучше, а код медленнее (77.3). Вернуть прежний: `DRAFT_VOCAB=1 ./serve.sh`.
  Проверка: `python3 ../bench/perf.py --only decode decode-ru` (раздел 2b — русская
  проза).
- **Голова черновика в int8** (с 2026-11-03, при `DRAFT_VOCAB=1`): срез на
  65 536 строк теперь хранится в int8 и считается тем же ядром Marlin, что и
  голова основной модели, — 160 МиБ на проход черновика вместо 320 в bf16.
  Декод одного потока 69.7 против 66.4 ток/с (+5%), принятие черновика то же
  (84%): логиты на срезе совпадают с логитами основной головы. Прежний bf16 —
  `DRAFT_HEAD=bf16`.
- **`HC_FP8=1`** (по умолчанию включён с 2026-11-03, патч 16 в README папки):
  проекции hyper-connections (сжатие и расширение, ~98 пар за шаг, ~7 мс из ~50)
  хранятся в FP8 с масштабом на строку и считаются своим ядром Triton — вдвое
  меньше байт. Тот же рецепт, что `FP8_HC` в профиле SGLang. Декод 74.5 против
  69.7 ток/с, HumanEval 96.3% в обоих случаях, `consistency.py` без расхождений,
  префилл в пределах разброса (его разброс задаёт память хоста: медленный
  замер — тот, где хост уходил в своп). Ответы немного отличаются от BF16;
  `HC_FP8=0` возвращает BF16. Ядро против cuBLAS на GPU:
  `docker run --rm --gpus all --entrypoint python3 -v "$PWD/src:/w:ro" qwen38-flash-dgx /w/bench_fp8_rowwise_gpu.py`.
- **`ABLATE=1`** (выключено по умолчанию, патч 17 в README папки): абляция
  направления отказа на лету, тот же ключ и те же векторы Mambavtt, что у
  SGLang-профиля `qwen3.8-flash-next`. Нужен пересобранный образ (`./build.sh`) и
  векторы (один раз: `hf download Mambavtt/qwen3.8-flash-next-refusal-ablation-vectors
  --revision 7b009deb2d3f21c5bb199366cb39e3ed129b4207 --local-dir
  /models/qwen3.8-flash-next-refusal-ablation-vectors`), затем
  `ABLATE=1 ./serve.sh`. Здесь направление вычитается из всего, что пишет в
  четыре потока модели (эмбеддинг, PLE, выходы внимания / GDN и MLP, вход и
  блоки MTP-черновика); в SGLang — из состояния после каждого слоя своим
  вектором: vLLM не собирает это состояние между слоями. Поэтому берётся одно
  общее направление: `ABLATE_SOURCE=mean` (по умолчанию; покрывает в среднем
  71% послойных векторов), `top2` / `top3` — два-три главных направления (85% /
  91%), следующий шаг, если отказы остаются; `ABLATE_MTP=0` — черновик без
  абляции (на ответы не влияет, только на угадывание). В логе
  `ABLATION ON ...`; без пересобранного образа или без файла векторов лаунчер
  не стартует. Замер 2026-11-19 (MTP=4): реальный запрос, на котором обычная
  модель отказывала, получил ответ; декод 79.3 ток/с (4.26 токена за шаг, 82%
  угадывания), 257 ток/с на 8 потоках, префилл в пределах разброса. Обычную
  модель при MTP=4 так же ещё не мерили, так что цена пока не известна.
- **Память хоста на длинном префилле** (разбираемся с 2026-11-03): PLE-таблица
  живёт в page cache, и уникальный промпт всегда дочитывает в неё строки, а
  свободно под нагрузкой ~5 ГиБ — ядро освобождает память прямо в потоке префилла
  и выталкивает в своп память движка; медленные промпты в замерах — ровно те, где
  это было. `../bench/perf.py --only prefill` теперь пишет по каждому промпту,
  куда ушла память (драйвер = выделения CUDA, page cache, anon), сколько ушло в
  своп и сколько секунд процессы ждали память; с `GB10_METRICS_PORT=18400` — ещё
  и рост аллокатора torch. Рычаги для сравнения: `NOSWAP=1` (контейнер без свопа,
  как у SGLang), `malloc_trim(0)` в простое (включён вместе с `IDLE_RELEASE_SEC`),
  `KV_BYTES=25g`. Подробности — README папки, «Long prefill and the host's memory».
- **Профиль по слоям:** `PROFILE=1 PROFILE_SHAPES=1 ./serve.sh`, затем
  `python3 ../bench/profile_decode.py` — время и скорость чтения весов (ГБ/с)
  по каждому слою; `--trace ФАЙЛ` перечитывает уже записанный трейс.
- **Humming** (ядра экспертов из JIT-библиотеки vLLM) проверен 2026-11-01 и
  убран: не быстрее Marlin и не детерминирован (делит сумму по K между блоками
  и складывает части атомиками в bf16). Подробности — README папки, «MoE kernels».
- **`--enable-prompt-tokens-details`:** в ответах видно, сколько токенов
  пришло из кэша префиксов.
- **`prepare.sh`:** относительные пути теперь работают (раньше он менял
  каталог до того, как их использовать); ревизии репозиториев Intel и Qwen
  закреплены.
- **Проверки проекта:** один сервер за раз (в обе стороны), подготовка
  памяти перед стартом, `build.sh` / `download.sh` / `prepare.sh` не
  работают рядом с занятым GPU.
- **Замеры:** копии наших `perf.py` / `longctx.py` / `common.py` убраны, есть
  `../bench/`; их `decode_bench.py`, `concurrency_bench.py`, `ppwatch.sh`
  остались.

Если настройки уже жили в старом `serve.sh` (пути, ключ, `PIN_PROMPT`),
перенесите их в `config.local.sh` (`config.local.sh.example`).

**Тот же Flash-Next на vLLM 0.34** (`vllm-flash-v034/`, испытание). У соседнего
рецепта (другие веса) переход с этой же сборки на 0.34 дал префилл +30–55% и вдвое
меньшую задержку хода агента. Папка запускает наши веса на выпуске 0.34 рядом с
`vllm-flash-ar`, ничего в нём не меняя: тот же порт 8000 и те же имена модели, работает
один из двух. Таблицу PLE 0.34 читает с диска сам; от нас — патч FP8-слоёв, int8-голова
и очищенная копия таблицы (~48 ГБ, один раз).

```bash
cd vllm-flash-v034
./build.sh && ./prepare.sh      # образ (~10 ГБ, закреплён по digest) и очищенная таблица
../vllm-flash-ar/stop.sh && ./serve.sh
python3 ../bench/perf.py --only decode decode-ru prefill
```

Этап 0 измерен (2026-11-22): префилл 2 488 / 2 659 / 2 742 / 2 649 ток/с на 2K /
8K / 32K / 101K против лучших 2 000 / 2 153 / 2 134 / 1 981 у `vllm-flash-ar` (+24–34%),
TTFT промпта на 101K 38 с вместо 53, остальные потоки на длинном префилле стоят не
дольше 2.5 с (было 6–11). Декод пока ниже: 68.8 ток/с на коде и 43.1 на русском против
79.6 / 50.2 — у этой дорожки ещё нет наших ускорений (срез головы черновика с русским
словарём, `HC_FP8`, абляция и др.): они переносятся по одному. Подробно —
[`vllm-flash-v034/README.md`](vllm-flash-v034/README.md).

Этап 1a измерен (2026-11-22): срез головы черновика (`DRAFT_VOCAB=ru`, `DRAFT_HEAD=int8`
по умолчанию, как в `vllm-flash-ar`) — тот же патч, он сам находит класс MTP и сигнатуры
Marlin в 0.34; словари берутся из `vllm-flash-ar/src/`. Декод 76.0 ток/с на коде и
**52.2** на русском (этап 0: 68.8 / 43.1; `vllm-flash-ar`: 79.6 / 50.2) — русский уже быстрее
основной сборки, код отстаёт на 4.5% при той же доле принятых черновиков: остаток — время
шага (проекции HC в BF16, этап 1b). `./serve.sh` после запуска печатает строку `draft head:
int8 GPTQ-Marlin ... 616 -> 162 MiB per draft step` и отказывается от `DRAFT_VOCAB` на
образе без хука. `DRAFT_VOCAB=0` — полная голова, как на этапе 0.

Этап 1b измерен (2026-11-22): проекции HC в FP8 (`HC_FP8=1` по умолчанию, тот же патч 16).
В 0.34 down-проекция HC идёт слитым BF16-ядром down+SiLU; переведённый в FP8 слой его
выключает и идёт обычным путём через FP8-GEMM. Декод 78.5 ток/с на коде (+3.3% к этапу 1a,
шаг 55.6 → 53.7 мс) и 50.8 на русском (в пределах разброса) — вровень с `vllm-flash-ar`
(79.6 / 50.2). `HC_FP8=up` — только up-проекции (слитое ядро down остаётся), `HC_FP8=0` —
BF16. `./serve.sh` после запуска печатает строку `hc fp8: ...` и предупреждает, если ядро
ушло на torch.

Полный `perf.py` с этапом 1 и абляцией (`ABLATE=1`, 2026-11-22): TTFT 120 мс, декод 79.8 / 49.3 ток/с (код / русский),
1/2/4/8 потоков 70.4 / 110.4 / 169.8 / 254.4 ток/с (основная сборка 64.0 / 106.9 / 163.5 /
256.6), префилл 2 319 / 2 505 / 2 602 / 2 556 ток/с (+16–29% к лучшему у `vllm-flash-ar`),
паузы потоков на длинном префилле 2.5 с. Без абляции (тот же день): декод 79.3 / 49.8, потоки
74.3 / 113.7 / 170.4 / 264.5 ток/с (+3–16% к основной сборке), префилл 2 520 / 2 832 / 2 753 /
2 637 ток/с (+26–33% к лучшему у `vllm-flash-ar`, вровень с этапом 0). Абляция стоит префиллу
3–12% и потокам 0–5% (около сотни проекций за проход, каждая — несколько отдельных ядер); одно
слитое ядро на проекцию сократило бы это, пока не сделано.

Этап 3a собран: исправления парсера tool calls (патчи 12–13 blazux), перенесённые руками на
парсер 0.34 (`src/patches/*.v034.patch`). `consistency.py` на этапах 1–2 показал ту же ошибку,
что была в основной сборке: пример вызова в ```` ```xml ```` или `<function=NAME>` посреди фразы
превращался в вызов, и остаток ответа терялся. На CPU: тесты парсера vLLM 0.34.0 и тесты blazux —
224 из 224 на исправленных файлах (исходный парсер 0.34 проваливает 45). Сборка образа сама
проверяет парсер (`src/check_tool_parser.py`).

Этап 3a проверен на сервере: раздел 1 `consistency.py` — все 6 случаев PASS (было 3 FAIL).
Этап 4 (остаток списка): перенесены сайдкар метрик и освобождение памяти в простое
(`IDLE_RELEASE_SEC=60`, `METRICS_PORT=18400`, как в основной сборке). Защита копирования
состояния mamba не нужна в прежнем виде: исправление гонки vllm#50729 в 0.34 уже есть.
Never-evict (в основной сборке выключен по умолчанию) — по запросу. Слитое ядро для абляции
сделано: каждая проекция — одно Triton-ядро (строка читается и пишется один раз) вместо трёх
отдельных операций; `ABLATE_FUSED=0` — старый путь для сравнения. Работает в обеих сборках. Замер на 0.34 с `ABLATE=1`: префилл 2 312 / 2 643 / 2 665 / 2 594
ток/с (было 2 319 / 2 505 / 2 602 / 2 556; без абляции ~2 550 / 2 845 / 2 740 / 2 637), потоки
71 / 114 / 168 / 253: от 8K вернуло 1.5–5.5%, но короткий промпт (−8%) и 8 потоков (−4%) не
сдвинулись — основная цена абляции не в байтах проекций.

Этап 3b: с одним `DET_MOE_ALIGN=1` ответы ещё расходились с первого токена; с `QSA_EXACT_TOPK=1`
холодный против холодного и попадание против попадания совпали побитово (gap 0.0000) — виноват
`persistent_topk` в QSA, в сборке 0.34 он всё ещё недетерминирован на GB10. Этап 3c собран:
быстрое детерминированное ядро @jschmied (`QSA_DET_TOPK=1`, по умолчанию) собирается в образе из
тех же исходников, что в основной сборке; если собрать не удалось, сервер берёт точный top-k и
пишет об этом в лог. Измерено: ядро собралось (nvcc CUDA 13.0 в базовом образе), `consistency.py`
без FAIL (холодный/холодный и попадание/попадание — gap 0.0000), префилл 2 577 / 2 858 / 2 721 /
2 636 ток/с — как со штатным ядром, детерминизм бесплатно.

Этап 3b собран: детерминизм. `DET_MOE_ALIGN=1` по умолчанию — порядок токенов по экспертам без
`atomicAdd` (патч 15 основной сборки; в основной сборке это была вся разница между запусками).
`QSA_EXACT_TOPK=1` — точный top-k для разреженного внимания вместо `persistent_topk`; пока выключен:
неизвестно, нужен ли он 0.34, а префилл он замедляет. Проверка: `consistency.py --only repeat`
с настройками по умолчанию, при расхождениях — ещё раз с `QSA_EXACT_TOPK=1`.

Этап 2 запущен и измерен (`ABLATE=1`, цифры выше): абляция направления отказа, как в `vllm-flash-ar` (`ABLATE=1 ./serve.sh`, те
же векторы Mambavtt и ручки `ABLATE_*`). В 0.34 две точки вставки другие: PLE-слой сам
возвращает сумму, поэтому добавка вычитается, проецируется и прибавляется обратно; у
черновика MTP два входа (`fc_hidden` и `fc_embedding`), проецируются оба. `./serve.sh`
печатает строку `ablation: ...` и отказывается стартовать без векторов или на старом образе.

---

## 5. Как выжать максимум из машины

**Память.**

- `MEM_FRACTION` (0.80 для большинства, 0.85 для Flash-Next) — не рычаг
  скорости, а устойчивости. При 0.85 и выше earlyoom может убить сервер
  (код `-15`, без трейсбека; `journalctl -u earlyoom`). Не отключайте
  earlyoom — лучше снизьте долю.
- Чтобы освободить ~1–2 ГБ: выключите графический рабочий стол
  (`sudo systemctl isolate multi-user.target`, обратно —
  `graphical.target`).
- Одна модель за раз: перед другой моделью остановите службу.
- **Настройки памяти хоста** (`./scripts/host-tuning.sh`): earlyoom на
  1 ГиБ вместо ~8 ГБ, сервер без swap, и профили 27B сами берут 0.85.
  Подробно — ниже, «Настройки памяти хоста».

**Параллельность.** `MAX_RUNNING` выставляйте по реальной нагрузке, а не «с
запасом»: каждый слот заранее занимает память под состояние GDN (у 27B это
5–6 слотов на запрос, ~0.07 ГиБ на слот).

**Длина драфта.** Чем больше `DRAFT_TOKENS`, тем быстрее один поток на
предсказуемом тексте (код) и тем хуже много параллельных потоков. Меряйте
под свою нагрузку: `perf.py` показывает и то и другое.

**Первая загрузка ядер.** `JIT_JOBS=2` в `serve.sh` ограничивает
параллельную компиляцию: при большем значении компиляторы убиваются по
памяти (`Ninja build failed`, код 137).

**Ядра процессора.** `CPUSET=5-9,15-19` закрепляет сервер на быстрых
ядрах Cortex-X5; пустое значение отключает привязку.

**Точность GDN** (необязательно). Патч из апстрима SGLang держит коэффициент
beta гибридного внимания во float32 вместо BF16 — на префилле всех гибридных
моделей здесь. Скорость не меняет, ответы — может, слегка:

```bash
~/spark/venv-sglang-0.5.20/bin/python scripts/patch-sglang-gdn-precision.py           # применить
~/spark/venv-sglang-0.5.20/bin/python scripts/patch-sglang-gdn-precision.py --revert  # откатить
```

Правит файлы в venv, только если они совпадают со стоковыми 0.5.20 по
sha256. После переустановки SGLang — применить заново.

**Температура.** На длинных prefill (32K+) GPU доходит до 79–87 °C. Это
в пределах нормы: `nvidia-smi -q -d TEMPERATURE` показывает в
`GPU T.Limit Temp` запас до собственного предела GPU (он сокращается
быстрее, чем растёт температура: на 101K префиле Flint — 8 °C при 81 °C),
счётчики
термального троттлинга на наших Spark — нули. Частоту под нагрузкой
ограничивает бюджет мощности SoC (SW Power Cap), а не температура; perf.py
показывает запас до T.Limit и предупреждает, когда он меньше 5 °C.
Свободное место вокруг корпуса всё равно полезно.

**Сравнение вариантов.** Разброс между перезапусками ~8% на одном потоке;
выигрыш меньше этого перепроверяйте на новом старте. Температура 0 тоже не
даёт побитово одинаковых ответов: ±2 задачи HumanEval — это шум.

### Настройки памяти хоста

Необязательно, но рекомендуется. Один раз на машине:

```bash
./scripts/host-tuning.sh --check   # текущие значения против наших, ничего не меняет (без sudo)
./scripts/host-tuning.sh           # применить (sudo); повторный запуск даёт тот же результат
./scripts/host-tuning.sh --undo    # вернуть то, что было до первого запуска
```

После применения перезапустите сервер (Ctrl-C и `./serve.sh` или
`sudo systemctl restart gb10-sglang`).

Что меняется:

| Что | Было (по умолчанию) | Станет |
|---|---|---|
| `vm.swappiness` | 60 | 10 |
| `vm.compaction_proactiveness` (фоновое уплотнение памяти) | 20 | 0 |
| `vm.extfrag_threshold` | 500 | 500 |
| `vm.min_free_kbytes` | задаётся при загрузке | 1 ГиБ |
| `vm.watermark_scale_factor` | 10 | 50 |
| earlyoom | ~8 ГБ, убивает самый большой процесс | 1 / 0.5 ГиБ (SIGTERM / SIGKILL), сначала сервер (`sglang::scheduler`, python, tensorfold, llama-server, vLLM), никогда sshd, systemd, dockerd и графику |
| swap для SGLang | разрешён | выключен |
| `MEM_FRACTION` у профилей 27B | 0.80 | 0.85 (KV ~1.15M токенов, четыре сессии по 262K вместо трёх) |

Значения sysctl записываются в `/etc/sysctl.d/99-gb10.conf`, прежние —
в `/var/lib/gb10-host-tuning/`, настройки earlyoom — в
`/etc/default/earlyoom` (старый файл сохраняется как `.pre-gb10`).

**Как выключается swap.** При ручном запуске `./serve.sh` поднимает SGLang в
пользовательском scope с `MemorySwapMax=0` (параметр `NOSWAP`, по умолчанию
`auto`). Это включается само, когда тюнинг применён. Перед этим
проверяется, что ограничение на этой машине действительно работает, иначе
печатается предупреждение. Что вышло, видно в строке `memory` при старте.
Служба `gb10-sglang` (`scripts/install-service.sh`) и так работает без swap.
`NOSWAP=0` запускает как раньше.

**Поведение и проверки.**

- Если применение сорвалось на полпути, машина откатывается в исходное
  состояние.
- `scripts/test-host-tuning.sh` прогоняет скрипт на заглушках `sysctl` и
  `systemctl`, ничего не меняя в системе (16 проверок).
- `./scripts/00-check-host.sh` показывает, применён ли тюнинг.
- Строки префилла в `bench/perf.py` показывают, сколько раз ядро
  останавливало поток на уплотнение и освобождение памяти и сколько ушло в
  swap (`vm: ...`).

**Что это даёт на деле** (A/B на 27B, по три полных прогона без и с,
`results/RESULTS.md`, «Host tuning»): префилл не изменился — SGLang берёт
всю память при старте, и ядро не останавливалось и без настройки. Выигрыш —
в устойчивости: earlyoom больше не убивает сервер при 0.85, сервер не
уходит в swap, а при нехватке памяти earlyoom снимает сервер, а не ssh. У
рецепта DeepSeek на двух Spark (Engram-таблицы читаются через страничный
кэш) медленных кусков префилла стало 2 из 248 вместо 46; для него есть свой
`tensorfold-dsv41/host-tuning.sh` с теми же значениями.

Настройки общие для всей машины: действуют для всех профилей, vLLM и
llama.cpp, пока не сделать `--undo`.

### Память перед стартом и копирование рядом с сервером

```bash
./scripts/mem-prep.sh sudoers            # один раз (спросит пароль): две записи ниже — без пароля
./scripts/mem-prep.sh sudoers 10.100.80.2   # то же здесь и на второй машине пары
./scripts/mem-prep.sh status [worker]    # свободная память, сколько её в блоках от 2 МиБ, аптайм
./scripts/mem-prep.sh idle [worker]      # код 1 и что именно, пока на GPU что-то работает
./scripts/mem-watch.sh [секунды] [сколько]  # строка в минуту: доступно, кэш, грязные, кучи, своп, память GPU, 5 крупнейших процессов
```

**Кто съел память.** earlyoom пишет, сколько памяти оставалось, когда он
сработал, но не кто её забрал. `scripts/mem-watch.sh` раз в минуту пишет
строку в `~/.cache/gb10/mem-watch.log` (в фоне: `nohup scripts/mem-watch.sh
>/dev/null 2>&1 &`). По строке, где `avail` упал, видно, что выросло:
`anon` — куча какого-то процесса, `dirty` — запись на диск, `cache` —
страничный кэш, `other` — то, что держит драйвер GPU (выделения CUDA сервера
не видны ни в чьём RSS). Список процессов в конце строки скажет, кто.

**Перед каждым стартом.** Все наши серверы (`./serve.sh`, `vllm-b12x/`, `sglang-inkling/`, `vllm-inkling/`, `vllm-ling/`, `vllm-ernie/`, `vllm-flash-ar/`, `vllm-flash-v034/`,
`tensorfold-dsv41/`, `vllm-dsv41/`, `tensorfold-glm53/`, `llamacpp/`), если
GPU свободен, сбрасывают страничный кэш и уплотняют свободную память, у пар
— на обеих машинах. В выводе при старте появляется строка: сколько памяти
свободно и сколько из неё в блоках от 2 МиБ. `MEM_PREP=0` — не трогать.

Зачем (замеры sudoingX, рецепт DeepSeek для двух Spark):
- выделения памяти CUDA на GB10 не вытесняют страничный кэш: 67 МБ не
  выделились при 45 ГБ «available»;
- за несколько дней аптайма свободная память дробится, и задача на GPU шла
  в ~2 раза медленнее, чем на соседней машине; на 16 загрузках одного
  сервера декод был тем быстрее, чем больше свободных блоков от 2 МиБ было
  при старте;
- сброс и уплотнение при свободном GPU занимают меньше секунды.

Возможно, отсюда и наш разброс ~8% между загрузками (`results/RESULTS.md`).
Чтобы это проверить, `bench/perf.py` теперь печатает в заголовке свободную
память, долю в блоках от 2 МиБ, аптайм и то, что было при старте сервера.
Фоновое уплотнение во время работы (`vm.compaction_proactiveness=0`) остаётся
выключенным: это разовое действие до старта.

Для сброса и уплотнения нужен sudo без пароля на две команды
(`tee /proc/sys/vm/drop_caches` и `tee /proc/sys/vm/compact_memory`):
`mem-prep.sh sudoers` кладёт ровно это правило в
`/etc/sudoers.d/gb10-mem-prep`, `sudoers --undo` убирает. Без него старт
идёт как раньше, строка памяти это пишет.

**Не копировать рядом с сервером.** У sudoingX Spark наглухо зависал (ни ssh,
ни ping) при копировании 25 ГБ рядом с задачей на GPU. Поэтому загрузки,
скачивание образов и копирование (`tensorfold-dsv41/download.sh`,
`build.sh`, `vllm-dsv41/pull.sh`, `vllm-b12x/pull.sh`, `sglang-inkling/pull.sh`, `vllm-inkling/pull.sh`, `vllm-ling/pull.sh`, `vllm-ernie/build.sh`,
`vllm-flash-ar/build.sh`, `download.sh`, `prepare.sh`,
`tensorfold-glm53/setup.sh`, `./serve.sh install`, `llamacpp/build.sh`)
отказываются работать, пока на GPU любой из затронутых машин что-то
запущено, и говорят что. `ALLOW_BUSY_GPU=1` — всё равно продолжить.
`hf download` вручную — тот же риск: сначала остановите сервер.
`scripts/test-mem-prep.sh` проверяет скрипт на заглушках (17 проверок).

---

### Новая версия SGLang

Каждая версия SGLang ставится в свой venv (`~/spark/venv-sglang-<версия>`)
рядом со старой, которую обновление не трогает. Откат — вернуть номер
версии. Профиль выбирает версию переменной `SGLANG_VERSION`.

```bash
sudo systemctl stop gb10-sglang                         # если работает служба
SGLANG_VERSION=0.5.21 ./serve.sh qwen3.8-27b install    # новый venv + lock-файл (~10 ГБ)
SGLANG_VERSION=0.5.21 ./serve.sh qwen3.8-27b            # пробный запуск
python3 bench/perf.py                                   # сравнить с замерами на 0.5.20
```

- `install` при первом запуске для новой версии сам разрешает зависимости
  (CUDA остаётся 13.0) и пишет `requirements/sglang-<версия>-aarch64-py312.txt`.
  Этот файл стоит закоммитить, когда версия прошла проверку.
- Переходить на новую версию по умолчанию (`SGLANG_VERSION` в профиле)
  стоит только после того, как модель на ней запустилась, ответила связно
  и не стала медленнее. Проверять каждую модель отдельно.
- Наши патчи (`GB10_*`) написаны под 0.5.20 и сами проверяют код SGLang:
  если что-то не совпадает, сервер останавливается с сообщением, какой
  патч выключить. Молча неправильно они не работают.
- Перед первым запуском на новой версии ядра компилируются заново —
  первый старт долгий: Flash-Next на 0.5.21 стартовал 31 минуту вместо ~10.
- Если профилю нужны пакеты сверх SGLang, он перечисляет их в
  `EXTRA_PACKAGES`, и `install` ставит их, не сдвигая версии из lock-файла
  (так MiMo получает `torchcodec`, которого SGLang на aarch64 не ставит).
- Патч точности GDN нужно применить и в новом venv (его python).
- Старый venv удаляется вручную, когда он больше не нужен:
  `rm -rf ~/spark/venv-sglang-0.5.20` (~8 ГБ).

## 6. Измерения и проверка качества

Все скрипты берут адрес из `GB10_BASE_URL` (по умолчанию
`http://127.0.0.1:8888/v1`), модель — из `/v1/models`.

```bash
python3 bench/perf.py                    # TTFT, один поток, 1–18 потоков, prefill до 101K
python3 bench/perf.py --only decode      # только один поток (код)
python3 bench/perf.py --only decode decode-ru  # один поток: код и русская проза (раздел 2b)
python3 bench/perf.py --only interference  # декод других потоков, пока идёт префилл промпта ~32K
python3 bench/longctx.py                 # несколько длинных контекстов разом
python3 bench/profile_decode.py          # куда уходит шаг декода (по группам ядер)
python3 bench/profile_decode.py --prefill 16384  # то же для префилла промпта ~16K
python3 bench/consistency.py             # примеры вызовов инструментов, детерминизм, кэш префиксов
../scripts/run-humaneval.sh              # HumanEval без размышления
../scripts/run-humaneval.sh think-medium # с размышлением medium
```

HumanEval (`scripts/run-humaneval.sh` в корне репозитория) запускает
сгенерированный моделью код в изолированном контейнере, поэтому ему нужен
Docker; задачи он скачивает сам при первом запуске.

Для llama.cpp: `GB10_BASE_URL=http://127.0.0.1:8889/v1 python3 bench/perf.py`.

**Сравнить две модели на своих вопросах** (например, Meerkat-TRIZ и
исходную Qwen) — `bench/answers.py`: собирает ответы с каждого сервера и
кладёт их рядом в один Markdown-файл.

```bash
python3 bench/answers.py collect questions.jsonl --out runs/a.jsonl     # сервер с моделью A
python3 bench/answers.py collect questions.jsonl --out runs/b.jsonl     # перезапуск с моделью B
python3 bench/answers.py compare runs/a.jsonl runs/b.jsonl > compare.md
```

Понимает JSONL с `messages`, `conversations`, Alpaca
(`instruction`/`input`/`output`), `question`/`answer` и просто строки.
`--thinking --effort medium` — с размышлением.

**Проверка правильности ответов** — `bench/consistency.py` (по мотивам
blazux/qwen3.8-Flash-DGX, где всё это нашли сломанным у Qwen3.8 на vLLM).
Работает с любым нашим сервером:

1. **Синтаксис вызова как текст.** С переданными инструментами модель
   повторяет блок ```` ```xml ```` с примером вызова и строку с
   `<function=NAME>` посреди фразы, потом `DONE`. Оба должны вернуться
   текстом, без вызова, в потоке и без. Контроль — «погода в Париже» —
   должен вернуться настоящим вызовом `get_weather`.
2. **Тот же жадный запрос ещё раз:** холодный, два попадания в кэш, снова
   холодный (после сброса кэша, а на vLLM — со своим `cache_salt`: те же
   токены без переиспользования), на 4K и 32K (гибридные модели кэшируют
   состояние только на границах блоков: у vLLM на Flash-Next — каждые 1600
   токенов, так что на ~2K попадания нет). Сравниваются текст и топ-5
   вероятностей первого токена. «Холодный против холодного» разошлись —
   недетерминированные ядра; «холодный против кэша» с другим первым
   токеном — кэш восстанавливает не то состояние; маленький разрыв и
   расхождение ближе к концу — численные мелочи.

Стоковый парсер `qwen3_coder` в SGLang (0.5.20–0.5.22, файл один и тот же)
принимает пример в блоке кода за настоящий вызов и выбрасывает остаток
ответа; в потоке любой `<function=NAME>` в тексте открывает вызов. Патч
`patches/gb10_tool_fences.py` оставляет такие маркеры текстом (блоки кода
по CommonMark, как патч 13 у blazux) и включён для всех профилей SGLang
(`TOOL_FENCES=1` в `serve.sh`, `0` — стоковый парсер). Проверка на CPU:
`python3 patches/test_gb10_tool_fences.py` прогоняет настоящий файл
детектора из venv без патча и с ним: ошибка воспроизводится без патча,
настоящие вызовы с ним разбираются так же, как без.

---

## 7. Если что-то пошло не так

| Симптом | Причина | Что делать |
|---|---|---|
| `only N GiB of memory available` при старте | память держит другой процесс | остановить его (часто `sudo systemctl stop gb10-sglang`) |
| `CUDA error: out of memory` ещё до загрузки весов | то же | то же; если `nvidia-smi` не отвечает и после этого — перезагрузка |
| `something already serves :8888` | уже запущена служба или другая модель | `sudo systemctl stop gb10-sglang` |
| сервер молча умер, код `-15` | earlyoom | `MEM_FRACTION` ниже, `journalctl -u earlyoom` |
| vLLM в Docker: `EngineCore: trigger received signal=SIGTERM`, через ~10 с `EngineDeadError` | earlyoom остановил движок: доступной памяти < 1 ГиБ | `journalctl -u earlyoom`; кто занял память — `scripts/mem-watch.sh` рядом с сервером; большие скачивания и сборки — при остановленном сервере, перед ними `scripts/mem-prep.sh idle` |
| `Ninja build failed`, `Killed` при первом старте | параллельная компиляция съела память | `JIT_JOBS=2` (по умолчанию); просто перезапустить — скомпилированное сохранится |
| `fatal error: Python.h` | нет заголовков Python | `sudo apt install python3.12-dev` |
| `DFLASH block size mismatch` | ожидаемо при драфте ≠ 8 | ничего, это предупреждение |
| ответ пустой, всё в `reasoning_content` | размышление включено, мал `max_tokens` | увеличить `max_tokens` или выключить размышление |
| мусор в ответах (Flash-Next) | неверно читается таблица n-грамм | сравнить с `PLE_TABLE=file` |
| `GB10_...: ... not found (written for SGLang 0.5.20)` | патч не узнал код SGLang (другая версия) | вернуть `SGLANG_VERSION=0.5.20` или выключить названный патч |
| первый старт идёт очень долго | компиляция и подбор ядер | ждать; повторные старты быстрее |

---

## 8. Что где лежит

```
serve.sh              запуск: настройки машины, профиль; ./serve.sh install / manifest
models/<профиль>.sh   одна модель: веса, версия SGLang, флаги и ручки с комментариями
scripts/              установка, проверка машины, служба, merge-lora.py, тюнер MoE,
                      host-tuning.sh, mem-prep.sh (память перед стартом, проверка «GPU свободен»),
                      mem-watch.sh (строка в минуту: кто держит память)
patches/              патчи SGLang, включаются профилями через переменные GB10_*:
  gb10_ple_mmap         таблица n-грамм Flash-Next читается на месте
  gb10_fp8_side         BF16-слои, головы и драфт DFlash → FP8 (Marlin)
  gb10_fp8_hc           hyper-connections Flash-Next → FP8
  gb10_mtp_fp4          квантователь NVFP4 на torch для MTP_EXPERTS=fp4
  gb10_fp8_prefill      FP8 W8A8 на префилле для слоёв на Marlin (FP8_SIDE_PREFILL=w8a8)
  bench_sglang_gb10_gpu GPU-бенчмарк смешивания HC и боковых слоёв (сервер остановлен)
  gb10_marlin_lean      перепаковка MoE в Marlin без лишней копии
  gb10_ablate           абляция векторами (ABLATE=1; Flash-Next и 27B, .npz или GGUF glp)
  gb10_fp8_tune         автотюн FP8-умножений на размерах проверки драфта (FP8_GEMM_TUNE=exact, 27B)
  gb10_served_aliases   псевдонимы модели в /v1/models (SERVED_ALIASES, по умолчанию qwen)
  gb10_tool_fences      пример вызова инструмента в блоке кода остаётся текстом (TOOL_FENCES, вкл.)
  gb10_muse_embed       эмбеддинг Muse W4A16_NVFP4 на SGLang 1.0.1 (сервер захвата sf-muse.sh)
  gb10_sf_save          чекпоинт SpecForge без копии состояния оптимизатора в памяти (тренер sf-muse.sh)
  test_gb10_*.py        проверки на CPU: python3 patches/test_gb10_<имя>.py
bench/                perf.py, longctx.py, profile_decode.py, answers.py, consistency.py
moe-configs/          настроенные под GB10 конфиги ядер MoE (Ornith)
llamacpp/             сборка и запуск GLM-5.3-Flash на llama.cpp (1 или 2 Spark)
vllm-b12x/            Flash-Next FP4-Local от NVIDIA на vLLM (Docker)
sglang-inkling/       Inkling-2-Mini на SGLang в образе LMSYS (Docker), пока поддержки нет в релизе
vllm-inkling/         та же Inkling-2-Mini на vLLM (Docker), для сравнения движков
vllm-ernie/           ERNIE 5.5 Flash Preview на двух Spark (vLLM, Docker)
vllm-ling/            Ling-3.2-air NVFP4 W4A16 на vLLM (Docker)
tensorfold-dsv41/     DeepSeek-V4.1-Flash на двух Spark, TensorFold (Docker)
vllm-dsv41/           та же DeepSeek на двух Spark, настроенный vLLM (Docker)
tensorfold-glm53/     GLM-5.3-Flash на двух Spark, TensorFold по рецепту MiaAI-Lab (Docker)
vllm-flash-ar/        Flash-Next в int4 AutoRound на vLLM (Docker), рецепт blazux / Saren-Arterius
results/RESULTS.md    все замеры с датами и условиями
README.md             подробности и обоснования (англ.)
```

Новую модель проще всего добавить, скопировав ближайший профиль и поменяв
пути к весам, `SERVED_MODEL_NAME` и `model_args`.
