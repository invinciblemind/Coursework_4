# Пробный запуск SCIP в трёх контейнерах

Compose поднимает головной контейнер с HTTP-очередью и два экземпляра
вычислительного контейнера. У каждого исполнителя одновременно один SCIP.
SQLite хранится на томе Compose. Каталог входов монтируется только для чтения.
Время владения заданием продлевается исполнителем каждые 10 секунд при
стандартном сроке 30 секунд. Это срок владения заданием. SCIP запускается без
лимита времени и памяти, если их нет в переданном файле настроек.

## 1. Подготовка

Команды ниже рассчитаны на SSH-сессию на сервере и используют `sudo` для Docker.
Переменные Compose передаются через `sudo env`. Команды `python3 verify.py`
и `curl` запускаются от вашего пользователя.

В корне проекта выполните:

```bash
cd container_poc
sudo docker version
sudo docker compose version
sudo docker compose config --quiet
sudo docker compose -p scip-poc build
sudo docker compose -p scip-poc run --rm --no-deps worker scip -c quit
```

В выводе `sudo docker version` должна быть секция `Server`. Последняя команда
должна вывести строку `SCIP version 9.2.1`. Для Linux/amd64 образ устанавливает
официальный пакет Debian 12. Для Linux/arm64, включая Docker на Apple Silicon,
образ компилирует SCIP 9.2.1 из исходников с SoPlex и сокращённым набором
дополнительных библиотек. Первая сборка на ARM может занять несколько минут.
Для сравнения времени используйте одинаковые образы и архитектуру.

Для проверки на сервере перенесите каталог `container_poc` и выполните там
те же команды. Каталог `results/` содержит локальные результаты и для запуска
не требуется. Если вы вошли по SSH, порт `8765` доступен из терминала сервера.
Для проверки со своего компьютера можно открыть SSH-туннель
`ssh -L 8765:127.0.0.1:8765 user@server`.

## 2. Обычный прогон

Из той же папки выполните:

```bash
sudo docker compose -p scip-poc up -d --scale worker=2
sudo docker compose -p scip-poc ps -a
sudo docker compose -p scip-poc logs --tail=30 worker
python3 verify.py
```

Если задачи ещё работают, повторите `python3 verify.py` через несколько секунд.
Ожидается `OK: 6 jobs`, ЦФ от 1 до 6 и `attempt=1`. В локальной проверке
оба исполнителя получили задания. Для совсем коротких задач распределение
зависит от порядка старта контейнеров. Чтобы увидеть обе активные попытки,
подходит проверка с задержкой ниже. После обработки очереди исполнители
выходят с кодом 0.
Координатор продолжает обслуживать `GET /status` на `127.0.0.1:8765`.

Для каждой попытки в `results/<id>/<token>/` лежат `scip.log` с выводом SCIP,
`time.txt` с данными GNU time и `result.json` с кодом возврата, статусом,
ЦФ при доказанном оптимуме, полным временем попытки и пиком RSS в КиБ.
SQL-база содержит ссылку на принятую попытку. При проверке берите эту ссылку.

## 3. Потеря исполнителя

Для этой проверки откройте два SSH-терминала. В обоих перейдите в
`container_poc`. Основной проект `scip-poc` может продолжать работу на
порту 8765. У проекта восстановления отдельный том с очередью и порт 8769.

**Терминал 1.** Запустите свежую очередь и откройте журнал исполнителей:

```bash
sudo env POC_PORT=8769 LEASE_SECONDS=6 START_DELAY_SECONDS=30 \
  docker compose -p scip-poc-recovery-2 up -d --build --scale worker=2
sudo docker compose -p scip-poc-recovery-2 logs -f worker
```

Дождитесь строки `Started ... attempt=1` от `worker-1` и запомните ID задачи.
Тестовая пауза в 30 секунд начинается после выдачи задания и даёт время
остановить контейнер до запуска SCIP.

**Терминал 2.** Пока у этой задачи ещё нет строки `Accepted`, остановите
первого исполнителя:

```bash
sudo docker stop scip-poc-recovery-2-worker-1
```

Когда срок владения истечёт, второй исполнитель сможет забрать это задание
в свой следующий свободный слот. В терминале 1 ищите строку
`Started ... attempt=2` для того же ID и затем `Accepted ... success=True`.

Если журнал молчит, нажмите Ctrl+C, чтобы выйти из просмотра, и проверьте
состояние контейнеров и очереди:

```bash
sudo docker compose -p scip-poc-recovery-2 ps -a
sudo docker compose -p scip-poc-recovery-2 logs --tail=30 coordinator worker
curl -fsS http://127.0.0.1:8769/status
```

Если все задачи уже завершились, повторите проверку с новым именем проекта
и свободным портом. Подставьте их также в команды остановки и проверки.

**Терминал 1 после прогона.** Нажмите Ctrl+C, если журнал ещё открыт.
Оставшемуся исполнителю потребуется около трёх минут на всю очередь
с тестовой задержкой. Затем выполните:

```bash
python3 verify.py --url http://127.0.0.1:8769
```

Ожидается `OK: 6 jobs` и `attempt=2` у задания остановленного исполнителя.
Если задачи ещё идут, повторите проверку после завершения.

## 4. Перезапуск координатора

```bash
sudo docker compose -p scip-poc restart coordinator
python3 verify.py
```

После восстановления порта должно снова появиться `OK: 6 jobs` с теми же
номерами попыток. Если перезапустить координатор во время решения, работник
повторяет запрос продления. Если связь восстановилась до истечения срока,
он сохраняет задание. При более долгом простое очередь выдаёт новую попытку.

## 5. Два входа из наших экспериментов

Из папки `container_poc` подготовьте отдельный входной каталог в корне проекта:

```bash
mkdir -p ../experiments/container_poc_inputs
cp ../experiments/claude_mix/inputs/new_tr/order/layered_10_1_2_16{0,2}_default_input.lp ../experiments/container_poc_inputs/
cp demo/solve.set ../experiments/container_poc_inputs/
cat > ../experiments/container_poc_inputs/manifest.json <<'JSON'
[
  {"id": "layered-160", "input": "layered_10_1_2_160_default_input.lp", "settings": "solve.set", "expected_objective": 273},
  {"id": "layered-162", "input": "layered_10_1_2_162_default_input.lp", "settings": "solve.set", "expected_objective": 273}
]
JSON
sudo env POC_INPUT_DIR=../experiments/container_poc_inputs POC_PORT=8768 \
  docker compose -p scip-poc-real up -d --build --scale worker=2
sudo docker compose -p scip-poc-real ps -a
sudo docker compose -p scip-poc-real logs --tail=30 coordinator worker
python3 verify.py --url http://127.0.0.1:8768 --inputs ../experiments/container_poc_inputs
```

Ожидается `OK: 2 jobs` и ЦФ 273 для обеих задач. Значения взяты из сохранённых
логов `experiments/claude_mix/outs/new_tr/`. Для следующего набора укажите
свою папку и новое имя проекта. Входы и `.set` должны лежать рядом с
`manifest.json`. Координатор фиксирует SHA-256 входов и настроек при создании
очереди и сверяет их при перезапуске. Исполнитель сверяет их перед запуском.

## Остановка и продолжение

Остановите те проекты, которые запускали:

```bash
sudo docker compose -p scip-poc down
sudo docker compose -p scip-poc-recovery-2 down
sudo docker compose -p scip-poc-real down
```

Данные очереди и файлы результатов сохраняются. Повторный
`up -d --scale worker=2` с тем же именем проекта и входами продолжает прогон. Для чистого прогона обычно достаточно нового имени проекта
и свободного порта. Результаты по умолчанию пишутся в `results/`. Переменная
`POC_RESULT_DIR` позволяет указать отдельный каталог.

У PoC один хост и один координатор. Число исполнителей задаётся через
`--scale worker=N`. Подбирайте его по запасу памяти. При аварийной потере
исполнителя повторяется его задание. Если сам SCIP вернул ошибку или не выдал
итоговый статус при работающем исполнителе, результат получает состояние
`failed` и остаётся доступным для разбора.
