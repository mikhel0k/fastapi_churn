# Churn Prediction API

Учебный сервис на FastAPI для предсказания оттока клиентов. Сервис обучает модель классификации на CSV-датасете и возвращает предсказанный класс и вероятности того, что клиент останется или уйдёт.

Для обучения доступны логистическая регрессия и случайный лес из scikit-learn. Числовые признаки масштабируются с помощью `StandardScaler`, категориальные кодируются через `OneHotEncoder`. Предобработка и модель объединены в `Pipeline`.

## Датасет

По умолчанию сервис читает `data/churn_dataset.csv`. Каждая строка описывает одного клиента.

| Столбец | Тип | Описание |
| --- | --- | --- |
| `monthly_fee` | float | Ежемесячная стоимость тарифа |
| `usage_hours` | float | Часы использования сервиса за последний месяц |
| `support_requests` | int | Количество обращений в поддержку |
| `account_age_months` | int | Возраст аккаунта в месяцах |
| `failed_payments` | int | Количество неудачных платежей |
| `region` | str | Регион: `europe`, `asia`, `america` или `africa` |
| `device_type` | str | Устройство: `mobile`, `desktop` или `tablet` |
| `payment_method` | str | Способ оплаты: `card`, `paypal` или `crypto` |
| `autopay_enabled` | int | Автосписание: `0` — выключено, `1` — включено |
| `churn` | int | Целевой признак: `0` — клиент остался, `1` — ушёл |

Данные разделяются на обучающую и тестовую выборки в пропорции 80/20. Пропуски в числовых признаках заполняются медианой, в категориальных — наиболее частым значением. Значения для заполнения вычисляются на обучающей выборке.

## Локальный запуск

Выполняйте команды из корня проекта. Используйте Python 3.14, который указан в Dockerfile.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m uvicorn main:app --reload
```

Документация API доступна по адресу `http://127.0.0.1:8000/docs`, состояние сервиса — по адресу `http://127.0.0.1:8000/health`.

## Запуск в Docker

Соберите образ из корня проекта:

```bash
docker build -t churn-service .
```

Запустите контейнер:

```bash
docker run --rm -p 8000:8000 churn-service
```

Откройте `http://localhost:8000/docs` или `http://localhost:8000/health`. Если порт 8000 на компьютере занят, укажите, например, `-p 8001:8000` и используйте порт 8001 в адресе.

Модель и история обучений сохраняются в папке `models` внутри контейнера. Для сохранения изменений между запусками подключите отдельную папку или Docker volume к `/app/models`.

Например, с именованным Docker volume:

```bash
docker run --rm -p 8000:8000 -v churn-models:/app/models churn-service
```

## Примеры запросов

Обучение логистической регрессии:

```bash
curl -X POST http://127.0.0.1:8000/model/train \
  -H 'Content-Type: application/json' \
  -d '{"model_type": "logreg", "hyperparameters": {"max_iter": 300}}'
```

В ответе возвращаются `accuracy` и `f1` на тестовой выборке. Здесь `f1` — среднее значение F1 по классам (`macro`). Для случайного леса укажите `"model_type": "random_forest"` и соответствующие гиперпараметры, например `{"n_estimators": 100, "random_state": 42}`.

Предсказание для одного клиента:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "monthly_fee": 29.99,
    "usage_hours": 45.5,
    "support_requests": 1,
    "account_age_months": 24,
    "failed_payments": 0,
    "region": "europe",
    "device_type": "mobile",
    "payment_method": "card",
    "autopay_enabled": 1
  }'
```

Ответ содержит `churn`, `probability_stay` и `probability_churn`. Эндпоинт также принимает список клиентов. Перед первым предсказанием нужно обучить модель или загрузить ранее сохранённую.

## Эндпоинты

| Метод и путь | Назначение |
| --- | --- |
| `GET /health` | Состояние модели и датасета |
| `GET /dataset/preview?n=10` | Первые `n` строк датасета; также доступен путь `/dataset/preview/{n}` |
| `GET /dataset/info` | Размеры, столбцы и распределение классов |
| `GET /dataset/split-info` | Размеры и распределение классов в train и test |
| `POST /model/train` | Обучение модели и метрики |
| `GET /model/status` | Статус, параметры, время и метрики последнего обучения |
| `GET /model/schema` | Имена и типы входных признаков |
| `GET /model/metrics` | История обучений |
| `POST /predict` | Предсказание для одного клиента или списка клиентов |

Обученный pipeline сохраняется в `models/churn_model.joblib`, история обучений — в `models/churn_model.json`. Если файл модели существует, сервис загружает его при старте.

## Тесты

```bash
python -m pytest -q
```

Тесты используют небольшую выборку из CSV и временные папки для модели и истории.
