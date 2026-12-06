# Разработка индивидуального ML-проекта на основе данных Inside Airbnb 

Проект предсказывает стоимость проживания за одну ночь по характеристикам объявления Inside Airbnb

## Инструменты разработки

- ОС: macOS
- Среда разработки: Visual Studio Code
- Jupyter-ноутбуки запускались в VS Code с ядром Python 3.13.5

## 1. Подготовка проекта

Перед первым запуском проекта откройте и выполните команду, чтобы скопировать репозиторий на компьютер:

```bash
git clone https://github.com/ttya8/mlops2026.git

cd mlops2026
```

## 2. Настройка доступ к S3

Данные находятся в Yandex Object Storage:

```text
s3://mlops26-course-bucket/prepared/listings.csv
```

В VS Code в проекте необходимо создайть файл `.env`. В этот файл необходимо передать в переменные ключи:

```dotenv
KEY_ID="<идентификатор ключа>"
ACCESS_KEY="<секретный ключ>"
```
Необходимо заменить значения своими значениями. Файл `.env` указан в `.gitignore` и хранится локально. Данные читаются напрямую из S3 через `boto3`.

## 3. Запуск обучения и API в Docker

В терминале в папке проекта выполните:

```bash
docker compose up --build
```

При первой сборке Docker скачает образ Python и установит зависимости. Затем запустятся два сервиса:

1. `train` прочитает данные из S3, обучит модель, выведет метрики MAE и RMSE и сохранит `/artifacts/model.pkl` в томе `model-data`.
2. После успешного завершения `train` сервис `api` загрузит модель из того же тома и начнёт принимать запросы.

Сообщение `train-1 exited with code 0` означает, что обучение завершилось успешно. Когда в логах API появится `Application startup complete`, можно отправлять запрос.

## 4. Проверка прогноза через Docker

Откройте вторую вкладку в термина и выполните команду:

```bash
curl -sS -X POST http://localhost:8023/predict \
  -H 'Content-Type: application/json' \
  -d '{
    "latitude": 51.51,
    "longitude": -0.19,
    "accommodates": 2,
    "bathrooms": 1,
    "bedrooms": 1,
    "beds": 1,
    "minimum_nights": 2,
    "neighbourhood_cleansed": "Kensington and Chelsea",
    "property_type": "Entire rental unit",
    "room_type": "Entire home/apt"
  }'
```

Ответ для эту команду должент быть таким:

```json
{"predicted_price":297.66}
```

`predicted_price` — прогноз стоимости проживания за ночь. В запросе должны присутствовать все десять полей. Если значение признака неизвестно, нужно передать `null`.

Проверить запрос можно в браузере: http://localhost:8023/docs: выберите `POST /predict`, нажмите Try it out, вставьте JSON из примера и нажмите Execute.

## 5. Остановка сервиса

В Терминале из папки проекта выполните:

```bash
docker compose down
```

Модель сохранится в именованном томе `model-data`. Если нужно отдельно повторить только обучение, выполните:

```bash
docker compose up --build --exit-code-from train train
```

## Запуск ноутбуков в VS Code

Для запуска ноутбуков понадобятся установленный Python и расширения Python и Jupyter для VS Code.

1. Откройте в VS Code папку проекта, в которой лежит `.env`.
2. Выберите `01_training.ipynb` или `02_pipeline.ipynb`.
3. Нажмите Select Kernel в правом верхнем углу и выберите установленный Python.
4. Если в выбранном ядре не хватает библиотек, выполните в ячейке:

   ```python
   %pip install -r requirements-train.txt python-dotenv
   ```

5. Нажмите Run All для запуска всех ячеек в ноутбуке по порядку.

## Структура проекта

| Файл | Назначение |
| --- | --- |
| `01_training.ipynb` | Чтение данных из S3, разделение на train/test, обучение и оценка модели |
| `02_pipeline.ipynb` | Объединение предобработки и модели в Pipeline, сохранение и загрузка `model.pkl` |
| `train.py` | Обучение и сохранение модели внутри контейнера |
| `Dockerfile.train`, `requirements-train.txt` | Образ и зависимости сервиса обучения |
| `app.py` | FastAPI-приложение с методом `POST /predict` |
| `Dockerfile.api`, `requirements-api.txt` | Образ и дополнительные зависимости API |
| `compose.yaml` | Порядок запуска сервисов, порт API и общий том модели |

## Результаты

Модель Ridge обучена на 16 120 объявлениях и проверена на 4 031 объявлении. 
На тестовой выборке MAE составила 116,37, RMSE составила 324,50. После сохранения и загрузки Pipeline все 4 031 прогноза совпали с исходными.