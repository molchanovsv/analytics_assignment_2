# Задание 2. API-пайплайн: данные -> LLM -> JSON

## Что делает скрипт

`llm_pipeline.py` читает CSV `../data/stocks.csv`, строит профиль датасета, отправляет профиль в OpenAI-compatible LLM API и сохраняет структурированный JSON-ответ в файл.

Задача пайплайна: краткая аналитическая суммаризация stock price датасета с трендами, аномалиями, проблемами качества данных и следующими шагами.

## Файлы

- `llm_pipeline.py` - основной код.
- `../data/stocks.csv` - входной CSV, 524 строки данных.
- `output/stock_analysis_result.json` - пример результата после запуска в `mock`-режиме.
- `output/prompt_sent_to_llm.json` - пример сообщений, которые отправляются в LLM.

## Запуск без API-ключа для проверки

```powershell
cd project_root/data_analytics_exam/assignment2
python .\llm_pipeline.py --provider mock --save-prompt .\output\prompt_sent_to_llm.json
```

## Запуск с реальным LLM API

Скрипт использует OpenAI-compatible endpoint `/chat/completions` и ожидает JSON-ответ. Официальная справка OpenAI по этому endpoint: <https://platform.openai.com/docs/api-reference/chat/create>.

```powershell
cd project_root/data_analytics_exam/assignment2
$env:OPENAI_API_KEY="ваш_api_ключ"
$env:LLM_MODEL="gpt-5-mini"
python .\llm_pipeline.py --provider openai --save-prompt .\output\prompt_sent_to_llm.json
```

Если используется другой OpenAI-compatible провайдер:

```powershell
$env:LLM_API_BASE="https://api.example.com/v1"
$env:LLM_API_KEY="ваш_api_ключ"
$env:LLM_MODEL="имя_модели"
python .\llm_pipeline.py --provider openai
```

## Формат результата

В выходном JSON есть основной блок:

- `result` - структурированный ответ LLM:
  - `dataset` - краткое описание набора данных.
  - `trends` - основные тренды.
  - `anomalies` - заметные выбросы и гипотезы.
  - `data_quality` - проблемы качества данных.
  - `next_steps` - что проверить дальше.

Скрипт валидирует, что ответ LLM содержит эти обязательные ключи. Если модель вернет невалидный JSON или пропустит обязательные поля, скрипт завершится с ошибкой.
