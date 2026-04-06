"""
Парсер профессиональных стандартов из PDF-файлов с использованием DeepSeek API.

Одиночный файл:
    python parser/parser-profstandart.py <путь_к_pdf> [--output <путь_к_json>]

Пакетная обработка директории:
    python parser/parser-profstandart.py --dir <директория_с_pdf> [--out-dir <директория_для_json>]
"""

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed

import pdfplumber
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

# Максимальное кол-во символов текста за один запрос к AI
# ~30k символов ≈ ~7k токенов входа, оставляем место для большого JSON-ответа
CHUNK_SIZE = 30_000

JSON_SCHEMA = """{
  "specialty_name": "string",
  "codes": {
    "okz": ["string"],
    "okpdtr": ["string"]
  },
  "main_goal": "string",
  "generalized_labor_functions": [
    {
      "otf_code": "string",
      "otf_name": "string",
      "prerequisites": {
        "education": "string или null",
        "experience": "string или null",
        "special_conditions": "string или null"
      },
      "labor_functions": [
        {
          "tf_code": "string",
          "tf_name": "string",
          "labor_actions": ["string"],
          "skills": ["string"],
          "knowledge": ["string"]
        }
      ]
    }
  ]
}"""

SYSTEM_PROMPT = """Ты — эксперт по анализу российских профессиональных стандартов.
Твоя задача — извлечь структурированную информацию из текста профессионального стандарта и вернуть ТОЛЬКО валидный JSON без какого-либо дополнительного текста, markdown-разметки или объяснений.
Ничего кроме JSON в ответе быть не должно."""

USER_PROMPT_TEMPLATE = """Извлеки из текста профессионального стандарта следующую структуру JSON:

{schema}

Правила:
- specialty_name: полное название специальности/профессии
- codes.okz: список кодов по ОКЗ (Общероссийский классификатор занятий)
- codes.okpdtr: список кодов по ОКПДТР
- main_goal: основная цель вида профессиональной деятельности
- generalized_labor_functions: список обобщённых трудовых функций (ОТФ), каждая содержит:
  - otf_code: буквенный код ОТФ (A, B, C и т.д.)
  - otf_name: наименование ОТФ
  - prerequisites: требования к образованию, опыту и особые условия (null если не указано)
  - labor_functions: список трудовых функций (ТФ) внутри ОТФ, каждая содержит:
    - tf_code: код ТФ (например A/01.6)
    - tf_name: наименование ТФ
    - labor_actions: трудовые действия (список строк)
    - skills: умения (список строк)
    - knowledge: знания (список строк)
- Если какое-то поле отсутствует в документе, используй null для строк или [] для списков
- Возвращай ТОЛЬКО JSON, никакого другого текста

Текст профессионального стандарта:
{text}"""


def extract_text_from_pdf(pdf_path: str) -> str:
    """Извлекает весь текст из PDF-файла."""
    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                pages.append(text)
    return "\n\n".join(pages)


def parse_with_deepseek(text: str, api_key: str) -> dict:
    """Отправляет текст в DeepSeek API и получает структурированный JSON."""
    client = OpenAI(api_key=api_key, base_url=DEEPSEEK_BASE_URL)

    # Если текст слишком длинный — берём первый chunk (основная структура стандарта)
    # Для полного парсинга больших документов используется многоэтапный подход ниже
    if len(text) <= CHUNK_SIZE:
        return _single_request(client, text)
    else:
        return _chunked_request(client, text)


def _safe_parse_json(raw: str) -> dict:
    """Парсит JSON, убирая возможные markdown-блоки и пытаясь восстановить обрезанный ответ."""
    # Убираем markdown-обёртку ```json ... ```
    if raw.startswith("```"):
        raw = raw.split("```", 2)[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.rsplit("```", 1)[0]
    raw = raw.strip()

    # Санируем ВСЕ управляющие символы — включая tab/LF/CR внутри JSON-строк
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", raw)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        # Усекаем до позиции ошибки (перед проблемным символом/строкой)
        work = cleaned[: e.pos].rstrip(", \n\r\t") if 0 < e.pos < len(cleaned) else cleaned.rstrip(", \n\r\t")
        # Убираем незаконченный хвост: , "ключ": или просто `:` без значения
        work = re.sub(r",?\s*\"[^\"]*\"?\s*:\s*$", "", work).rstrip(", \n\r\t")

        # Сканируем назад по последним 30 позициям закрывающих скобок
        # и пробуем закрыть JSON в каждой из них
        close_positions = [m.end() for m in re.finditer(r"[}\]]", work)]
        for end in reversed(close_positions[-30:]):
            candidate = work[:end].rstrip(", \n\r\t")
            ob = max(0, candidate.count("{") - candidate.count("}"))
            ob2 = max(0, candidate.count("[") - candidate.count("]"))
            try:
                return json.loads(candidate + "]" * ob2 + "}" * ob)
            except json.JSONDecodeError:
                continue

        # Fallback: полная очищенная строка с приблизительным закрытием
        ob = max(0, cleaned.count("{") - cleaned.count("}"))
        ob2 = max(0, cleaned.count("[") - cleaned.count("]"))
        return json.loads(cleaned.rstrip(", \n\r\t") + "]" * ob2 + "}" * ob)


def _single_request(client: OpenAI, text: str) -> dict:
    """Один запрос для небольших документов."""
    prompt = USER_PROMPT_TEMPLATE.format(schema=JSON_SCHEMA, text=text)

    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        temperature=0.1,
        max_tokens=8192,
        response_format={"type": "json_object"},
    )

    choice = response.choices[0]
    if choice.finish_reason == "length":
        print("  Предупреждение: ответ обрезан по лимиту токенов, попытка восстановить JSON...")

    raw = choice.message.content
    return _safe_parse_json(raw)


def _chunked_request(client: OpenAI, text: str) -> dict:
    """
    Для больших документов: сначала парсим общую информацию и ОТФ-коды,
    затем для каждой ОТФ парсим детали отдельным запросом.
    """
    print("Документ большой, используется многоэтапный парсинг...")

    # Шаг 1: парсим общую структуру из первого чанка
    first_chunk = text[:CHUNK_SIZE]
    result = _single_request(client, first_chunk)

    # Шаг 2: если ОТФ не все попали в первый чанк — парсим остаток
    remaining = text[CHUNK_SIZE:]
    chunk_index = 1

    while remaining:
        chunk = remaining[:CHUNK_SIZE]
        remaining = remaining[CHUNK_SIZE:]
        chunk_index += 1

        print(f"  Обработка части {chunk_index}...")
        prompt = f"""Это продолжение текста профессионального стандарта.
Извлеки обобщённые трудовые функции (ОТФ) и трудовые функции (ТФ) из этого фрагмента.
Верни JSON массив "generalized_labor_functions" (только массив, без обёртки).
Если в фрагменте нет ОТФ, верни пустой массив [].

Текст:
{chunk}"""

        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            temperature=0.1,
            max_tokens=8192,
            response_format={"type": "json_object"},
        )

        raw = response.choices[0].message.content
        try:
            parsed = _safe_parse_json(raw)
            # Ответ может быть как массивом, так и объектом с ключом
            if isinstance(parsed, list):
                extra_otf = parsed
            elif isinstance(parsed, dict):
                extra_otf = parsed.get("generalized_labor_functions", [])
            else:
                extra_otf = []

            result["generalized_labor_functions"].extend(extra_otf)
        except json.JSONDecodeError:
            print(f"  Предупреждение: не удалось распарсить ответ для части {chunk_index}")

    return result


def process_single(pdf_path: str, output_path: str, api_key: str) -> bool:
    """Парсит один PDF и сохраняет JSON. Возвращает True при успехе."""
    text = extract_text_from_pdf(pdf_path)

    if not text.strip():
        return False

    result = parse_with_deepseek(text, api_key)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    return True


def _worker(args: tuple) -> tuple[str, str]:
    """
    Обрабатывает один PDF-файл в потоке.
    Возвращает (filename, статус) где статус: 'done' | 'skipped' | 'empty' | сообщение об ошибке.
    """
    filename, pdf_path, json_path, api_key = args

    if os.path.exists(json_path):
        return filename, "skipped"

    try:
        success = process_single(pdf_path, json_path, api_key)
        return filename, "done" if success else "empty"
    except Exception as e:
        return filename, f"error: {e}"


def process_directory(input_dir: str, output_dir: str, api_key: str, workers: int = 5) -> None:
    """Пакетная обработка всех PDF из директории с параллельными воркерами."""
    pdf_files = sorted(f for f in os.listdir(input_dir) if f.lower().endswith(".pdf"))

    if not pdf_files:
        print(f"Ошибка: PDF-файлы не найдены в {input_dir}", file=sys.stderr)
        sys.exit(1)

    os.makedirs(output_dir, exist_ok=True)

    total = len(pdf_files)
    print(f"Найдено {total} PDF-файлов | воркеров: {workers} | результаты → {output_dir}\n")

    tasks = [
        (f, os.path.join(input_dir, f), os.path.join(output_dir, os.path.splitext(f)[0] + ".json"), api_key)
        for f in pdf_files
    ]

    counters = {"done": 0, "skipped": 0, "empty": 0, "error": 0}
    lock = threading.Lock()
    completed = 0

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(_worker, task): task[0] for task in tasks}

        for future in as_completed(futures):
            filename = futures[future]
            _, status = future.result()

            with lock:
                completed += 1
                if status == "done":
                    counters["done"] += 1
                elif status == "skipped":
                    counters["skipped"] += 1
                elif status == "empty":
                    counters["empty"] += 1
                    print(f"  [{completed}/{total}] ПУСТОЙ PDF: {filename}", file=sys.stderr)
                else:
                    counters["error"] += 1
                    print(f"  [{completed}/{total}] ОШИБКА {filename}: {status}", file=sys.stderr)

                if status == "done":
                    print(f"  [{completed}/{total}] ✓ {filename}")

    print(
        f"\nГотово! Обработано: {counters['done']}, пропущено: {counters['skipped']}, "
        f"пустых: {counters['empty']}, ошибок: {counters['error']} (всего: {total})"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Парсер профессиональных стандартов из PDF с использованием DeepSeek AI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Примеры:\n"
            "  Один файл:  python parser/parser-profstandart.py doc.pdf\n"
            "  Директория: python parser/parser-profstandart.py --dir profstandarts"
        ),
    )
    parser.add_argument("pdf", nargs="?", help="Путь к PDF-файлу профессионального стандарта")
    parser.add_argument("--dir", "-d", help="Директория с PDF-файлами для пакетной обработки")
    parser.add_argument(
        "--output", "-o", help="Путь для сохранения JSON (только для одиночного файла)"
    )
    parser.add_argument(
        "--out-dir", help="Директория для JSON-результатов (по умолчанию: <dir>_parsed)"
    )
    parser.add_argument(
        "--api-key",
        help="DeepSeek API ключ (или задайте переменную окружения DEEPSEEK_API_KEY)",
    )
    parser.add_argument(
        "--workers", "-w", type=int, default=5,
        help="Количество параллельных воркеров для пакетного режима (по умолчанию: 5)",
    )
    args = parser.parse_args()

    api_key = args.api_key or os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        print(
            "Ошибка: укажите DeepSeek API ключ через --api-key или переменную окружения DEEPSEEK_API_KEY",
            file=sys.stderr,
        )
        sys.exit(1)

    # --- Пакетный режим ---
    if args.dir:
        if not os.path.isdir(args.dir):
            print(f"Ошибка: директория не найдена: {args.dir}", file=sys.stderr)
            sys.exit(1)
        out_dir = args.out_dir or (args.dir.rstrip("/\\") + "_parsed")
        process_directory(args.dir, out_dir, api_key, workers=args.workers)
        return

    # --- Одиночный режим ---
    if not args.pdf:
        parser.error("укажите путь к PDF-файлу или используйте --dir для пакетной обработки")

    if not os.path.exists(args.pdf):
        print(f"Ошибка: файл не найден: {args.pdf}", file=sys.stderr)
        sys.exit(1)

    output_path = args.output or (os.path.splitext(args.pdf)[0] + ".json")

    print(f"Извлечение текста из {args.pdf}...")
    success = process_single(args.pdf, output_path, api_key)
    if success:
        print(f"Готово! Результат сохранён в {output_path}")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()
