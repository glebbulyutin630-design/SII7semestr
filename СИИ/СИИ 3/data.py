"""чтение датасетов и подготовка последовательностей."""
import csv
import json
from pathlib import Path

import torch
from torch.utils.data import Dataset


TEXT_FIELDS = ("text", "content", "body", "message", "sentence", "текст", "содержание")
UNK = "<UNK>"


def _read_with_encoding(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError("Не удалось прочитать файл. Сохраните его в UTF-8.")


def _choose_text(item, column: str | None) -> str:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        keys = list(item)
        if column:
            key = next((k for k in keys if k.lower() == column.lower()), None)
            if key is None:
                raise ValueError(f"Столбец/ключ '{column}' отсутствует. Доступны: {keys}")
            value = item[key]
            return "" if value is None else str(value)
        field = next((k for k in keys if k.lower() in TEXT_FIELDS), None)
        if field is not None:
            value = item[field]
            return "" if value is None else str(value)
        return " ".join(str(v) for v in item.values() if v is not None)
    return str(item) if item is not None else ""


def read_dataset(file_path: str | Path, column: str | None = None, max_chars: int = 500_000) -> str:
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(f"Не найден файл: {path}")
    extension = path.suffix.lower()
    content = _read_with_encoding(path)

    if extension in (".txt", ".md"):
        text = content
    elif extension == ".csv":
        try:
            dialect = csv.Sniffer().sniff(content[:4096], delimiters=",;\t")
        except csv.Error:
            dialect = csv.excel
        rows = csv.DictReader(content.splitlines(), dialect=dialect)
        if not rows.fieldnames:
            raise ValueError("CSV должен содержать строку с названиями столбцов.")
        text = "\n".join(_choose_text(row, column) for row in rows)
    elif extension in (".json", ".jsonl"):
        if extension == ".jsonl":
            records = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            records = json.loads(content)
            if isinstance(records, dict):
                records = records.get("data", records.get("records", [records]))
            if not isinstance(records, list):
                raise ValueError("JSON должен содержать массив строк/объектов или ключ data/records.")
        text = "\n".join(_choose_text(record, column) for record in records)
    else:
        raise ValueError("Поддерживаемые форматы: .txt, .md, .csv, .json, .jsonl")

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if max_chars > 0:
        text = text[:max_chars]
    if not text:
        raise ValueError("В файле нет текста для обучения.")
    return text


def make_vocab(text: str) -> list[str]:
    # UNK занимает индекс 0; специальный токен не является печатаемым символом.
    return [UNK] + sorted(set(text))


class TextWindows(Dataset):
    def __init__(self, token_ids: list[int], sequence_length: int = 80, stride: int = 5):
        if sequence_length < 2 or stride < 1:
            raise ValueError("sequence_length должен быть >= 2, stride >= 1")
        if len(token_ids) <= sequence_length:
            raise ValueError(
                f"Недостаточно текста: {len(token_ids)} символов при длине окна {sequence_length}. "
                "Уменьшите длину окна или используйте больший датасет."
            )
        self.tokens = torch.tensor(token_ids, dtype=torch.long)
        self.sequence_length = sequence_length
        self.stride = stride

    def __len__(self):
        return (len(self.tokens) - self.sequence_length - 1) // self.stride + 1

    def __getitem__(self, index):
        start = index * self.stride
        x = self.tokens[start : start + self.sequence_length]
        y = self.tokens[start + 1 : start + self.sequence_length + 1]
        return x, y
