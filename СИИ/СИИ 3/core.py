"""Обучение и генерация"""
from dataclasses import asdict
from pathlib import Path
import random
import time

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import UNK, TextWindows, make_vocab, read_dataset
from model import CharLSTM, ModelConfig


def choose_device(requested: str = "auto") -> torch.device:
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA недоступна. Используйте --device cpu")
    return torch.device(requested)


def train(
    dataset_path: str,
    save_path: str = "models/last_model.pt",
    *,
    column: str | None = None,
    epochs: int = 8,
    sequence_length: int = 80,
    stride: int = 5,
    batch_size: int = 64,
    embedding_dim: int = 64,
    hidden_size: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    learning_rate: float = 0.002,
    max_chars: int = 500_000,
    device: str = "auto",
    seed: int = 42,
    progress_callback=None,
):
    if not 1 <= epochs <= 1000 or batch_size < 1 or hidden_size < 1 or embedding_dim < 1:
        raise ValueError("Проверьте эпохи, размер батча и размерности модели.")
    if num_layers < 1 or not 0 <= dropout < 1 or learning_rate <= 0:
        raise ValueError("Некорректное число слоёв, dropout или learning_rate.")

    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # На обычном CPU несколько потоков обычно быстрее, чем десятки.
    if not torch.cuda.is_available():
        torch.set_num_threads(min(4, torch.get_num_threads()))
    target_device = choose_device(device)

    text = read_dataset(dataset_path, column=column, max_chars=max_chars)
    vocab = make_vocab(text)
    stoi = {character: i for i, character in enumerate(vocab)}
    all_ids = [stoi[character] for character in text]

    # Делим ИСХОДНЫЙ ТЕКСТ, а не перекрывающиеся окна — без утечки в валидацию.
    cut = int(len(all_ids) * 0.9)
    if cut > sequence_length and len(all_ids) - cut > sequence_length:
        train_ids, val_ids = all_ids[:cut], all_ids[cut:]
        val_dataset = TextWindows(val_ids, sequence_length, stride)
    else:
        train_ids, val_dataset = all_ids, None
    train_dataset = TextWindows(train_ids, sequence_length, stride)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = (
        DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0)
        if val_dataset is not None
        else None
    )
    config = ModelConfig(
        vocab_size=len(vocab), embedding_dim=embedding_dim,
        hidden_size=hidden_size, num_layers=num_layers, dropout=dropout,
    )
    network = CharLSTM(config).to(target_device)
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    history = []
    start_time = time.monotonic()

    for epoch in range(epochs):
        network.train()
        running_loss, token_count = 0.0, 0
        for inputs, targets in train_loader:
            inputs = inputs.to(target_device)
            targets = targets.to(target_device)
            optimizer.zero_grad(set_to_none=True)
            logits, _ = network(inputs)
            loss = criterion(logits.reshape(-1, len(vocab)), targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(network.parameters(), max_norm=1.0)
            optimizer.step()
            tokens = targets.numel()
            running_loss += loss.item() * tokens
            token_count += tokens
        train_loss = running_loss / token_count

        val_loss = None
        if val_loader is not None:
            network.eval()
            val_total, val_tokens = 0.0, 0
            with torch.inference_mode():
                for inputs, targets in val_loader:
                    inputs = inputs.to(target_device)
                    targets = targets.to(target_device)
                    logits, _ = network(inputs)
                    loss = criterion(logits.reshape(-1, len(vocab)), targets.reshape(-1))
                    val_total += loss.item() * targets.numel()
                    val_tokens += targets.numel()
            val_loss = val_total / val_tokens
        row = {"epoch": epoch + 1, "train_loss": round(train_loss, 4),
               "val_loss": round(val_loss, 4) if val_loss is not None else None}
        history.append(row)
        if progress_callback is not None:
            progress_callback(epoch + 1, epochs, row)

    checkpoint_path = Path(save_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state_dict": network.cpu().state_dict(), "config": asdict(config),
         "vocab": vocab, "sequence_length": sequence_length, "history": history},
        checkpoint_path,
    )
    return {
        "path": str(checkpoint_path.resolve()), "device": str(target_device),
        "characters": len(text), "vocab_size": len(vocab),
        "train_windows": len(train_dataset),
        "val_windows": len(val_dataset) if val_dataset else 0,
        "seconds": round(time.monotonic() - start_time, 1),
        "history": history,
    }


def load_model(checkpoint_path: str, device: str = "auto"):
    target_device = choose_device(device)
    # weights_only=True не исполняет произвольные объекты из .pt.
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ModelConfig(**checkpoint["config"])
    vocab = checkpoint["vocab"]
    if len(vocab) != config.vocab_size or vocab[0] != UNK:
        raise ValueError("Неверный формат словаря в checkpoint.")
    network = CharLSTM(config)
    network.load_state_dict(checkpoint["state_dict"])
    network.to(target_device).eval()
    return network, vocab, checkpoint["sequence_length"], target_device


@torch.inference_mode()
def generate(
    checkpoint_path: str,
    prompt: str = "",
    length: int = 300,
    temperature: float = 0.8,
    top_k: int = 20,
    device: str = "auto",
    seed: int | None = None,
):
    if not 1 <= length <= 10_000:
        raise ValueError("Количество новых символов: от 1 до 10000.")
    if temperature <= 0 or top_k < 0:
        raise ValueError("temperature должна быть > 0, top_k >= 0")
    network, vocab, sequence_length, target_device = load_model(checkpoint_path, device)
    stoi = {character: i for i, character in enumerate(vocab)}
    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    start_text = prompt or (" " if " " in stoi else vocab[1])
    # Неизвестные символы заменяем пробелом (или UNK) только при кодировании;
    # исходный пользовательский prompt в результате остаётся нетронутым.
    fallback = stoi.get(" ", 0)
    tokens = [stoi.get(char, fallback) for char in start_text[-sequence_length:]]
    x = torch.tensor([tokens], dtype=torch.long, device=target_device)
    logits, hidden = network(x)
    next_logits = logits[0, -1, :]
    continuation = []
    for _ in range(length):
        step_logits = next_logits.clone() / temperature
        step_logits[0] = -float("inf")  # не генерировать служебный UNK
        if 0 < top_k < len(vocab):
            values, indices = torch.topk(step_logits, k=top_k)
            masked = torch.full_like(step_logits, -float("inf"))
            masked[indices] = values
            step_logits = masked
        probabilities = torch.softmax(step_logits, dim=-1)
        idx = torch.multinomial(probabilities, 1).item()
        continuation.append(vocab[idx])
        next_input = torch.tensor([[idx]], dtype=torch.long, device=target_device)
        next_logits, hidden = network(next_input, hidden)
        next_logits = next_logits[0, -1, :]
    return prompt + "".join(continuation)
