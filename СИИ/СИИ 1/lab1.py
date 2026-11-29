import argparse
import json
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


# утилиты
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_split_dir(root: Path, name: str) -> Path:
    """В датасете папки вложенные: training/training/n0... Поддерживаем оба варианта."""
    nested = root / name / name
    if nested.is_dir():
        return nested
    flat = root / name
    if flat.is_dir():
        return flat
    raise FileNotFoundError(f"Не найдена папка '{name}' внутри {root}")


def load_class_names(root: Path, folder_classes):
    """Читает monkey_labels.txt: n0 -> mantled_howler. Если файла нет, остаются n0..n9."""
    names = {c: c for c in folder_classes}
    labels_file = root / "monkey_labels.txt"
    if labels_file.exists():
        for line in labels_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3 and parts[0] in names:
                names[parts[0]] = parts[2]
    return [names[c] for c in folder_classes]


def denormalize(t: torch.Tensor) -> np.ndarray:
    img = t.cpu().numpy().transpose(1, 2, 0)
    img = img * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)


#  данные
def build_loaders(root: Path, img_size: int, batch_size: int, val_frac: float,
                  seed: int, workers: int):
    train_dir = find_split_dir(root, "training")
    test_dir = find_split_dir(root, "validation")  # официальная "validation" используем как test

    # без аугментации .
    train_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    eval_tf = train_tf

    # Два объекта ImageFolder на одни и те же файлы: во 2-й работе train_tf
    full_train = datasets.ImageFolder(train_dir, transform=train_tf)
    full_val = datasets.ImageFolder(train_dir, transform=eval_tf)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    # Фиксированное разбиение train -> train/val
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(full_train))
    n_val = int(len(idx) * val_frac)
    val_idx, train_idx = idx[:n_val].tolist(), idx[n_val:].tolist()

    train_ds = Subset(full_train, train_idx)
    val_ds = Subset(full_val, val_idx)

    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, shuffle=True, **kw)
    val_loader = DataLoader(val_ds, shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)

    class_names = load_class_names(root, full_train.classes)
    print(f"Классы: {class_names}")
    print(f"train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")
    return train_loader, val_loader, test_loader, test_ds, class_names


# ----------------------------------------------------------------- модель
def conv_block(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False),
        nn.BatchNorm2d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int):
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32), conv_block(32, 64), conv_block(64, 128), conv_block(128, 256),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(name: str, num_classes: int, pretrained: bool) -> nn.Module:
    if name == "cnn":
        return SimpleCNN(num_classes)
    if name == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        m = models.resnet18(weights=weights)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    raise ValueError(name)


#обучение
def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    with torch.set_grad_enabled(train):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            n += x.size(0)
    return total_loss / n, correct / n


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for x, y in loader:
        probs = torch.softmax(model(x.to(device)), dim=1).cpu()
        all_probs.append(probs)
        all_labels.append(y)
    probs = torch.cat(all_probs)
    return probs.argmax(1).numpy(), probs.max(1).values.numpy(), torch.cat(all_labels).numpy()


# ----------------------------------------------------------------- визуализация
def plot_class_samples(ds, class_names, path):
    """По одному примеру каждого класса."""
    seen = {}
    for i, (_, label) in enumerate(ds.samples):
        seen.setdefault(label, i)
        if len(seen) == len(class_names):
            break
    cols = 5
    rows = int(np.ceil(len(class_names) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows))
    for ax in np.atleast_1d(axes).ravel():
        ax.axis("off")
    for ax, (label, i) in zip(np.atleast_1d(axes).ravel(), sorted(seen.items())):
        ax.imshow(denormalize(ds[i][0]))
        ax.set_title(class_names[label], fontsize=9)
    fig.suptitle("Примеры классов")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(history, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(history["train_loss"], label="train")
    a1.plot(history["val_loss"], label="val")
    a1.set_title("Loss")
    a1.set_xlabel("Эпоха")
    a1.legend()
    a2.plot(history["train_acc"], label="train")
    a2.plot(history["val_acc"], label="val")
    a2.set_title("Accuracy")
    a2.set_xlabel("Эпоха")
    a2.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(y_true, y_pred, class_names, path):
    cm = confusion_matrix(y_true, y_pred, labels=range(len(class_names)))
    fig, ax = plt.subplots(figsize=(9, 8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок (test)")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_predictions(ds, indices, y_pred, conf, y_true, class_names, path, title):
    n = len(indices)
    cols = 4
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax in axes:
        ax.axis("off")
    for ax, i in zip(axes, indices):
        ok = y_pred[i] == y_true[i]
        ax.imshow(denormalize(ds[i][0]))
        ax.set_title(f"{class_names[y_pred[i]]} ({conf[i] * 100:.0f}%)\nистина: {class_names[y_true[i]]}",
                     fontsize=9, color="green" if ok else "red")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=None, help="папка с датасетом на диске")
    p.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    p.add_argument("--pretrained", action="store_true", help="предобученные веса для resnet18")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results_lab1_v1")
    args = p.parse_args()

    set_seed(args.seed)
    device = get_device()
    print("Устройство:", device)

    if args.data_dir is None:
        import kagglehub
        args.data_dir = kagglehub.dataset_download("slothkong/10-monkey-species")
    root = Path(args.data_dir)
    print("Датасет:", root)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader, test_loader, test_ds, class_names = build_loaders(
        root, args.img_size, args.batch_size, args.val_frac, args.seed, args.workers)
    plot_class_samples(test_ds, class_names, out / "00_class_samples.png")

    model = build_model(args.model, len(class_names), args.pretrained).to(device)
    print(f"Параметров: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc, ckpt = 0.0, out / "best_model.pt"

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tl, ta = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va = run_epoch(model, val_loader, criterion, device)
        scheduler.step(vl)
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        if va > best_acc:
            best_acc = va
            torch.save(model.state_dict(), ckpt)
        print(f"Эпоха {epoch:02d}/{args.epochs} | train loss {tl:.4f} acc {ta:.3f} | "
              f"val loss {vl:.4f} acc {va:.3f} | {time.time() - t0:.1f} c")

    plot_history(history, out / "01_history.png")

    # Оценка лучшей модели на тесте
    model.load_state_dict(torch.load(ckpt, map_location=device))
    y_pred, conf, y_true = predict(model, test_loader, device)
    test_acc = float((y_pred == y_true).mean())
    print(f"\nЛучшая val accuracy: {best_acc:.4f}")
    print(f"Test accuracy:       {test_acc:.4f}\n")
    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    print(report)
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    (out / "metrics.json").write_text(
        json.dumps({"best_val_acc": best_acc, "test_acc": test_acc, "args": vars(args)},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    plot_confusion(y_true, y_pred, class_names, out / "02_confusion_matrix.png")

    # Случайные примеры классификации
    rng = np.random.RandomState(args.seed)
    rand_idx = rng.choice(len(test_ds), size=min(16, len(test_ds)), replace=False)
    plot_predictions(test_ds, rand_idx, y_pred, conf, y_true, class_names,
                     out / "03_predictions.png", "Примеры классификации (зелёный = верно, красный = ошибка)")

    # Ошибки модели
    wrong = np.where(y_pred != y_true)[0][:16]
    if len(wrong):
        plot_predictions(test_ds, wrong, y_pred, conf, y_true, class_names,
                         out / "04_errors.png", "Ошибочные предсказания")

    print(f"Все графики и модель сохранены в: {out.resolve()}")


if __name__ == "__main__":
    main()