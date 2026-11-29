
import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from lab1 import (MEAN, STD, build_model, denormalize, find_split_dir, get_device,
                  load_class_names, plot_confusion, plot_history, plot_predictions,
                  predict, run_epoch, set_seed)


# ----------------------------------------------------------------- трансформации
def make_transforms(img_size: int):
    normalize = transforms.Normalize(MEAN, STD)

    eval_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        normalize,
    ])

    # Аугментация ТОЛЬКО для train
    aug_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=15, translate=(0.1, 0.1), scale=(0.85, 1.15)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.03),
        transforms.ToTensor(),
        normalize,
        transforms.RandomErasing(p=0.25, scale=(0.02, 0.15)),
    ])
    return eval_tf, aug_tf


# ----------------------------------------------------------------- данные
def build_loaders(root: Path, train_tf, eval_tf, batch_size, val_frac, seed, workers):
    train_dir = find_split_dir(root, "training")
    test_dir = find_split_dir(root, "validation")

    full_train = datasets.ImageFolder(train_dir, transform=train_tf)  # с (или без) аугментации
    full_val = datasets.ImageFolder(train_dir, transform=eval_tf)     # те же файлы, без аугментации
    test_ds = datasets.ImageFolder(test_dir, transform=eval_tf)

    # То же разбиение, что и в lab1 (тот же seed)
    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(full_train))
    n_val = int(len(idx) * val_frac)
    val_idx, train_idx = idx[:n_val].tolist(), idx[n_val:].tolist()

    kw = dict(batch_size=batch_size, num_workers=workers, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(Subset(full_train, train_idx), shuffle=True, **kw)
    val_loader = DataLoader(Subset(full_val, val_idx), shuffle=False, **kw)
    test_loader = DataLoader(test_ds, shuffle=False, **kw)
    class_names = load_class_names(root, full_train.classes)
    return train_loader, val_loader, test_loader, test_ds, class_names


# ----------------------------------------------------------------- один эксперимент
def run_experiment(name, train_tf, eval_tf, args, root, device, out_root: Path):
    print(f"\n{'=' * 60}\nЭксперимент: {name}\n{'=' * 60}")
    out = out_root / name
    out.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)  # одинаковая инициализация весов в обоих экспериментах
    train_loader, val_loader, test_loader, test_ds, class_names = build_loaders(
        root, train_tf, eval_tf, args.batch_size, args.val_frac, args.seed, args.workers)

    model = build_model(args.model, len(class_names), args.pretrained).to(device)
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
        print(f"[{name}] эпоха {epoch:02d}/{args.epochs} | train loss {tl:.4f} acc {ta:.3f} | "
              f"val loss {vl:.4f} acc {va:.3f} | {time.time() - t0:.1f} c")

    plot_history(history, out / "history.png")

    model.load_state_dict(torch.load(ckpt, map_location=device))
    y_pred, conf, y_true = predict(model, test_loader, device)
    test_acc = float((y_pred == y_true).mean())
    print(f"[{name}] best val acc: {best_acc:.4f} | TEST acc: {test_acc:.4f}")

    report = classification_report(y_true, y_pred, target_names=class_names, digits=3)
    (out / "classification_report.txt").write_text(report, encoding="utf-8")
    plot_confusion(y_true, y_pred, class_names, out / "confusion_matrix.png")

    rng = np.random.RandomState(args.seed)
    rand_idx = rng.choice(len(test_ds), size=min(16, len(test_ds)), replace=False)
    plot_predictions(test_ds, rand_idx, y_pred, conf, y_true, class_names, out / "predictions.png",
                     f"[{name}] примеры классификации (зелёный = верно, красный = ошибка)")

    return {"history": history, "best_val_acc": best_acc, "test_acc": test_acc,
            "y_pred": y_pred, "y_true": y_true, "class_names": class_names}


# ----------------------------------------------------------------- визуализация аугментации и сравнения
def plot_aug_examples(root: Path, aug_tf, img_size, class_names, path, n_images=4, n_aug=5, seed=0):
    train_dir = find_split_dir(root, "training")
    raw = datasets.ImageFolder(train_dir)  # PIL-изображения без трансформаций
    rng = np.random.RandomState(seed)
    chosen = rng.choice(len(raw), size=n_images, replace=False)

    fig, axes = plt.subplots(n_images, n_aug + 1, figsize=(2.6 * (n_aug + 1), 2.8 * n_images))
    for r, i in enumerate(chosen):
        img, label = raw[i]
        axes[r, 0].imshow(img.resize((img_size, img_size)))
        axes[r, 0].set_title(f"оригинал\n{class_names[label]}", fontsize=8)
        for c in range(1, n_aug + 1):
            axes[r, c].imshow(denormalize(aug_tf(img)))
            axes[r, c].set_title(f"аугментация {c}", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle("Примеры аугментации обучающих изображений")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_comparison(base, aug, class_names, out: Path):
    # 1) кривые обучения
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, key, title in ((axes[0], "val_loss", "Val loss"), (axes[1], "val_acc", "Val accuracy")):
        ax.plot(base["history"][key], label="без аугментации")
        ax.plot(aug["history"][key], label="с аугментацией")
        ax.set_title(title)
        ax.set_xlabel("Эпоха")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "compare_val_curves.png", dpi=120)
    plt.close(fig)

    # 2) разрыв train/val (переобучение)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    for ax, res, title in ((axes[0], base, "Без аугментации"), (axes[1], aug, "С аугментацией")):
        ax.plot(res["history"]["train_acc"], label="train acc")
        ax.plot(res["history"]["val_acc"], label="val acc")
        ax.set_title(title)
        ax.set_xlabel("Эпоха")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "compare_overfitting.png", dpi=120)
    plt.close(fig)

    # 3) итоговая test accuracy
    fig, ax = plt.subplots(figsize=(5, 4.5))
    vals = [base["test_acc"] * 100, aug["test_acc"] * 100]
    bars = ax.bar(["без аугментации", "с аугментацией"], vals, color=["tab:gray", "tab:green"])
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}%", ha="center")
    ax.set_ylim(0, 100)
    ax.set_ylabel("Test accuracy, %")
    ax.set_title("Сравнение точности на тесте")
    fig.tight_layout()
    fig.savefig(out / "compare_test_accuracy.png", dpi=120)
    plt.close(fig)

    # 4) F1 по классам
    labels = range(len(class_names))
    f1_b = f1_score(base["y_true"], base["y_pred"], labels=labels, average=None)
    f1_a = f1_score(aug["y_true"], aug["y_pred"], labels=labels, average=None)
    x = np.arange(len(class_names))
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.bar(x - 0.2, f1_b, 0.4, label="без аугментации", color="tab:gray")
    ax.bar(x + 0.2, f1_a, 0.4, label="с аугментацией", color="tab:green")
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_ylabel("F1-score")
    ax.set_title("F1 по классам (test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "compare_f1_per_class.png", dpi=120)
    plt.close(fig)


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--model", choices=["cnn", "resnet18"], default="cnn")
    p.add_argument("--pretrained", action="store_true")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results_lab2")
    args = p.parse_args()

    device = get_device()
    print("Устройство:", device)

    if args.data_dir is None:
        import kagglehub
        args.data_dir = kagglehub.dataset_download("slothkong/10-monkey-species")
    root = Path(args.data_dir)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    eval_tf, aug_tf = make_transforms(args.img_size)

    # Примеры аугментации
    class_names = load_class_names(root, sorted(p.name for p in find_split_dir(root, "training").iterdir()
                                                if p.is_dir()))
    plot_aug_examples(root, aug_tf, args.img_size, class_names, out_root / "00_augmentation_examples.png")

    # Два эксперимента
    base = run_experiment("baseline", eval_tf, eval_tf, args, root, device, out_root)
    aug = run_experiment("augmented", aug_tf, eval_tf, args, root, device, out_root)

    plot_comparison(base, aug, base["class_names"], out_root)

    diff = (aug["test_acc"] - base["test_acc"]) * 100
    print("\n" + "=" * 60)
    print(f"Test accuracy без аугментации: {base['test_acc'] * 100:.2f}%")
    print(f"Test accuracy с аугментацией:  {aug['test_acc'] * 100:.2f}%")
    print(f"Разница: {diff:+.2f} п.п.")
    print("=" * 60)

    (out_root / "metrics.json").write_text(json.dumps({
        "baseline": {"best_val_acc": base["best_val_acc"], "test_acc": base["test_acc"]},
        "augmented": {"best_val_acc": aug["best_val_acc"], "test_acc": aug["test_acc"]},
        "diff_percentage_points": diff,
        "args": vars(args),
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Результаты сохранены в: {out_root.resolve()}")


if __name__ == "__main__":
    main()