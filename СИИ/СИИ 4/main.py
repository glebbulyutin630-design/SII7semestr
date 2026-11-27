import argparse
import json
import random
import time
from pathlib import Path
from PIL import Image

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models
from torchvision.transforms import InterpolationMode
import torchvision.transforms.functional as TF

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CLASS_NAMES = ["животное", "фон", "граница"]
NUM_CLASSES = 3
PALETTE = np.array([[220, 50, 50], [40, 60, 110], [240, 220, 60]], dtype=np.uint8)  # цвета классов


# ----------------------------------------------------------------- утилиты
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


def denormalize(t: torch.Tensor) -> np.ndarray:
    img = t.cpu().numpy().transpose(1, 2, 0) * np.array(STD) + np.array(MEAN)
    return np.clip(img, 0, 1)


def colorize(mask: np.ndarray) -> np.ndarray:
    return PALETTE[mask]


def overlay(img: np.ndarray, mask: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    return np.clip((1 - alpha) * img + alpha * colorize(mask) / 255.0, 0, 1)


# ----------------------------------------------------------------- данные
class PetSegmentation(Dataset):

    def __init__(self, base, indices, size: int, augment: bool = False):
        self.base, self.indices, self.size, self.augment = base, list(indices), size, augment

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        img, mask = self.base[self.indices[i]]
        img = TF.resize(img, [self.size, self.size], InterpolationMode.BILINEAR)
        mask = TF.resize(mask, [self.size, self.size], InterpolationMode.NEAREST)  # метки не интерполируем
        if self.augment and random.random() < 0.5:  # одинаковое отражение для картинки и маски
            img, mask = TF.hflip(img), TF.hflip(mask)
        img = TF.normalize(TF.to_tensor(img), MEAN, STD)
        mask = torch.from_numpy(np.array(mask)).long() - 1
        if torch.any((mask < 0) | (mask >= NUM_CLASSES)):
            raise ValueError("Маска содержит недопустимые метки классов")
        return img, mask


def build_loaders(root: Path, size: int, batch_size: int, val_frac: float, seed: int,
                  workers: int, augment: bool):
    kw = dict(root=str(root), target_types="segmentation", download=True)
    trainval = datasets.OxfordIIITPet(split="trainval", **kw)  # 3680 изображений
    test = datasets.OxfordIIITPet(split="test", **kw)  # 3669 изображений

    rng = np.random.RandomState(seed)
    idx = rng.permutation(len(trainval))
    n_val = int(len(idx) * val_frac)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    train_ds = PetSegmentation(trainval, train_idx, size, augment=augment)
    val_ds = PetSegmentation(trainval, val_idx, size)
    test_ds = PetSegmentation(test, range(len(test)), size)
    print(f"train: {len(train_ds)}, val: {len(val_ds)}, test: {len(test_ds)}")

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size, shuffle=True, num_workers=workers, pin_memory=pin)
    val_loader = DataLoader(val_ds, batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    test_loader = DataLoader(test_ds, batch_size, shuffle=False, num_workers=workers, pin_memory=pin)
    return train_ds, val_ds, test_ds, train_loader, val_loader, test_loader


# ----------------------------------------------------------------- модели
def double_conv(c_in: int, c_out: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
        nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(inplace=True),
    )


class UNet(nn.Module):

    def __init__(self, num_classes: int, base: int = 32):
        super().__init__()
        ch = [base, base * 2, base * 4, base * 8]
        self.encoders = nn.ModuleList()
        c_in = 3
        for c in ch:
            self.encoders.append(double_conv(c_in, c))
            c_in = c
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(ch[-1], ch[-1] * 2)
        self.ups = nn.ModuleList()
        self.decoders = nn.ModuleList()
        c_in = ch[-1] * 2
        for c in reversed(ch):
            self.ups.append(nn.ConvTranspose2d(c_in, c, 2, stride=2))
            self.decoders.append(double_conv(c * 2, c))
            c_in = c
        self.head = nn.Conv2d(ch[0], num_classes, 1)

    def forward(self, x):
        skips = []
        for enc in self.encoders:
            x = enc(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bottleneck(x)
        for up, dec, skip in zip(self.ups, self.decoders, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([x, skip], dim=1))
        return self.head(x)


class ResNetUNet(nn.Module):

    def __init__(self, num_classes: int, pretrained: bool):
        super().__init__()
        r = models.resnet18(weights=models.ResNet18_Weights.DEFAULT if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2,  64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.d4 = double_conv(512 + 256, 256)
        self.d3 = double_conv(256 + 128, 128)
        self.d2 = double_conv(128 + 64, 64)
        self.d1 = double_conv(64 + 64, 64)
        self.head = nn.Conv2d(64, num_classes, 1)

    @staticmethod
    def _up(x, ref):
        return F.interpolate(x, size=ref.shape[2:], mode="bilinear", align_corners=False)

    def forward(self, x):
        size = x.shape[2:]
        s0 = self.stem(x)
        s1 = self.l1(self.pool(s0))
        s2 = self.l2(s1)
        s3 = self.l3(s2)
        s4 = self.l4(s3)
        x = self.d4(torch.cat([self._up(s4, s3), s3], 1))
        x = self.d3(torch.cat([self._up(x, s2), s2], 1))
        x = self.d2(torch.cat([self._up(x, s1), s1], 1))
        x = self.d1(torch.cat([self._up(x, s0), s0], 1))
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)  # возвращаем исходный размер
        return self.head(x)


def build_model(name: str, base: int, pretrained: bool) -> nn.Module:
    if name == "unet":
        return UNet(NUM_CLASSES, base)
    if name == "resnet18":
        return ResNetUNet(NUM_CLASSES, pretrained)
    raise ValueError(name)


# ----------------------------------------------------------------- функция потерь и метрики
def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1)
    one_hot = F.one_hot(target, NUM_CLASSES).permute(0, 3, 1, 2).float()
    inter = (probs * one_hot).sum(dim=(0, 2, 3))
    union = probs.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))
    return 1 - ((2 * inter + eps) / (union + eps)).mean()


class Loss(nn.Module):

    def __init__(self, use_dice: bool):
        super().__init__()
        self.ce, self.use_dice = nn.CrossEntropyLoss(), use_dice

    def forward(self, logits, target):
        loss = self.ce(logits, target)
        return loss + dice_loss(logits, target) if self.use_dice else loss


def confusion_from(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    idx = target.reshape(-1) * NUM_CLASSES + pred.reshape(-1)
    return torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).cpu()


def metrics_from_confusion(cm: torch.Tensor) -> dict:
    cm = cm.double()
    tp = cm.diag()
    iou = tp / (cm.sum(0) + cm.sum(1) - tp).clamp(min=1)
    dice = 2 * tp / (cm.sum(0) + cm.sum(1)).clamp(min=1)
    return {"pixel_acc": (tp.sum() / cm.sum()).item(), "miou": iou.mean().item(),
            "iou": iou.tolist(), "dice": dice.tolist(), "mdice": dice.mean().item()}


# ----------------------------------------------------------------- обучение / оценка
def train_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        loss = criterion(model(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, per_image: bool = False):
    model.eval()
    total, n = 0.0, 0
    cm = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    scores = []
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        total += criterion(out, y).item() * x.size(0)
        n += x.size(0)
        pred = out.argmax(1)
        cm += confusion_from(pred, y)
        if per_image:  # mIoU по каждому изображению (для поиска лучших и худших примеров)
            for p, t in zip(pred, y):
                c = confusion_from(p, t).double()
                tp = c.diag()
                union = c.sum(0) + c.sum(1) - tp
                present = union > 0
                scores.append((tp[present] / union[present]).mean().item())
    res = metrics_from_confusion(cm)
    res["loss"] = total / n
    return res, cm, scores


@torch.no_grad()
def predict_masks(model, ds, indices, device):
    model.eval()
    imgs = torch.stack([ds[i][0] for i in indices]).to(device)
    return model(imgs).argmax(1).cpu().numpy()


# ----------------------------------------------------------------- визуализация
def plot_dataset_samples(ds, path, n=6):
    fig, axes = plt.subplots(2, n, figsize=(2.6 * n, 5.4))
    for j in range(n):
        img, mask = ds[j * (len(ds) // n)]
        axes[0, j].imshow(denormalize(img))
        axes[1, j].imshow(colorize(mask.numpy()))
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    axes[0, 0].set_title("Изображение", loc="left", fontsize=9)
    axes[1, 0].set_title("Маска", loc="left", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=PALETTE[i] / 255) for i in range(NUM_CLASSES)]
    fig.legend(handles, CLASS_NAMES, loc="lower center", ncol=NUM_CLASSES)
    fig.suptitle("Примеры датасета Oxford-IIIT Pet")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_history(h, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4))
    a1.plot(h["train_loss"], label="train")
    a1.plot(h["val_loss"], label="val")
    a1.set_title("Loss")
    a2.plot(h["val_miou"], label="val mIoU")
    a2.plot(h["val_dice"], label="val mDice")
    a2.set_title("Качество на val")
    for a in (a1, a2):
        a.set_xlabel("Эпоха")
        a.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion(cm, path):
    cmn = cm.numpy() / cm.numpy().sum(1, keepdims=True).clip(1)  # нормировка по истинному классу
    fig, ax = plt.subplots(figsize=(5.5, 5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(NUM_CLASSES))
    ax.set_yticks(range(NUM_CLASSES))
    ax.set_xticklabels(CLASS_NAMES)
    ax.set_yticklabels(CLASS_NAMES)
    ax.set_xlabel("Предсказано")
    ax.set_ylabel("Истинный класс")
    ax.set_title("Матрица ошибок по пикселям (test), доли")
    for i in range(NUM_CLASSES):
        for j in range(NUM_CLASSES):
            ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_predictions(model, ds, indices, scores, device, path, title):
    preds = predict_masks(model, ds, indices, device)
    fig, axes = plt.subplots(len(indices), 4, figsize=(11, 2.8 * len(indices)))
    axes = np.atleast_2d(axes)
    for r, (i, pred) in enumerate(zip(indices, preds)):
        img, gt = ds[i]
        img = denormalize(img)
        axes[r, 0].imshow(img)
        axes[r, 1].imshow(colorize(gt.numpy()))
        axes[r, 2].imshow(colorize(pred))
        axes[r, 3].imshow(overlay(img, pred))
        for c, t in enumerate(["Изображение", "Истинная маска", "Предсказание", "Наложение"]):
            axes[r, c].axis("off")
            if r == 0:
                axes[r, c].set_title(t)
        if scores is not None:
            axes[r, 2].set_title(f"mIoU = {scores[i]:.3f}", fontsize=10,
                                 color="green" if scores[i] >= 0.8 else "red")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------- сегментация собственного изображения
@torch.no_grad()
def predict_file(args, device, out):
    image_path = Path(args.predict)
    if not image_path.is_file():
        raise FileNotFoundError(f"Изображение не найдено: {image_path}")
    ckpt_path = Path(args.checkpoint) if args.checkpoint else out / "best_model.pt"
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Модель не найдена: {ckpt_path}. Сначала обучите модель.")
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "state_dict" not in checkpoint:
        raise ValueError("Неподдерживаемый формат модели. Обучите модель новой версией lab4.py")
    size = checkpoint["img_size"]
    model = build_model(checkpoint["model"], checkpoint["base"], False).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    original = Image.open(image_path).convert("RGB")
    resized = TF.resize(original, [size, size], InterpolationMode.BILINEAR)
    tensor = TF.normalize(TF.to_tensor(resized), MEAN, STD).unsqueeze(0).to(device)
    pred = model(tensor).argmax(1).squeeze(0).cpu().numpy().astype(np.uint8)
    mask = Image.fromarray(pred, mode="L").resize(original.size, resample=Image.Resampling.NEAREST)
    mask_np = np.asarray(mask)
    color = Image.fromarray(colorize(mask_np), mode="RGB")
    blended = Image.blend(original, color, alpha=0.45)
    stem = image_path.stem
    color.save(out / f"{stem}_mask.png")
    blended.save(out / f"{stem}_overlay.png")
    # Бинарная маска животного (белое = животное)
    Image.fromarray(((mask_np == 0) * 255).astype(np.uint8)).save(out / f"{stem}_pet_binary.png")
    print("Сегментация завершена:", out.resolve())


# ----------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", type=str, default="data", help="папка для датасета (скачивается при первом запуске)")
    p.add_argument("--model", choices=["unet", "resnet18"], default="unet")
    p.add_argument("--pretrained", action="store_true", help="предобученный энкодер для resnet18")
    p.add_argument("--base", type=int, default=32, help="число каналов первого блока U-Net (16 - быстрее)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--img_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--no_dice", action="store_true", help="использовать только кросс-энтропию")
    p.add_argument("--augment", action="store_true", help="горизонтальное отражение train")
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out_dir", type=str, default="results_lab4")
    p.add_argument("--predict", type=str, default=None, help="путь к собственному изображению")
    p.add_argument("--checkpoint", type=str, default=None, help="путь к весам для --predict")
    args = p.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.img_size < 32 or args.img_size % 32 != 0:
        p.error("epochs и batch_size должны быть >= 1; img_size >= 32 и кратен 32")
    if not (0 < args.val_frac < 1):
        p.error("val_frac должен находиться между 0 и 1")
    if args.lr <= 0 or args.base < 1 or args.workers < 0:
        p.error("lr > 0, base >= 1, workers >= 0")
    set_seed(args.seed)
    device = get_device()
    print("Устройство:", device)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    if args.predict:
        predict_file(args, device, out)
        return

    train_ds, val_ds, test_ds, train_loader, val_loader, test_loader = build_loaders(
        Path(args.data_dir), args.img_size, args.batch_size, args.val_frac, args.seed,
        args.workers, args.augment)
    plot_dataset_samples(test_ds, out / "00_dataset_samples.png")

    model = build_model(args.model, args.base, args.pretrained).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Модель: {args.model}, параметров: {n_params:,}")

    criterion = Loss(use_dice=not args.no_dice)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

    hist = {"train_loss": [], "val_loss": [], "val_miou": [], "val_dice": []}
    best, ckpt = -1.0, out / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tl = train_epoch(model, train_loader, criterion, optimizer, device)
        val, _, _ = evaluate(model, val_loader, criterion, device)
        scheduler.step(val["loss"])
        hist["train_loss"].append(tl)
        hist["val_loss"].append(val["loss"])
        hist["val_miou"].append(val["miou"])
        hist["val_dice"].append(val["mdice"])
        if val["miou"] > best:
            best = val["miou"]
            torch.save({"state_dict": model.state_dict(), "model": args.model,
                        "base": args.base, "img_size": args.img_size,
                        "num_classes": NUM_CLASSES}, ckpt)
        print(f"Эпоха {epoch:02d}/{args.epochs} | train loss {tl:.4f} | val loss {val['loss']:.4f} | "
              f"val mIoU {val['miou']:.4f} | val acc {val['pixel_acc']:.4f} | {time.time() - t0:.0f} c")

    plot_history(hist, out / "01_history.png")

    # Итоговая оценка лучшей модели на test
    model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True)["state_dict"])
    test, cm, scores = evaluate(model, test_loader, criterion, device, per_image=True)
    print("\n=== TEST ===")
    print(f"Pixel accuracy: {test['pixel_acc']:.4f} | mIoU: {test['miou']:.4f} | mDice: {test['mdice']:.4f}")
    lines = [f"{'Класс':<12}{'IoU':>8}{'Dice':>8}"]
    for i, name in enumerate(CLASS_NAMES):
        lines.append(f"{name:<12}{test['iou'][i]:>8.4f}{test['dice'][i]:>8.4f}")
    lines.append(f"{'среднее':<12}{test['miou']:>8.4f}{test['mdice']:>8.4f}")
    report = "\n".join(lines)
    print(report)
    (out / "per_class_metrics.txt").write_text(report, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(
        {"best_val_miou": best, "test": test, "params": n_params, "history": hist, "args": vars(args)},
        ensure_ascii=False, indent=2), encoding="utf-8")

    plot_confusion(cm, out / "02_confusion_matrix.png")

    rng = np.random.RandomState(args.seed)
    rand_idx = rng.choice(len(test_ds), 6, replace=False).tolist()
    plot_predictions(model, test_ds, rand_idx, scores, device, out / "03_predictions.png",
                     "Примеры сегментации (случайные изображения test)")
    order = np.argsort(scores)
    plot_predictions(model, test_ds, order[-4:][::-1].tolist(), scores, device, out / "04_best.png",
                     "Лучшие предсказания (по mIoU на изображение)")
    plot_predictions(model, test_ds, order[:4].tolist(), scores, device, out / "05_worst.png",
                     "Худшие предсказания (по mIoU на изображение)")
    print(f"\nВсе результаты сохранены в: {out.resolve()}")


if __name__ == "__main__":
    main()
