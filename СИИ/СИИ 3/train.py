"""Пример: python train.py --data sample_dataset.txt --epochs 5"""
import argparse
from core import train


def main():
    parser = argparse.ArgumentParser(description="Обучение символьной LSTM на своём тексте")
    parser.add_argument("--data", required=True, help="Путь к .txt/.md/.csv/.json/.jsonl")
    parser.add_argument("--column", default=None, help="Название столбца CSV или поля JSON")
    parser.add_argument("--save", default="models/last_model.pt")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--seq-len", type=int, default=80)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--max-chars", type=int, default=500000, help="0 = весь файл")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    def show_progress(epoch, total, row):
        val = "" if row["val_loss"] is None else f", val_loss={row['val_loss']:.4f}"
        print(f"Эпоха {epoch}/{total}: train_loss={row['train_loss']:.4f}{val}", flush=True)

    summary = train(
        dataset_path=args.data, column=args.column, save_path=args.save,
        epochs=args.epochs, sequence_length=args.seq_len, stride=args.stride,
        batch_size=args.batch_size, embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size, num_layers=args.num_layers,
        dropout=args.dropout, learning_rate=args.lr, max_chars=args.max_chars,
        device=args.device, seed=args.seed, progress_callback=show_progress,
    )
    print(f"\nОбучение завершено за {summary['seconds']} с. Сохранено: {summary['path']}")
    print(f"Символов: {summary['characters']}, размер словаря: {summary['vocab_size']}")


if __name__ == "__main__":
    main()
