"""Пример: python generate.py --prompt 'Однажды' --length 500"""
import argparse
from core import generate


def main():
    parser = argparse.ArgumentParser(description="Генерация продолжения текста LSTM")
    parser.add_argument("--model", default="models/last_model.pt")
    parser.add_argument("--prompt", default="Однажды")
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=20, help="0 = без ограничения")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    print(generate(args.model, args.prompt, args.length,
                   args.temperature, args.top_k, args.device, args.seed))


if __name__ == "__main__":
    main()
