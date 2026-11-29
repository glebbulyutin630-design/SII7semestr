
from pathlib import Path

import gradio as gr
from core import generate, train


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "last_model.pt"


def train_from_upload(file, column, epochs, sequence_length, hidden_size,
                      batch_size, progress=gr.Progress()):
    if not file:
        raise gr.Error("Выберите файл датасета.")
    logs = []

    def on_progress(epoch, total, row):
        progress(epoch / total, desc=f"Обучение: эпоха {epoch}/{total}")
        logs.append(
            f"Эпоха {epoch}/{total}: loss={row['train_loss']:.4f}" +
            (f", val_loss={row['val_loss']:.4f}" if row['val_loss'] is not None else "")
        )

    try:
        summary = train(
            dataset_path=file, column=column.strip() or None, save_path=str(MODEL_PATH),
            epochs=int(epochs), sequence_length=int(sequence_length),
            hidden_size=int(hidden_size), batch_size=int(batch_size),
            progress_callback=on_progress,
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc
    message = (
        f"Готово! Датасет: {summary['characters']} символов; "
        f"алфавит: {summary['vocab_size'] - 1} символов; "
        f"устройство: {summary['device']}; время: {summary['seconds']} с.\n\n" +
        "\n".join(logs) +
        "\n\nМодель сохранена. Откройте вкладку «Генерация»."
    )
    return message, summary["path"]


def generate_from_ui(prompt, length, temperature, top_k):
    if not MODEL_PATH.is_file():
        raise gr.Error("Сначала обучите модель во вкладке «Обучение».")
    try:
        return generate(
            str(MODEL_PATH), prompt, int(length), float(temperature), int(top_k)
        )
    except Exception as exc:
        raise gr.Error(str(exc)) from exc


with gr.Blocks(title="LSTM — генератор текста") as demo:
    gr.Markdown(
        "# Генерация текста на LSTM\n"
        "Загрузите свой датасет (.txt, .md, .csv, .json, .jsonl), обучите модель "
        "и создавайте продолжения текста. Обучение выполняется локально на вашем компьютере."
    )
    with gr.Tab("1. Обучение"):
        dataset = gr.File(label="Файл датасета", file_types=[".txt", ".md", ".csv", ".json", ".jsonl"], type="filepath")
        column = gr.Textbox(label="Имя текстового столбца (для CSV/JSON)", placeholder="text — можно оставить пустым")
        with gr.Row():
            epochs = gr.Slider(1, 50, value=8, step=1, label="Эпохи")
            seq_len = gr.Slider(16, 256, value=80, step=1, label="Длина последовательности")
        with gr.Row():
            hidden_size = gr.Dropdown([64, 128, 256], value=128, label="Размер LSTM")
            batch_size = gr.Dropdown([16, 32, 64, 128], value=64, label="Размер батча")
        train_button = gr.Button("Обучить модель", variant="primary")
        status = gr.Textbox(label="История обучения", lines=12, interactive=False)
        saved_model = gr.File(label="Скачать обученную модель (.pt)")
        train_button.click(
            train_from_upload,
            inputs=[dataset, column, epochs, seq_len, hidden_size, batch_size],
            outputs=[status, saved_model],
        )
    with gr.Tab("2. Генерация"):
        prompt = gr.Textbox(label="Начало текста", lines=3, value="Однажды ")
        with gr.Row():
            gen_len = gr.Slider(50, 2000, value=400, step=10, label="Новых символов")
            temperature = gr.Slider(0.2, 1.5, value=0.8, step=0.05, label="Температура")
            top_k = gr.Slider(0, 100, value=20, step=1, label="Top-k (0 = без ограничения)")
        gen_button = gr.Button("Сгенерировать текст", variant="primary")
        result = gr.Textbox(label="Результат", lines=14, buttons=["copy"])
        gen_button.click(generate_from_ui,
                         inputs=[prompt, gen_len, temperature, top_k], outputs=result)
    gr.Markdown(
        "**Важно:** это символьная LSTM, а не большая языковая модель. "
        "Для осмысленных текстов нужен достаточно большой и однородный датасет; "
        "на маленьком файле результат может быть бессвязным."
    )


if __name__ == "__main__":
    demo.launch(inbrowser=True, show_error=True)
