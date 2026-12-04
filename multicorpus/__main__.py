"""Command-line interface for dataset inspection, training, and generation."""
import argparse
import json
import math
from pathlib import Path

from .data import prepare, specifications


def prepare_arguments(args):
    specs = specifications(args.data, args.manifest, args.text_field)
    return prepare(specs, context=args.context, stride=args.stride,
                   validation_fraction=args.validation_fraction, max_vocab=args.vocab_size, seed=args.seed)


def inspect(args):
    print(json.dumps(prepare_arguments(args).report, indent=2))


def train(args):
    if args.epochs < 1 or args.batch_size < 1:
        raise ValueError("epochs and batch-size must be positive.")
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory is not empty. Use a new --output for each experiment.")
    corpus = prepare_arguments(args)
    import tensorflow as tf
    from .artifacts import record_artifacts
    from .model import build_model

    tf.keras.utils.set_random_seed(args.seed)
    model = build_model(len(corpus.vocabulary.tokens), context=args.context,
                        embedding_dim=args.embedding_dim, num_heads=args.heads,
                        ff_dim=args.ff_dim, blocks=args.blocks, dropout=args.dropout)
    model.compile(optimizer=tf.keras.optimizers.AdamW(learning_rate=0.001, weight_decay=0.01),
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")])
    output.mkdir(parents=True, exist_ok=True)
    corpus.vocabulary.save(output / "vocabulary.json")
    config = {key: value for key, value in vars(args).items() if key != "handler"}
    config["tensorflow_version"] = tf.__version__
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output / "datasets.json").write_text(json.dumps(corpus.report, indent=2), encoding="utf-8")
    training = corpus.tf_dataset(batch_size=args.batch_size, seed=args.seed)
    validation = corpus.tf_dataset("validation", batch_size=args.batch_size)
    model.summary()
    history = model.fit(training, validation_data=validation, epochs=args.epochs, verbose=2, shuffle=False,
                        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3,
                                                                   restore_best_weights=True),
                                   tf.keras.callbacks.CSVLogger(str(output / "history.csv"))])
    model.save(output / "model.keras")
    record_artifacts(output, config)

    def evaluate(data):
        result = model.evaluate(data, verbose=0, return_dict=True)
        return {"loss": result["loss"], "accuracy": result["accuracy"],
                "perplexity": math.exp(min(result["loss"], 80))}

    metrics = {"combined_validation": evaluate(validation), "per_dataset": {},
               "parameters": model.count_params(), "epochs_run": len(history.history["loss"]),
               "best_epoch": min(range(len(history.history["val_loss"])),
                                 key=lambda index: history.history["val_loss"][index]) + 1}
    for source in corpus.report["datasets"]:
        metrics["per_dataset"][source["name"]] = evaluate(corpus.tf_dataset(
            "validation", dataset=source["name"], batch_size=args.batch_size))
    for name, payload in [("metrics.json", metrics), ("history.json", history.history)]:
        (output / name).write_text(json.dumps(payload, indent=2), encoding="utf-8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(10, 3.5))
    for axis, metric in zip(axes, ["loss", "accuracy"]):
        epochs = range(1, len(history.history[metric]) + 1)
        axis.plot(epochs, history.history[metric], label="Training")
        axis.plot(epochs, history.history["val_" + metric], label="Validation")
        axis.set(xlabel="Epoch", ylabel=metric.title())
        axis.legend()
    figure.tight_layout()
    figure.savefig(output / "training_history.png", dpi=150)
    plt.close(figure)
    print(json.dumps(metrics, indent=2))


def generate(args):
    from .artifacts import load_run
    from .sampling import generate as continue_text
    model, vocabulary, config = load_run(args.run)
    print(continue_text(model, vocabulary, args.prompt, context=config["context"],
                        num_tokens=args.tokens, temperature=args.temperature,
                        top_k=args.top_k, repetition_penalty=args.repetition_penalty, seed=args.seed))


def dataset_options(parser):
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", nargs="+", action="extend", help="One or more TXT, CSV, or JSONL paths")
    source.add_argument("--manifest", help="JSON manifest with per-dataset paths and text fields")
    parser.add_argument("--text-field", default="text")
    parser.add_argument("--context", type=int, default=32)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--vocab-size", type=int, default=4000)
    parser.add_argument("--seed", type=int, default=42)


def main():
    parser = argparse.ArgumentParser(description="Train one causal Transformer on multiple local datasets.")
    commands = parser.add_subparsers(dest="command", required=True)
    inspection = commands.add_parser("inspect", help="Validate inputs and print dataset split statistics")
    dataset_options(inspection)
    inspection.set_defaults(handler=inspect)
    training = commands.add_parser("train", help="Combine datasets and train one model")
    dataset_options(training)
    training.add_argument("--output", default="artifacts/combined")
    for name, default in [("epochs", 20), ("batch-size", 16), ("embedding-dim", 64),
                          ("heads", 4), ("ff-dim", 128), ("blocks", 2)]:
        training.add_argument("--" + name, type=int, default=default)
    training.add_argument("--dropout", type=float, default=0.2)
    training.set_defaults(handler=train)
    generation = commands.add_parser("generate", help="Continue text with a saved combined model")
    generation.add_argument("--run", default="artifacts/combined")
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--tokens", type=int, default=40)
    generation.add_argument("--temperature", type=float, default=0.8)
    generation.add_argument("--top-k", type=int, default=20)
    generation.add_argument("--repetition-penalty", type=float, default=1.1)
    generation.add_argument("--seed", type=int, default=42)
    generation.set_defaults(handler=generate)
    args = parser.parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
