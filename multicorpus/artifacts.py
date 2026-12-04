"""Save and validate the files belonging to a training run."""
import hashlib
import json
from pathlib import Path
import zipfile

from .data import Vocabulary


ARTIFACT_FILES = ("model.keras", "vocabulary.json")


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_artifacts(run, config):
    """Link the model and token order to this run's configuration."""
    run = Path(run)
    config["artifact_sha256"] = {name: file_hash(run / name) for name in ARTIFACT_FILES}
    (run / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")


def load_run(run):
    import tensorflow as tf
    from .model import PositionalEncoding  # Register the custom layer before loading.

    run = Path(run)
    config = json.loads((run / "config.json").read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("config.json must contain a JSON object.")
    context = config.get("context")
    if type(context) is not int or context < 2:
        raise ValueError("config.json must specify an integer context of at least 2.")

    # Runs created before file hashes were recorded remain loadable. Structural
    # checks below apply to every run, including those without hashes.
    if "artifact_sha256" in config:
        hashes = config["artifact_sha256"]
        if not isinstance(hashes, dict) or set(hashes) != set(ARTIFACT_FILES):
            raise ValueError("config.json must record hashes for model.keras and vocabulary.json.")
        for name in ARTIFACT_FILES:
            if hashes[name] != file_hash(run / name):
                raise ValueError(f"{name} does not match this run's recorded hash. Use the files from the same run.")

    vocab = Vocabulary.load(run / "vocabulary.json")
    try:
        model = tf.keras.models.load_model(run / "model.keras", compile=False)
    except (ValueError, TypeError, OSError, zipfile.BadZipFile) as error:
        raise ValueError(f"Unable to load model.keras: {error}") from error

    if (isinstance(model.output_shape, list) or len(model.output_shape) != 3
            or model.output_shape[-1] != len(vocab.tokens)):
        raise ValueError("The model output size does not match vocabulary.json. Use the files from the same run.")
    positional_layers = [layer for layer in model.layers if isinstance(layer, PositionalEncoding)]
    if len(positional_layers) != 1 or positional_layers[0].max_seq_length != context:
        raise ValueError("The configured context does not match the model's positional encoding.")
    return model, vocab, config
