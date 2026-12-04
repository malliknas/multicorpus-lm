import json

import numpy as np
import pytest

from multicorpus.artifacts import load_run, record_artifacts
from multicorpus.data import Vocabulary


@pytest.fixture
def saved_run(tmp_path):
    from multicorpus.model import build_model
    model = build_model(4, context=8, embedding_dim=8, num_heads=2,
                        ff_dim=16, blocks=1, dropout=0)
    model.save(tmp_path / "model.keras")
    Vocabulary(["<unk>", "my", "skills", "python"]).save(tmp_path / "vocabulary.json")
    config = {"context": 8}
    record_artifacts(tmp_path, config)
    return tmp_path, model, config


def test_saved_run_loads_with_matching_predictions(saved_run):
    run, original, _ = saved_run
    loaded, vocab, config = load_run(run)
    tokens = np.array([[1, 2, 3]], dtype=np.int32)
    np.testing.assert_allclose(original(tokens, training=False), loaded(tokens, training=False), atol=1e-6)
    assert vocab.tokens == ["<unk>", "my", "skills", "python"] and config["context"] == 8


def test_reordered_vocabulary_with_same_size_is_detected(saved_run):
    run, _, _ = saved_run
    Vocabulary(["<unk>", "python", "skills", "my"]).save(run / "vocabulary.json")
    with pytest.raises(ValueError, match="vocabulary.json.*recorded hash"):
        load_run(run)


def test_changed_model_file_is_detected(saved_run):
    run, _, _ = saved_run
    with (run / "model.keras").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="model.keras.*recorded hash"):
        load_run(run)


def test_run_without_hashes_remains_loadable(saved_run):
    run, _, _ = saved_run
    (run / "config.json").write_text(json.dumps({"context": 8}), encoding="utf-8")
    model, vocab, _ = load_run(run)
    assert model.output_shape[-1] == len(vocab.tokens) == 4


def test_mismatched_dimensions_without_hashes_are_rejected(saved_run):
    run, _, _ = saved_run
    (run / "config.json").write_text(json.dumps({"context": 8}), encoding="utf-8")
    Vocabulary(["<unk>", "my"]).save(run / "vocabulary.json")
    with pytest.raises(ValueError, match="output size"):
        load_run(run)


def test_context_mismatch_is_rejected(saved_run):
    run, _, config = saved_run
    config["context"] = 128
    (run / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="configured context"):
        load_run(run)


@pytest.mark.parametrize("config", [[], {}, {"context": "8"}, {"context": True}, {"context": 0}])
def test_invalid_configuration_is_rejected_before_loading_model(tmp_path, config):
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="config.json"):
        load_run(tmp_path)


@pytest.mark.parametrize("tokens", [{"<unk>": 0}, ["<unk>", 7], ["<unk>", []],
                                   ["<unk>", ""], ["<unk>"], ["<unk>", "my", "my"]])
def test_malformed_vocabulary_is_rejected(tmp_path, tokens):
    path = tmp_path / "vocabulary.json"
    path.write_text(json.dumps(tokens), encoding="utf-8")
    with pytest.raises(ValueError, match="Vocabulary must"):
        Vocabulary.load(path)

