import numpy as np
import pytest

from multicorpus.sampling import generate, sample_token
from multicorpus.text import Vocabulary


@pytest.mark.parametrize("width,heads,blocks", [(16, 2, 1), (15, 3, 2)])
def test_all_prefixes_are_causal_and_model_reloads(tmp_path, width, heads, blocks):
    import tensorflow as tf
    from multicorpus.model import build_model
    tf.keras.utils.set_random_seed(42)
    model = build_model(20, context=8, embedding_dim=width, num_heads=heads,
                        ff_dim=32, blocks=blocks, dropout=0)
    tokens = np.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=np.int32)
    expected = model(tokens, training=False).numpy()
    for length in range(1, 8):
        changed = tokens.copy()
        changed[:, length:] += 9
        np.testing.assert_allclose(expected[:, :length], model(changed, training=False).numpy()[:, :length], atol=1e-6)
        np.testing.assert_allclose(expected[:, :length], model(tokens[:, :length], training=False), atol=1e-6)
    path = tmp_path / "model.keras"
    model.save(path)
    loaded = tf.keras.models.load_model(path, compile=False)
    np.testing.assert_allclose(expected, loaded(tokens, training=False), atol=1e-6)


@pytest.mark.parametrize("temperature,top_k", [(1e-320, 0), (1e-320, 20), (0.8, 1), (1e308, 2)])
def test_sampling_probabilities_are_finite(temperature, top_k):
    class Capture:
        def choice(self, size, p):
            assert np.isfinite(p).all() and np.isclose(p.sum(), 1) and p[0] == 0
            return int(np.argmax(p))
    sample_token([1e6, -1000, 1000], Capture(), temperature=temperature, top_k=top_k)


def test_long_prompt_and_repeatable_generation():
    vocab = Vocabulary(["<unk>", "the", "experiment", "data"])
    def model(tokens, training=False):
        assert tokens.shape[1] <= 4 and not training
        return np.tile([0, 1, 2, 3], (*tokens.shape, 1))
    prompt = "the experiment " * 20
    first = generate(model, vocab, prompt, context=4, num_tokens=8, seed=42)
    assert first == generate(model, vocab, prompt, context=4, num_tokens=8, seed=42)
    assert len(first.split()) == len(prompt.split()) + 8


def test_empty_prompt_and_invalid_sampling_are_rejected():
    with pytest.raises(ValueError, match="vocabulary"):
        generate(None, Vocabulary(["<unk>", "known"]), "missing", context=4)
    with pytest.raises(ValueError, match="temperature"):
        sample_token([0, 1], np.random.default_rng(42), temperature=0)
