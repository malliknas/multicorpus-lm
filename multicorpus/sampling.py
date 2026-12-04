"""Numerically stable temperature/top-k sampling from logits."""
import numpy as np


def sample_token(logits, rng, temperature=0.8, top_k=20, repetition_penalty=1.1, recent=()):
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be finite and positive.")
    if not isinstance(top_k, (int, np.integer)) or top_k < 0:
        raise ValueError("top_k must be a nonnegative integer (0 disables filtering).")
    if not np.isfinite(repetition_penalty) or repetition_penalty < 1:
        raise ValueError("repetition_penalty must be finite and at least 1.")
    scores = np.asarray(logits, dtype=np.float64).copy()
    if scores.ndim != 1 or len(scores) < 2 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite vocabulary vector with at least two entries.")
    with np.errstate(over="ignore"):
        for token_id in set(recent):
            scores[token_id] = (scores[token_id] / repetition_penalty if scores[token_id] > 0
                                else scores[token_id] * repetition_penalty)
    if not np.isfinite(scores[1:]).all():
        raise ValueError("Repetition penalty overflows the logits; use a smaller value.")
    scores[0] = -np.inf  # Do not emit the unknown token.
    if top_k:
        keep = np.argsort(scores)[-min(top_k, len(scores) - 1):]
        mask = np.ones(len(scores), dtype=bool)
        mask[keep] = False
        scores[mask] = -np.inf
    # Center before dividing: even a tiny positive temperature leaves the maximum
    # at zero. Overflow of negative differences simply gives zero probability.
    with np.errstate(over="ignore", under="ignore"):
        probabilities = np.exp((scores - np.max(scores)) / temperature)
    probabilities /= probabilities.sum()
    return int(rng.choice(len(scores), p=probabilities))


def generate(model, vocab, prompt, context, num_tokens=50, temperature=0.8,
             top_k=20, repetition_penalty=1.1, seed=42):
    from .data import words
    token_ids = vocab.encode(words(prompt))
    if not token_ids or all(token == 0 for token in token_ids):
        raise ValueError("Prompt must contain at least one word from the training vocabulary.")
    if context < 2 or num_tokens < 1:
        raise ValueError("context must be at least 2 and num_tokens must be positive.")
    rng = np.random.default_rng(seed)
    continuation = []
    for _ in range(num_tokens):
        logits = np.asarray(model(np.asarray([token_ids[-context:]], dtype=np.int32), training=False))[0, -1]
        next_id = sample_token(logits, rng, temperature, top_k, repetition_penalty, token_ids[-20:])
        token_ids.append(next_id)
        continuation.append(vocab.tokens[next_id])
    return prompt.rstrip() + " " + " ".join(continuation)
