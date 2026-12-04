"""Serializable causal Transformer layers for word-level next-token prediction."""
import tensorflow as tf
from tensorflow.keras import layers


def _dimension(value, name, minimum=1):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer of at least {minimum}.")
    return value


@tf.keras.utils.register_keras_serializable(package="MultiCorpus")
class PositionalEncoding(layers.Layer):
    """Add sinusoidal positions, computed for the current input length."""

    def __init__(self, max_seq_length, embedding_dim, **kwargs):
        super().__init__(**kwargs)
        self.max_seq_length = _dimension(max_seq_length, "max_seq_length")
        self.embedding_dim = _dimension(embedding_dim, "embedding_dim")

    def build(self, input_shape):
        if len(input_shape) != 3 or input_shape[-1] != self.embedding_dim:
            raise ValueError("PositionalEncoding expects [batch, tokens, embedding_dim].")
        super().build(input_shape)

    def call(self, inputs):
        length = tf.shape(inputs)[1]
        tf.debugging.assert_less_equal(length, self.max_seq_length,
                                       message="Input exceeds the configured context length.")
        positions = tf.cast(tf.range(length)[:, None], tf.float64)
        channels = tf.range(self.embedding_dim)
        exponents = tf.cast(2 * (channels // 2), tf.float64) / self.embedding_dim
        phases = positions / tf.pow(tf.constant(10000.0, tf.float64), exponents[None, :])
        signals = tf.where((channels % 2)[None, :] == 0, tf.sin(phases), tf.cos(phases))
        return inputs + tf.cast(signals[None, :, :], inputs.dtype)

    def get_config(self):
        return dict(super().get_config(), max_seq_length=self.max_seq_length,
                    embedding_dim=self.embedding_dim)


@tf.keras.utils.register_keras_serializable(package="MultiCorpus")
class DecoderBlock(layers.Layer):
    """Causal self-attention and a position-wise feed-forward network."""

    def __init__(self, embedding_dim, num_heads, ff_dim, dropout=0.25, **kwargs):
        super().__init__(**kwargs)
        self.embedding_dim = _dimension(embedding_dim, "embedding_dim")
        self.num_heads = _dimension(num_heads, "num_heads")
        self.ff_dim = _dimension(ff_dim, "ff_dim")
        if self.embedding_dim % self.num_heads:
            raise ValueError("embedding_dim must be divisible by num_heads.")
        if not 0 <= dropout < 1:
            raise ValueError("dropout must be in [0, 1).")
        self.dropout = float(dropout)
        self.attention = layers.MultiHeadAttention(
            num_heads=self.num_heads, key_dim=self.embedding_dim // self.num_heads,
            name="causal_attention")
        self.attention_dropout = layers.Dropout(self.dropout)
        self.attention_norm = layers.LayerNormalization(epsilon=1e-6)
        self.feed_forward = tf.keras.Sequential([
            layers.Dense(self.ff_dim, activation="gelu"),
            layers.Dense(self.embedding_dim),
        ], name="feed_forward")
        self.output_dropout = layers.Dropout(self.dropout)
        self.output_norm = layers.LayerNormalization(epsilon=1e-6)

    def build(self, input_shape):
        if len(input_shape) != 3 or input_shape[-1] != self.embedding_dim:
            raise ValueError("DecoderBlock expects [batch, tokens, embedding_dim].")
        self.attention.build(input_shape, input_shape)
        self.attention_norm.build(input_shape)
        self.feed_forward.build(input_shape)
        self.output_norm.build(input_shape)
        super().build(input_shape)

    def call(self, inputs, training=None):
        attended = self.attention(query=inputs, value=inputs,
                                  use_causal_mask=True, training=training)
        hidden = self.attention_norm(inputs + self.attention_dropout(attended, training=training))
        projected = self.feed_forward(hidden, training=training)
        return self.output_norm(hidden + self.output_dropout(projected, training=training))

    def get_config(self):
        return dict(super().get_config(), embedding_dim=self.embedding_dim,
                    num_heads=self.num_heads, ff_dim=self.ff_dim, dropout=self.dropout)


def build_model(vocab_size, context=64, embedding_dim=96, num_heads=2,
                ff_dim=384, blocks=2, dropout=0.25):
    """Construct a language model with a configurable number of decoder layers."""
    _dimension(vocab_size, "vocab_size", minimum=2)
    _dimension(context, "context", minimum=2)
    _dimension(blocks, "blocks")
    decoder_layers = [DecoderBlock(embedding_dim, num_heads, ff_dim, dropout,
                                   name=f"decoder_{index + 1}") for index in range(blocks)]
    tokens = tf.keras.Input((None,), dtype="int32", name="tokens")
    features = layers.Embedding(vocab_size, embedding_dim, name="token_embedding")(tokens)
    features = PositionalEncoding(context, embedding_dim, name="positions")(features)
    features = layers.Dropout(dropout, name="embedding_dropout")(features)
    for decoder in decoder_layers:
        features = decoder(features)
    predictions = layers.Dense(vocab_size, name="next_token_logits")(features)
    return tf.keras.Model(tokens, predictions, name="multicorpus_lm")
