"""Configuration of LIDM-X, a two-pass typed-decision model on an UltraBERT encoder."""
from transformers import PretrainedConfig


class LidmxConfig(PretrainedConfig):
    """encoder_config: the UltraBERT encoder's config (dict). n_blocks / act: the fusion head (2 blocks, SwiGLU).
    max_len / max_opt_len: token limits of pass A (state + question) and of each option. temperatures: one per
    question type and option-count bucket ("choice|3-4", ...), with per-type fallbacks ("choice"), fitted on held-out
    questions; they rescale confidence, never change the top option."""

    model_type = "lidmx"

    def __init__(self, encoder_config=None, n_blocks=2, act="silu", max_len=1024, max_opt_len=128, temperatures=None,
                 initializer_range=0.02, **kwargs):
        self.encoder_config = encoder_config or {}
        self.n_blocks, self.act = n_blocks, act
        self.max_len, self.max_opt_len = max_len, max_opt_len
        self.temperatures = temperatures or {}
        self.initializer_range = initializer_range
        super().__init__(**kwargs)
