"""Qwen2.5-0.5B como arquitectura de preentrenamiento en JARC-LLM."""

from transformers import Qwen2Config, Qwen2ForCausalLM

from architecture.base import CausalArchitecture
from schemas.architecture import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    ArchitectureInput,
    ArchitectureOutput,
    Qwen25ArchitectureConfig,
)


class ArquitecturaQwen25(CausalArchitecture[Qwen25ArchitectureConfig]):
    config_schema = Qwen25ArchitectureConfig
    dense_flops_estimate = True

    def __init__(self, config: Qwen25ArchitectureConfig) -> None:
        super().__init__(config)
        self.model = Qwen2ForCausalLM(
            Qwen2Config(
                vocab_size=config.vocab_size,
                max_position_embeddings=config.context_length,
                hidden_size=config.width,
                num_hidden_layers=config.layers,
                num_attention_heads=config.attention.heads,
                num_key_value_heads=config.attention.key_value_heads,
                intermediate_size=config.feed_forward.hidden_size,
                hidden_act="silu",
                rms_norm_eps=config.rms_norm_epsilon,
                rope_theta=config.rope_theta,
                attention_dropout=config.attention_dropout,
                use_sliding_window=False,
                tie_word_embeddings=True,
                bos_token_id=BOS_TOKEN_ID,
                eos_token_id=EOS_TOKEN_ID,
                use_cache=False,
            )
        )

    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        ids = self._checked_input_ids(inputs)
        return ArchitectureOutput(logits=self.model(input_ids=ids).logits)
