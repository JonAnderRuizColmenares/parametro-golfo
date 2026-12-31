"""GPT-2 Small como arquitectura de preentrenamiento en JARC-LLM."""

from torch import Tensor
from transformers import GPT2Config, GPT2LMHeadModel

from architecture.attention import BLOCK_ATTENTION_BACKEND, CausalBlockAttention, register_block_attention
from architecture.base import CausalArchitecture
from schemas.architecture import (
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    ArchitectureInput,
    ArchitectureOutput,
    GPT2ArchitectureConfig,
)


class ArquitecturaGPT2(CausalArchitecture[GPT2ArchitectureConfig]):
    config_schema = GPT2ArchitectureConfig
    dense_flops_estimate = True

    def __init__(self, config: GPT2ArchitectureConfig) -> None:
        super().__init__(config)
        backend = config.attention_backend
        blocks = config.block_attention
        if blocks is not None:
            register_block_attention()
            backend = BLOCK_ATTENTION_BACKEND
        self.model = GPT2LMHeadModel(
            GPT2Config(
                vocab_size=config.vocab_size,
                n_positions=config.context_length,
                n_embd=config.width,
                n_layer=config.layers,
                n_head=config.attention.heads,
                n_inner=config.feed_forward.hidden_size,
                activation_function="gelu_new",
                layer_norm_epsilon=config.layer_norm_epsilon,
                embd_pdrop=config.dropout,
                attn_pdrop=config.dropout if config.attention_dropout is None else config.attention_dropout,
                resid_pdrop=config.dropout,
                tie_word_embeddings=True,
                bos_token_id=BOS_TOKEN_ID,
                eos_token_id=EOS_TOKEN_ID,
                use_cache=False,
                attn_implementation=backend,
            )
        )
        if blocks is not None:
            for index, layer in enumerate(self.model.transformer.h, start=1):
                if index % blocks.global_every:
                    layer.attn.jarc_block_attention = CausalBlockAttention(blocks.block_size)

    def forward(self, inputs: ArchitectureInput) -> ArchitectureOutput:
        ids = self._checked_input_ids(inputs)
        return ArchitectureOutput(logits=self.training_logits(ids))

    def training_logits(self, input_ids: Tensor) -> Tensor:
        return self.model(input_ids=input_ids).logits
