# Copyright 2026 The LIFT authors. Licensed under the Apache License, Version 2.0.
"""Configuration for LIFT (Latent Information Feedback Transformer) language models.

A LIFT model is an OLMo 2 decoder with one extra input: at every position it receives a *state*,
the model's own top-k next-token distribution from the previous position, embedded through the
input embedding matrix and fused into the token embedding before the first layer.
"""

from transformers.models.olmo2.configuration_olmo2 import Olmo2Config


class LiftConfig(Olmo2Config):
    """OLMo 2 configuration plus the two settings of the state channel.

    Args:
        lift_top_k: number of tokens kept in the fed-back distribution (the paper uses 1024).
        lift_temperature: softmax temperature applied to those top-k logits (the paper uses 1.5).
        lift_mode: default inference mode, see `LiftForCausalLM.forward`.
    """

    model_type = "lift"

    def __init__(self, lift_top_k: int = 1024, lift_temperature: float = 1.5, lift_mode: str = "self", **kwargs):
        self.lift_top_k = lift_top_k
        self.lift_temperature = lift_temperature
        self.lift_mode = lift_mode
        super().__init__(**kwargs)
