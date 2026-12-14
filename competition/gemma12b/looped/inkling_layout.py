"""Versioned E4B Inkling loop boundaries shared by training and serving."""

from typing import NamedTuple

E4B_CORE_END = 24
INKLING_V1_CORE_START = 12
ATTENTION_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
ATTENTION_NORMS = ("q_norm", "k_norm")
BLOCK_NORMS = ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm")
PLE_INPUT_MODULES = (
    "second_pass_embed_tokens_per_layer",
    "second_pass_per_layer_model_projection",
    "second_pass_per_layer_projection_norm",
)
PLE_LAYER_MODULES = ("per_layer_input_gate", "per_layer_projection", "post_per_layer_input_norm")
DIFFERENTIAL_CONFIG = {
    "diff_q_ref": "pass1_query_on_pre_reader_input",
    "diff_share_pass2_kv": True,
    "diff_detach_q_ref": False,
    "diff_lambda_init": 0.25,
}


class E4BLoopLayout(NamedTuple):
    core_start: int
    max_passes: int
    separate_second_pass_attention: bool = False
    pass_specific_ple: bool = False
    separate_second_pass_norms: bool = False
    differential_attention: bool = False

    @property
    def core_layers(self):
        return E4B_CORE_END - self.core_start

    @property
    def message_block_size(self):
        return self.core_layers // 2


E4B_LOOP_LAYOUTS = {
    "1.0": E4BLoopLayout(INKLING_V1_CORE_START, 3),
    "2.0": E4BLoopLayout(6, 2),
    "3.0": E4BLoopLayout(6, 2, separate_second_pass_attention=True),
    "4.0": E4BLoopLayout(6, 2, separate_second_pass_attention=True, pass_specific_ple=True, separate_second_pass_norms=True),
    "5.0": E4BLoopLayout(6, 2, separate_second_pass_attention=True, separate_second_pass_norms=True),
    "6.0": E4BLoopLayout(
        6, 2, separate_second_pass_attention=True, separate_second_pass_norms=True, differential_attention=True
    ),
}


def configure_differential_attention(config):
    for name, expected in DIFFERENTIAL_CONFIG.items():
        if getattr(config, name, expected) != expected:
            raise ValueError(f"Inkling v6.0 requires {name}={expected!r}")
        setattr(config, name, expected)


def e4b_loop_layout(arch_version, variant, *, pass_specific_ple=False):
    if arch_version not in E4B_LOOP_LAYOUTS:
        raise ValueError(f"Unknown E4B Inkling architecture version {arch_version!r}")
    if variant != "inkling" and arch_version != "1.0":
        raise ValueError(f"E4B architecture v{arch_version} requires the Inkling variant")
    if pass_specific_ple and arch_version == "3.0":
        return E4BLoopLayout(6, 2, pass_specific_ple=True)
    layout = E4B_LOOP_LAYOUTS[arch_version]
    if pass_specific_ple and not layout.pass_specific_ple:
        raise ValueError("Pass-specific PLE requires Inkling architecture v3.0 or v4.0")
    return layout
