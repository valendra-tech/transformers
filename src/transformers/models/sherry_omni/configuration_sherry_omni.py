# SPDX-License-Identifier: Apache-2.0
from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ..cohere_asr_v2.configuration_cohere_asr_v2 import CohereAsrV2EncoderConfig
from ..qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig, Qwen3OmniMoeTalkerConfig
from ..qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig


@strict
class SherryOmniConfig(PreTrainedConfig):
    """Configuration for continuous audio input and independent speech generation."""

    model_type = "sherry_omni"
    sub_configs_defaults = {
        "thinker_config": Qwen4ExpTextConfig,
        "acoustic_config": CohereAsrV2EncoderConfig,
        "talker_config": Qwen3OmniMoeTalkerConfig,
        "code2wav_config": Qwen3OmniMoeCode2WavConfig,
    }
    thinker_config: dict | PreTrainedConfig | None = None
    acoustic_config: dict | PreTrainedConfig | None = None
    talker_config: dict | PreTrainedConfig | None = None
    code2wav_config: dict | PreTrainedConfig | None = None
    audio_token_id: int = 248076
    sherry_speaker: str = "dave"
    enable_audio_output: bool = True

    def get_text_config(self, decoder=False):
        return self.thinker_config


__all__ = ["SherryOmniConfig"]
