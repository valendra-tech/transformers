# SPDX-License-Identifier: Apache-2.0
import re

import numpy as np

from ...feature_extraction_utils import BatchFeature
from ...processing_utils import ProcessorMixin
from ..qwen2.tokenization_qwen2 import Qwen2Tokenizer


class SherryOmniProcessor(ProcessorMixin):
    """Expand each audio marker to the number of paired FastConformer frames."""

    def __init__(self, feature_extractor, tokenizer, chat_template=None):
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template)
        self.audio_token = "<|audio_pad|>"
        self.audio_token_id = tokenizer.convert_tokens_to_ids(self.audio_token)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kwargs):
        processor = super().from_pretrained(pretrained_model_name_or_path, **kwargs)
        options = {k: kwargs[k] for k in ("revision", "token", "local_files_only", "cache_dir") if k in kwargs}
        processor.speech_tokenizer = Qwen2Tokenizer.from_pretrained(
            pretrained_model_name_or_path, subfolder="speech_tokenizer", **options
        )
        return processor

    def speech_ids(self, prompt_ids, answer_ids):
        """Retokenize the final user turn and visible answer in the speech vocabulary."""
        prompt = self.tokenizer.decode(prompt_ids, skip_special_tokens=False)
        answer = self.tokenizer.decode(answer_ids, skip_special_tokens=False)
        answer = answer.partition("<|im_end|>")[0].partition("<|endoftext|>")[0].strip()
        if prompt.rstrip().endswith("<think>") or answer.startswith("<think>"):
            _, end, answer = answer.partition("</think>")
            if not end:
                raise ValueError("Unclosed reasoning block")
        if not answer.strip() or any(tag in answer for tag in ("<think>", "</think>", "<|")):
            raise ValueError("No safe visible answer after reasoning")
        question = prompt.rpartition("<|im_start|>user\n")[2].partition("<|im_end|>")[0]
        if "<|" in question:
            question = ""
        user = self.speech_tokenizer.encode(f"<|im_start|>user\n{question}<|im_end|>\n", add_special_tokens=False)
        assistant = self.speech_tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
        visible = self.speech_tokenizer.encode(" ".join(answer.split()), add_special_tokens=False)
        return user + assistant + visible, len(user)

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "audio_features", "audio_mask", "audio_lengths"]

    def __call__(self, text=None, audio=None, sampling_rate=16000, return_tensors="pt", **kwargs):
        prompts = [text] if isinstance(text, str) else list(text or [])
        if not prompts:
            raise ValueError("Provide text with one placeholder for each audio clip")
        waves = [] if audio is None else list(audio) if isinstance(audio, (list, tuple)) else [audio]
        if waves and np.isscalar(waves[0]):
            waves = [np.asarray(waves)]
        if sum(p.count(self.audio_token) for p in prompts) != len(waves):
            raise ValueError("Expected one audio placeholder per clip")
        data = {}
        if waves:
            if sampling_rate != 16000 or any(
                np.ndim(x) != 1 or not 0 < len(x) <= 480000 or not np.isfinite(x).all() for x in waves
            ):
                raise ValueError("Expected finite mono audio at 16 kHz, up to 30 seconds per clip")
            features = self.feature_extractor(waves, sampling_rate=sampling_rate, return_tensors="np")
            lengths = (features.attention_mask.sum(-1) + 15) // 16
            sizes = iter(lengths)
            prompts = [
                re.sub(re.escape(self.audio_token), lambda _: self.audio_token * int(next(sizes)), p) for p in prompts
            ]
            data.update(
                audio_features=features.input_features, audio_mask=features.attention_mask, audio_lengths=lengths
            )
        tokens = self.tokenizer(prompts, **kwargs)
        if waves and sum(row.count(self.audio_token_id) for row in tokens.input_ids) != lengths.sum():
            raise ValueError("Audio placeholder expansion was truncated or tokenized incorrectly")
        return BatchFeature(data={**tokens, **data}, tensor_type=return_tensors)


__all__ = ["SherryOmniProcessor"]
