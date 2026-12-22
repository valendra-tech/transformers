# SherryOmni

SherryOmni combines a Qwen4Exp language model with a continuous FastConformer
audio encoder and a speech decoder. There is no transcription step between
the encoder and the language model. The acoustic projector pairs adjacent
frames within each clip. The language model uses the original token IDs
for its n-gram lookup, including at the projected audio positions.

## Local inference

Use the Transformers build containing SherryOmni and a local S320 snapshot.
The example constructs a metadata-only model to plan placement before
loading the weights. The n-gram shards stay in host memory. Moving the whole
model to CUDA would also move that table.

```python
import torch
from transformers import AutoConfig, AutoModelForMultimodalLM, AutoProcessor

path = "./s320"
processor = AutoProcessor.from_pretrained(path)
config = AutoConfig.from_pretrained(path)
with torch.device("meta"):
    skeleton = AutoModelForMultimodalLM.from_config(config, dtype=torch.bfloat16)
model = AutoModelForMultimodalLM.from_pretrained(
    path, dtype=torch.bfloat16, device_map=skeleton.single_device_map("cuda:0")
)

messages = [{"role": "user", "content": "Say good morning in Spanish."}]
prompt = processor.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, reasoning_effort="off"
)
inputs = processor(text=prompt, return_tensors="pt").to("cuda:0")
ids, waveform = model.generate(
    **inputs, max_new_tokens=64, return_audio=True, processor=processor, speaker="alba"
)
print(processor.tokenizer.decode(ids[0, inputs.input_ids.shape[1]:], skip_special_tokens=True))
```

For audio input, put `{"type": "audio"}` in the message's content list
and pass `audio=[waveform_16khz]` when calling the processor. Supply one
finite mono array per marker, in conversation order, up to 30 seconds each.
The output waveform is sampled at 24 kHz. Speech output supports one
conversation at a time and uses Dave by default. Other speakers are Alba,
Bruno, Clara, Mateo and Piper. Omit `return_audio` for text generation.

## SherryOmniConfig

[[autodoc]] SherryOmniConfig

## SherryOmniProcessor

[[autodoc]] SherryOmniProcessor
    - __call__

## SherryOmniForConditionalGeneration

[[autodoc]] SherryOmniForConditionalGeneration
    - forward
    - generate
