# Intel GPU inference with PyTorch XPU

This branch adds Intel XPU as an inference backend while preserving CUDA as the first choice and CPU as the final fallback.

The port covers CosyVoice 1, 2, and 3 model placement, streams, mixed-precision contexts, cache cleanup, synchronization, random seeding, and frontend tensor placement. ONNX speech-tokenizer inference remains on CPU because the verified environment does not provide an ONNX Runtime XPU execution provider. TensorRT and vLLM also remain CUDA-only.

Training and export tools are not part of this port.

## Verified hardware and software

The end-to-end project test used:

- Intel Arc Pro B50 (`8086:e212`)
- Ubuntu 26.04 userspace and Level Zero runtime
- official PyTorch XPU wheels
- `PYTORCH_ENABLE_XPU_FALLBACK=0`
- `transformers>=4.51.3,<4.53`

The `transformers` upper bound is intentional. Hardware runs completed with newer releases, but semantic ASR checks showed speech unrelated to the requested text. Version 4.52.4 was the newest semantically correct version in the recorded matrix.

As of 2026-08-27, the newest matching `torch` and `torchaudio` pair on the official XPU wheel index was `2.11.0+xpu`.

## Installation

Use Python 3.10 through 3.12 and initialize the submodule:

```bash
git submodule update --init --recursive
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip "setuptools<82" wheel
.venv/bin/pip install -r requirements-xpu.txt
```

Verify the runtime before loading the model:

```bash
PYTORCH_ENABLE_XPU_FALLBACK=0 .venv/bin/python - <<'PY'
import torch

assert torch.xpu.is_available()
x = torch.ones((512, 512), device="xpu")
print(torch.xpu.get_device_name(0))
print((x @ x).device)
PY
```

Run normal CosyVoice inference after that. When CUDA is unavailable and XPU is available, the API selects `xpu` automatically:

```bash
PYTORCH_ENABLE_XPU_FALLBACK=0 .venv/bin/python example.py
```

Passing `fp16=True` to the CosyVoice API enables mixed precision. The CUDA backend uses float16; the XPU backend uses bfloat16.

## Validation boundary

A successful import or tensor allocation is not an end-to-end validation. A complete check must also establish that:

- `torch.xpu.is_available()` is true;
- a real tensor operation reports `xpu:0`;
- loaded CosyVoice model parameters report `xpu:0`;
- XPU fallback is disabled;
- synthesis produces non-empty 24 kHz audio; and
- ASR recognizes the requested content rather than unrelated speech.
