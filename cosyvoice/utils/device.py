# Copyright (c) 2024 Alibaba Inc (authors: Xiang Lyu)
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
from contextlib import nullcontext

import torch


def is_xpu_available():
    xpu = getattr(torch, 'xpu', None)
    return xpu is not None and xpu.is_available()


def get_preferred_device():
    if torch.cuda.is_available():
        return torch.device('cuda')
    if is_xpu_available():
        return torch.device('xpu')
    return torch.device('cpu')


def get_device_module(device=None):
    device = torch.device(device or get_preferred_device())
    if device.type == 'cuda':
        return torch.cuda
    if device.type == 'xpu' and hasattr(torch, 'xpu'):
        return torch.xpu
    return None


def has_accelerator():
    return get_preferred_device().type != 'cpu'


def supports_trt(device=None):
    return torch.device(device or get_preferred_device()).type == 'cuda'


def supports_vllm(device=None):
    return torch.device(device or get_preferred_device()).type == 'cuda'


def get_autocast_dtype(device=None):
    device = torch.device(device or get_preferred_device())
    if device.type == 'cuda':
        return torch.float16
    if device.type == 'xpu':
        return torch.bfloat16
    return None


def autocast_context(device=None, enabled=False):
    device = torch.device(device or get_preferred_device())
    dtype = get_autocast_dtype(device)
    if enabled is False or dtype is None:
        return nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def stream_context(device=None):
    device = torch.device(device or get_preferred_device())
    module = get_device_module(device)
    if module is None:
        return nullcontext()
    return module.stream(module.Stream(device=device))


def empty_cache(device=None):
    module = get_device_module(device)
    if module is not None and hasattr(module, 'empty_cache'):
        module.empty_cache()


def synchronize(device=None):
    device = torch.device(device or get_preferred_device())
    module = get_device_module(device)
    if module is not None and hasattr(module, 'synchronize'):
        module.synchronize(device=device)


def seed_all(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if is_xpu_available():
        torch.xpu.manual_seed_all(seed)


def speech_tokenizer_provider():
    if torch.cuda.is_available():
        return 'CUDAExecutionProvider'
    return 'CPUExecutionProvider'
