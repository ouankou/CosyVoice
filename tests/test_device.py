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
import unittest
from contextlib import nullcontext
from unittest.mock import MagicMock, patch

import torch

from cosyvoice.utils import device


class DeviceTest(unittest.TestCase):

    @patch('cosyvoice.utils.device.is_xpu_available', return_value=False)
    @patch('torch.cuda.is_available', return_value=False)
    def test_cpu_is_the_fallback(self, _cuda_available, _xpu_available):
        self.assertEqual(device.get_preferred_device(), torch.device('cpu'))
        self.assertIsInstance(device.autocast_context('cpu', enabled=True), nullcontext)
        self.assertEqual(device.speech_tokenizer_provider(), 'CPUExecutionProvider')

    @patch('cosyvoice.utils.device.is_xpu_available', return_value=True)
    @patch('torch.cuda.is_available', return_value=False)
    def test_xpu_is_preferred_over_cpu(self, _cuda_available, _xpu_available):
        selected = device.get_preferred_device()
        self.assertEqual(selected, torch.device('xpu'))
        self.assertEqual(device.get_autocast_dtype(selected), torch.bfloat16)
        self.assertFalse(device.supports_trt(selected))
        self.assertFalse(device.supports_vllm(selected))

    @patch('cosyvoice.utils.device.is_xpu_available', return_value=True)
    @patch('torch.cuda.is_available', return_value=True)
    def test_cuda_keeps_priority_and_cuda_only_features(self, _cuda_available, _xpu_available):
        selected = device.get_preferred_device()
        self.assertEqual(selected, torch.device('cuda'))
        self.assertEqual(device.get_autocast_dtype(selected), torch.float16)
        self.assertTrue(device.supports_trt(selected))
        self.assertTrue(device.supports_vllm(selected))
        self.assertEqual(device.speech_tokenizer_provider(), 'CUDAExecutionProvider')

    @patch('cosyvoice.utils.device.get_device_module')
    def test_cache_and_sync_use_selected_backend(self, get_device_module):
        backend = MagicMock()
        get_device_module.return_value = backend
        device.empty_cache('xpu')
        device.synchronize('xpu')
        backend.empty_cache.assert_called_once_with()
        backend.synchronize.assert_called_once_with(device=torch.device('xpu'))


if __name__ == '__main__':
    unittest.main()
