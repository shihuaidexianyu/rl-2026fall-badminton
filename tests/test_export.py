"""固定尺度随 TorchScript 导出，提交输入保持原始物理量。"""

import importlib.util
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1] / "code"
SPEC = importlib.util.spec_from_file_location("pipeline_export", ROOT / "export.py")
EXPORT = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(EXPORT)


def test_scripted_export_contains_scaling_for_all_batch_sizes(tmp_path):
    network = torch.nn.Sequential(torch.nn.Linear(206, 16), torch.nn.ELU(), torch.nn.Linear(16, 23)).eval()
    scale, bias = EXPORT.pipeline_affine()
    wrapped = EXPORT.PipelineInputPolicy(network, scale, bias).eval()
    path = str(tmp_path / "policy.pt")
    torch.jit.save(torch.jit.script(wrapped), path)
    restored = torch.jit.load(path)
    for count in (1, 7, 128):
        raw = torch.randn(count, 206)
        scaled = raw.clone()
        scaled[:, :202] = raw[:, :202] * scale + bias
        torch.testing.assert_close(restored(raw), network(scaled))
    # 不缩放四个状态通道。
    torch.testing.assert_close(wrapped.scale[-4:], torch.ones(4))
    torch.testing.assert_close(wrapped.bias[-4:], torch.zeros(4))
