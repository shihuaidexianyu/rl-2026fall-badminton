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


def test_second_scale_version_and_gait_clock_columns_are_exported_unscaled_at_the_end(tmp_path):
    network = torch.nn.Sequential(torch.nn.Linear(208, 16), torch.nn.ELU(), torch.nn.Linear(16, 23)).eval()
    scale, bias = EXPORT.pipeline_affine(2)
    wrapped = EXPORT.PipelineInputPolicy(network, scale, bias, 6).eval()
    raw = torch.randn(5, 208)
    scaled = raw.clone()
    scaled[:, :202] = raw[:, :202] * scale + bias
    torch.testing.assert_close(wrapped(raw), network(scaled))
    torch.testing.assert_close(wrapped.scale[-6:], torch.ones(6))
    assert float(scale[11]) == 2.0 and float(scale[192]) == 1.0  # 第二版：躯干线速度 ×2，站位相对位置不缩小


def test_scale_version_is_read_from_the_saved_env_config(tmp_path):
    assert EXPORT.saved_scale_version(tmp_path) == 1  # 旧存档没有 params/env.yaml 字段
    (tmp_path / "params").mkdir()
    (tmp_path / "params" / "env.yaml").write_text("lesson: 0\nobservation_scale_version: 2\n")
    assert EXPORT.saved_scale_version(tmp_path) == 2
    assert EXPORT.input_label(206, 1) == "pipeline206_affine"
    assert EXPORT.input_label(208, 2) == "pipeline208_affine_v2"
    assert EXPORT.input_label(120, 1) == "normalizer"


def test_first_scale_version_is_unchanged():
    spec = importlib.util.spec_from_file_location("pipeline_commands", ROOT / "commands.py")
    commands = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(commands)
    scale, bias = commands.observation_affine()
    assert abs(float(scale[11]) - 1 / 20) < 1e-9 and abs(float(scale[192]) - 1 / 8.5) < 1e-7
    assert abs(float(scale[20]) - 1 / torch.pi) < 1e-7 and abs(float(scale[197]) - 1 / 15) < 1e-7
    assert float(bias[2]) == 1.0 and float(bias.abs().sum()) == 1.0
