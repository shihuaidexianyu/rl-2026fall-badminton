"""挥拍 CEM 的纯张量插值与精英更新测试，不启动仿真器。"""

import ast
from pathlib import Path

import torch

SOURCE = Path(__file__).resolve().parents[1] / "code" / "swing_search.py"
TREE = ast.parse(SOURCE.read_text())
NODES = [
    node for node in TREE.body
    if isinstance(node, ast.FunctionDef) and node.name in ("interpolate_knots", "swing_residual", "elite_update")
]
NAMESPACE = {"torch": torch}
exec(compile(ast.Module(body=NODES, type_ignores=[]), str(SOURCE), "exec"), NAMESPACE)


def test_interpolate_knots_preserves_endpoints_and_shape():
    knots = torch.tensor([[[0., 1.], [1., -1.], [0., 2.]]])
    trajectory = NAMESPACE["interpolate_knots"](knots, 9)
    assert trajectory.shape == (1, 9, 2)
    torch.testing.assert_close(trajectory[:, 0], knots[:, 0])
    torch.testing.assert_close(trajectory[:, 4], knots[:, 1])
    torch.testing.assert_close(trajectory[:, -1], knots[:, -1])
    assert trajectory[:, :, 0].sum().item() > 0


def test_swing_residual_fades_to_zero_and_leaves_recovery_untouched():
    knots = torch.ones(2, 4, 3)
    residual = NAMESPACE["swing_residual"](knots, 20, 10)
    assert residual.shape == (2, 20, 3)
    torch.testing.assert_close(residual[:, :5], torch.ones(2, 5, 3))
    torch.testing.assert_close(residual[:, 9:], torch.zeros(2, 11, 3))
    assert torch.all(residual[:, 5] > residual[:, 6])


def test_elite_update_selects_best_and_respects_std_floor():
    samples = torch.arange(24, dtype=torch.float32).reshape(6, 4)
    fitness = torch.tensor([0., 1., 5., 2., 4., 3.])
    mean, std, best = NAMESPACE["elite_update"](samples, fitness, 2, 0.05)
    assert best.item() == 2
    torch.testing.assert_close(mean, torch.tensor([12., 13., 14., 15.]))
    torch.testing.assert_close(std, torch.full((4,), 1.5))  # 实现同时限制最大探索范围
    identical = samples[:1].expand(6, -1).clone()
    _, std, _ = NAMESPACE["elite_update"](identical, fitness, 2, 0.05)
    torch.testing.assert_close(std, torch.full((4,), 0.05))
