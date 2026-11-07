"""仿真底层错误必须阻止Python成功退出被当作训练通过。"""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("ground_command_run", ROOT / "scripts/rsl_rl/ground_command_run.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_engine_guard_detects_initialization_error_and_later_overflow(tmp_path):
    log = tmp_path / "kit.log"
    log.write_text("[Warning] GLFW initialization failed.\n")
    guard = module.EngineLogGuard(log)
    guard.check()
    with log.open("a") as file:
        file.write("[Error] [omni.physx.plugin] PhysX error: Patch buffer overflow detected\n")
    with pytest.raises(RuntimeError, match="Patch buffer overflow"):
        guard.check()
    # 初始化时已出现的错误也必须检出，不能只从环境创建后开始读。
    with pytest.raises(RuntimeError, match="Patch buffer overflow"):
        module.EngineLogGuard(log).check()


def test_engine_guard_rejects_missing_evidence(tmp_path):
    with pytest.raises(RuntimeError, match="Kit日志"):
        module.EngineLogGuard(None)
    with pytest.raises(FileNotFoundError):
        module.EngineLogGuard(tmp_path / "missing.log").check()
    assert module.engine_errors("[Warning] GLFW initialization failed.") == []
    assert module.engine_errors("CUDA error: an illegal memory access was encountered")
