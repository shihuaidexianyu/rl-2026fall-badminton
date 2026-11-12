"""把 RSL-RL 训练存档导出成评测用的 TorchScript 模型，并在全新进程里自检。

用法（任意目录下都能运行；``bl-export`` 是同一个命令的包装）::

    python code/export.py baseline              # 最近一次 *_baseline 训练里最新的存档
    python code/export.py baseline 7000         # 指定轮数，也可以写成 baseline@7000
    python code/export.py logs/rsl_rl/badmintonlab_pipeline_v4/<目录>/model_7000.pt
    python code/export.py baseline 7000 --output /abs/path/policy.pt
    python code/export.py --list                # 列出所有训练目录和存档

默认输出到 ``<训练目录>/exported/policy_<轮数>.pt``，同名 ``.json`` 记录来源和自检结果。
已经导出过、存档也没有更新时直接复用；加 ``--force`` 重新导出。

做法：不启动 Isaac Sim。网络结构从存档里的权重形状和训练目录下的 ``params/agent.yaml`` 读出，
重建 rsl-rl 的 ``ActorCritic`` 并载入权重，再调用 Isaac Lab 自带的 ``export_policy_as_jit``：
它把观测归一化层和 actor 串成 ``actor(normalizer(x))``，用 ``torch.jit.script`` 编译后保存。
这个函数按文件路径加载，因为导入整个 ``isaaclab_rl`` 包会连带导入必须先启动仿真器的模块。

自检在一个只导入 torch 的新进程里做，模拟评测方加载模型的方式：CPU 和 GPU 上分别
``torch.jit.load``；批量 1/7/256/4096 时输出形状为 (N, 动作维数)、float32、全为有限值；
输出与训练网络的确定性推理 ``act_inference`` 一致；逐行推理与整批推理一致；同一输入两次结果相同。
自检不通过就不写出模型。

``--resolve SPEC`` 供 ``evaluate.py`` 调用：把 ``zero``、TorchScript 文件、训练存档或
``<训练名>[@<轮数>]`` 解析成一个可以直接 ``torch.jit.load`` 的文件（需要时先导出），
最后一行向标准输出打印 JSON。
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import importlib.util
import io
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[1]
LOG_ROOT = REPO / "logs" / "rsl_rl" / "badmintonlab_pipeline_v4"
POLICY_CACHE = REPO / "logs" / "eval" / "policies"
EVAL_OBS_DIM, EVAL_ACTION_DIM = 120, 23  # play 分支默认 player_cfg 的模型接口
CHECK_BATCHES = (1, 7, 256, 4096)
ATOL = 1e-4
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_?")
_CHECKPOINT = re.compile(r"model_(\d+)\.pt")


class PipelineInputPolicy(torch.nn.Module):
    """官方输入为原始物理量（202 维）加不缩放的状态列，固定尺度与网络一起编译进提交模型。"""

    def __init__(self, policy, scale, bias, extra=4):
        super().__init__()
        self.policy = policy
        self.register_buffer("scale", torch.cat((scale, torch.ones(extra))))
        self.register_buffer("bias", torch.cat((bias, torch.zeros(extra))))

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        return self.policy(observations * self.scale + self.bias)


def pipeline_affine(version=1):
    spec = importlib.util.spec_from_file_location("_pipeline_commands", Path(__file__).with_name("commands.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.observation_affine(version=version)


# 206 维：4 个状态列；208 维：再加 2 列步态时钟（env.gait_clock=true）
PIPELINE_DIMS = (206, 208)


def saved_scale_version(run_dir: Path) -> int:
    """训练时用的观测尺度版本；旧存档的 params/env.yaml 里没有这个字段，按第一版处理。"""
    path = Path(run_dir) / "params" / "env.yaml"
    text = path.read_text() if path.is_file() else ""
    match = re.search(r"^observation_scale_version:\s*(\d+)\s*$", text, re.M)
    return int(match.group(1)) if match else 1


def input_label(num_obs: int, version: int) -> str:
    if num_obs not in PIPELINE_DIMS:
        return "normalizer"
    return "pipeline206_affine" if (num_obs, version) == (206, 1) else f"pipeline{num_obs}_affine_v{version}"


def log(message: str) -> None:
    print(f"[export] {message}", file=sys.stderr, flush=True)


def fail(message: str) -> None:
    raise SystemExit(f"[export] {message}")


def short_name(run_dir: Path) -> str:
    """训练目录名去掉开头的时间戳：2026-11-03_13-54-38_baseline -> baseline。"""
    return _TIMESTAMP.sub("", run_dir.name) or run_dir.name


# ---------------------------------------------------------------------------
# 找存档
# ---------------------------------------------------------------------------


def find_run_dir(spec: str) -> Path:
    path = Path(spec).expanduser()
    if path.is_dir():
        return path.resolve()
    runs = sorted(d for d in LOG_ROOT.glob("*") if d.is_dir() and (d.name == spec or d.name.endswith("_" + spec)))
    if not runs:
        fail(f"找不到训练 {spec!r}：它不是已有目录，{LOG_ROOT} 下也没有同名或以 _{spec} 结尾的训练目录")
    if len(runs) > 1:
        log(f"{spec!r} 匹配到 {len(runs)} 个训练目录，使用最新的 {runs[-1].name}")
    return runs[-1]


def list_checkpoints(run_dir: Path) -> dict[int, Path]:
    found = {}
    for file in run_dir.glob("model_*.pt"):
        match = _CHECKPOINT.fullmatch(file.name)
        if match:
            found[int(match.group(1))] = file
    return found


def split_spec(spec: str, iteration: int | None) -> tuple[str, int | None]:
    """把 baseline@7000 拆成 (baseline, 7000)。"""
    if iteration is None and "@" in spec and not Path(spec).expanduser().exists():
        spec, text = spec.rsplit("@", 1)
        if not text.isdigit():
            fail(f"轮数要写成整数：{text!r}")
        iteration = int(text)
    return spec, iteration


def resolve_checkpoint(spec: str, iteration: int | None = None) -> Path:
    spec, iteration = split_spec(spec, iteration)
    path = Path(spec).expanduser()
    if path.is_file():
        if iteration is not None:
            fail("已经给了存档文件，就不要再指定轮数")
        return path.resolve()
    run_dir = find_run_dir(spec)
    checkpoints = list_checkpoints(run_dir)
    if not checkpoints:
        fail(f"{run_dir} 里没有 model_*.pt 存档")
    if iteration is None:
        iteration = max(checkpoints)
    if iteration not in checkpoints:
        fail(f"{run_dir.name} 没有第 {iteration} 轮的存档；现有：{', '.join(map(str, sorted(checkpoints)))}")
    return checkpoints[iteration]


# ---------------------------------------------------------------------------
# 重建网络并导出
# ---------------------------------------------------------------------------


def load_policy(checkpoint: Path):
    """按存档重建 rsl-rl 的 ActorCritic（CPU、eval 模式）。"""
    import yaml
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict

    try:
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001
        fail(f"读不了存档 {checkpoint}：{exc}。如果是刚生成的存档，可能还在写入，稍后重试")
    if not isinstance(saved, dict) or "model_state_dict" not in saved:
        fail(f"{checkpoint} 不是 RSL-RL 训练存档（缺少 model_state_dict）")
    state = saved["model_state_dict"]

    agent_yaml = checkpoint.parent / "params" / "agent.yaml"
    if not agent_yaml.is_file():
        fail(f"找不到 {agent_yaml}，需要它确定激活函数、是否归一化观测等网络设置")
    policy_cfg = dict(yaml.safe_load(agent_yaml.read_text())["policy"])
    class_name = policy_cfg.pop("class_name", "ActorCritic")
    if class_name != "ActorCritic":
        fail(f"目前只支持 ActorCritic，这个存档用的是 {class_name}")
    if policy_cfg.get("state_dependent_std"):
        fail("state_dependent_std=True 时 actor 同时输出均值和标准差，不能直接作为评测模型")

    actor_layers = sorted(int(key.split(".")[1]) for key in state if re.fullmatch(r"actor\.\d+\.weight", key))
    num_obs = state["actor.0.weight"].shape[1]
    num_actions = state[f"actor.{actor_layers[-1]}.weight"].shape[0]
    num_critic_obs = state["critic.0.weight"].shape[1]
    dummy = TensorDict({"policy": torch.zeros(1, num_obs), "critic": torch.zeros(1, num_critic_obs)}, batch_size=[1])
    with contextlib.redirect_stdout(io.StringIO()):  # ActorCritic 构造时会打印网络结构
        policy = ActorCritic(dummy, {"policy": ["policy"], "critic": ["critic"]}, num_actions, **policy_cfg)
    policy.load_state_dict(state, strict=True)
    policy.eval()
    return policy, saved.get("iter"), num_obs, num_actions


def isaaclab_export_policy_as_jit():
    """按文件路径加载 isaaclab_rl/rsl_rl/exporter.py，它只依赖 copy、os、torch。"""
    spec = importlib.util.find_spec("isaaclab")
    if spec is None or not spec.submodule_search_locations:
        fail("当前 Python 环境里没有 isaaclab")
    path = Path(list(spec.submodule_search_locations)[0]) / "source/isaaclab_rl/isaaclab_rl/rsl_rl/exporter.py"
    if not path.is_file():
        fail(f"找不到 Isaac Lab 的导出函数：{path}")
    module_spec = importlib.util.spec_from_file_location("_isaaclab_rl_exporter", path)
    module = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(module)
    return module.export_policy_as_jit


def default_output(checkpoint: Path) -> Path:
    match = _CHECKPOINT.fullmatch(checkpoint.name)
    name = f"policy_{match.group(1)}.pt" if match else f"{checkpoint.stem}_policy.pt"
    return checkpoint.parent / "exported" / name


def cached_export(checkpoint: Path, output: Path) -> dict | None:
    meta_path = output.with_suffix(".json")
    if not (output.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text())
    except json.JSONDecodeError:
        return None
    fresh = (
        meta.get("source_checkpoint") == str(checkpoint)
        and meta.get("selfcheck", {}).get("passed")
        and output.stat().st_mtime >= checkpoint.stat().st_mtime
        and meta.get("size_bytes") == output.stat().st_size
        and meta.get("input_preprocessing") == input_label(meta.get("obs_dim"), saved_scale_version(checkpoint.parent))
    )
    return meta if fresh else None


def export(checkpoint: Path, output: Path | None = None, force: bool = False) -> dict:
    checkpoint = Path(checkpoint).resolve()
    output = Path(output).expanduser().resolve() if output else default_output(checkpoint)
    if not force:
        meta = cached_export(checkpoint, output)
        if meta:
            log(f"已导出过，直接复用 {output}（加 --force 重新导出）")
            return meta

    policy, iteration, num_obs, num_actions = load_policy(checkpoint)
    normalizer = policy.actor_obs_normalizer
    pipeline_input = num_obs in PIPELINE_DIMS
    version = saved_scale_version(checkpoint.parent)
    log(
        f"存档 {checkpoint}（第 {iteration} 轮）：观测 {num_obs} 维 → 动作 {num_actions} 维，"
        f"观测归一化{'已打包' if policy.actor_obs_normalization else '未启用'}"
    )
    if num_obs == 208:
        log("注意：208 维模型带步态时钟，当前 code/player_cfg.py 只生成 206 维，提交前要先给它加上时钟")
    if (num_obs, num_actions) != (EVAL_OBS_DIM, EVAL_ACTION_DIM):
        log(
            f"注意：play 分支默认接口是 {EVAL_OBS_DIM} → {EVAL_ACTION_DIM}；"
            "维数不同时，提交的 player_cfg.py 必须给出与训练相同的观测"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".export-") as tmp:
        tmp = Path(tmp)
        isaaclab_export_policy_as_jit()(policy, normalizer=normalizer, path=str(tmp), filename="policy.pt")
        if pipeline_input:
            scale, bias = pipeline_affine(version)
            wrapped = PipelineInputPolicy(torch.jit.load(str(tmp / "policy.pt")), scale, bias, num_obs - 202).eval()
            torch.jit.save(torch.jit.script(wrapped), str(tmp / "policy.pt"))

        # 参考答案：训练网络的确定性推理。输入按归一化统计量采样，量级接近真实观测。
        mean = normalizer._mean[0] if hasattr(normalizer, "_mean") else torch.zeros(num_obs)
        std = normalizer._std[0] if hasattr(normalizer, "_std") else torch.ones(num_obs)
        generator = torch.Generator().manual_seed(0)
        obs = mean + std * torch.randn(max(CHECK_BATCHES), num_obs, generator=generator)
        obs[0] = 0.0
        obs[1] = mean
        from tensordict import TensorDict

        with torch.inference_mode():
            network_input = obs
            if pipeline_input:
                network_input = obs * wrapped.scale + wrapped.bias
            reference = policy.act_inference(TensorDict({"policy": network_input}, batch_size=[obs.shape[0]]))
        torch.save({"obs": obs.clone(), "ref": reference.clone()}, tmp / "ref.pt")

        check = run_selfcheck(tmp / "policy.pt", tmp / "ref.pt")
        if not check.get("passed"):
            fail(f"自检没通过，没有写出模型：{json.dumps(check, ensure_ascii=False)}")
        os.replace(tmp / "policy.pt", output)

    meta = {
        "model": str(output),
        "source_checkpoint": str(checkpoint),
        "run_dir": str(checkpoint.parent),
        "run_name": short_name(checkpoint.parent),
        "iteration": iteration,
        "obs_dim": num_obs,
        "action_dim": num_actions,
        "obs_normalization": bool(policy.actor_obs_normalization),
        "input_preprocessing": input_label(num_obs, version),
        "observation_scale_version": version,
        "normalizer_samples": int(normalizer.count) if hasattr(normalizer, "count") else None,
        "size_bytes": output.stat().st_size,
        "exported_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "exporter": "isaaclab_rl.rsl_rl.export_policy_as_jit",
        "selfcheck": check,
    }
    output.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n")
    report(meta)
    return meta


def report(meta: dict) -> None:
    check = meta["selfcheck"]
    errors = "、".join(f"{device} {err:.1e}" for device, err in check["max_abs_err"].items())
    log(f"已导出 {meta['model']}（{meta['size_bytes'] / 1e6:.1f} MB）")
    log(
        f"自检通过（新进程，{' 和 '.join(check['devices'])}）：批量 {'/'.join(map(str, check['batches']))} "
        f"都输出 (N, {check['action_dim']}) 的有限 float32；与训练网络的最大误差 {errors}；"
        "逐行与整批一致；重复推理结果相同"
    )


# ---------------------------------------------------------------------------
# 自检（在新进程里运行）
# ---------------------------------------------------------------------------


def run_selfcheck(model: Path, reference: Path) -> dict:
    proc = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), "--_selfcheck", str(model), str(reference)],
        capture_output=True,
        text=True,
    )
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    if proc.returncode != 0 or not lines:
        return {"passed": False, "error": (proc.stderr or proc.stdout)[-3000:]}
    return json.loads(lines[-1])


def selfcheck(model: Path, reference: Path) -> dict:
    data = torch.load(reference, map_location="cpu")
    obs, expected = data["obs"], data["ref"]
    action_dim = expected.shape[1]
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    result = {"devices": devices, "batches": list(CHECK_BATCHES), "action_dim": action_dim, "max_abs_err": {}}
    problems = []
    for device in devices:
        policy = torch.jit.load(str(model), map_location=device).eval()
        x = obs.to(device)
        worst = 0.0
        with torch.inference_mode():
            for n in CHECK_BATCHES:
                y = policy(x[:n])
                if tuple(y.shape) != (n, action_dim):
                    problems.append(f"{device} 批量 {n}：输出形状 {tuple(y.shape)}，应为 ({n}, {action_dim})")
                    continue
                if y.dtype != torch.float32:
                    problems.append(f"{device} 批量 {n}：输出类型 {y.dtype}，应为 float32")
                if not bool(torch.isfinite(y).all()):
                    problems.append(f"{device} 批量 {n}：输出含 NaN 或 Inf")
                worst = max(worst, (y.float().cpu() - expected[:n]).abs().max().item())
            full = policy(x).cpu()
            rows = torch.cat([policy(x[i : i + 1]).cpu() for i in range(16)])
            again = policy(x).cpu()
        row_err = (full[:16] - rows).abs().max().item()
        result["max_abs_err"][device] = worst
        if worst > ATOL:
            problems.append(f"{device}：与训练网络的最大误差 {worst:.2e} 超过 {ATOL}")
        if row_err > ATOL:
            problems.append(f"{device}：逐行推理与整批推理不一致（最大差 {row_err:.2e}）")
        if not torch.equal(full, again):
            problems.append(f"{device}：同一输入两次推理结果不同")
    result["problems"] = problems
    result["passed"] = not problems
    return result


# ---------------------------------------------------------------------------
# 供 evaluate.py 使用：把各种写法解析成 TorchScript 文件
# ---------------------------------------------------------------------------


class ZeroPolicy(torch.nn.Module):
    """站着不动的对手：任意 (N, D) 观测都输出 (N, 23) 的零动作，即一直保持默认关节角。"""

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], 23, device=obs.device, dtype=obs.dtype)


def is_torchscript(path: Path) -> bool:
    try:
        torch.jit.load(str(path), map_location="cpu")
    except Exception:  # noqa: BLE001
        return False
    return True


def resolve_policy(spec: str) -> dict:
    if spec == "zero":
        path = POLICY_CACHE / "zero.pt"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.jit.save(torch.jit.script(ZeroPolicy()), str(path))
        return {"path": str(path), "name": "zero"}
    base, _ = split_spec(spec, None)
    path = Path(base).expanduser()
    if path.is_file() and is_torchscript(path):
        if base != spec:
            fail("TorchScript 文件后面不能再写 @轮数")
        return {"path": str(path.resolve()), "name": path.stem}
    meta = export(resolve_checkpoint(spec))
    return {"path": meta["model"], "name": f"{meta['run_name']}@{meta['iteration']}"}


def list_runs() -> None:
    runs = sorted(d for d in LOG_ROOT.glob("*") if d.is_dir())
    if not runs:
        print(f"{LOG_ROOT} 下还没有训练目录")
        return
    for run in runs:
        checkpoints = sorted(list_checkpoints(run))
        exported = sorted(
            int(m.group(1))
            for f in (run / "exported").glob("policy_*.pt")
            if (m := re.fullmatch(r"policy_(\d+)\.pt", f.name))
        )
        span = f"{checkpoints[0]}–{checkpoints[-1]}，共 {len(checkpoints)} 个" if checkpoints else "无存档"
        print(f"{run.name}\n    存档 {span}；已导出 {', '.join(map(str, exported)) or '无'}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="把 RSL-RL 训练存档导出成评测用的 TorchScript 模型，并在新进程里自检。"
    )
    parser.add_argument(
        "spec", nargs="?", help="训练名（如 baseline）、训练目录或存档文件 model_N.pt；可写 baseline@7000"
    )
    parser.add_argument("iteration", nargs="?", type=int, help="轮数；省略时用最新存档")
    parser.add_argument("--output", type=Path, help="输出路径，默认 <训练目录>/exported/policy_<轮数>.pt")
    parser.add_argument("--force", action="store_true", help="已有导出结果也重新导出")
    parser.add_argument("--list", action="store_true", help="列出所有训练目录、存档和已导出的模型")
    parser.add_argument("--resolve", metavar="SPEC", help=argparse.SUPPRESS)
    parser.add_argument("--_selfcheck", nargs=2, metavar=("MODEL", "REF"), help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._selfcheck:
        print(json.dumps(selfcheck(Path(args._selfcheck[0]), Path(args._selfcheck[1]))))
    elif args.resolve:
        print(json.dumps(resolve_policy(args.resolve), ensure_ascii=False))
    elif args.list or not args.spec:
        list_runs()
    else:
        meta = export(resolve_checkpoint(args.spec, args.iteration), args.output, args.force)
        print(meta["model"])


if __name__ == "__main__":
    main()
