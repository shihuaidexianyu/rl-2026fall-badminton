"""Export a single-learner checkpoint as a TorchScript model plus the ``player_cfg.py`` it needs.

The policy was trained on the columns listed in ``params/obs_layout.json``. The exported module selects those columns
from its input, applies the baked-in observation normalisation and runs the actor.

* Command-interface runs (``command_mode`` in the layout) take the ``command_player_cfg.py`` observation. The script
  writes ``<model>_player_cfg.py``: the copy of that file saved in the run's ``params/`` when training started, with
  ``COMMAND_MODE`` set to the mode the policy was trained with; submit it as ``player_cfg.py``. Runs from before the
  copy existed fall back to the file in the workspace and say so.
* Runs trained on the official 120-D observation need no ``player_cfg.py``.

    python scripts/rsl_rl/export_policy.py /abs/path/model_N.pt [--output /abs/path/policy.pt]
    python scripts/rsl_rl/export_policy.py <run name>[@N]     # latest or iteration N of a run under logs/rsl_rl/

The result is checked in a fresh process: batch sizes 1/7/256/4096, CPU and CUDA, finite float32 outputs of shape
(N, 23), agreement with the training network, and independence from any dropped columns.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parents[2]
COMMAND_CFG = (
    REPO / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game/command_player_cfg.py"
)
LOG_ROOT = REPO / "logs" / "rsl_rl" / "badmintonlab_game_play_train"
POLICY_CACHE = REPO / "logs" / "eval" / "policies"
CHECK_BATCHES = (1, 7, 256, 4096)
ATOL = 1e-4
_TIMESTAMP = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}_?")
_CHECKPOINT = re.compile(r"model_(\d+)\.pt")


class ColumnSelectPolicy(torch.nn.Module):
    """120-D official observation -> kept columns -> normaliser -> actor mean."""

    def __init__(self, columns: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, eps: float, actor):
        super().__init__()
        self.register_buffer("columns", columns)
        self.register_buffer("mean", mean)
        self.register_buffer("scale", 1.0 / (std + eps))
        self.actor = actor

    def forward(self, observations: torch.Tensor) -> torch.Tensor:
        selected = observations.index_select(1, self.columns)
        return self.actor((selected - self.mean) * self.scale)


def load(checkpoint: Path):
    from rsl_rl.modules import ActorCritic
    from tensordict import TensorDict

    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = saved["model_state_dict"]
    params = checkpoint.parent / "params"
    layout = json.loads((params / "obs_layout.json").read_text())
    policy_cfg = dict(yaml.safe_load((params / "agent.yaml").read_text())["policy"])
    policy_cfg.pop("class_name", None)
    num_obs = state["actor.0.weight"].shape[1]
    critic_obs = state["critic.0.weight"].shape[1]
    num_actions = state[[k for k in state if k.startswith("actor.") and k.endswith(".weight")][-1]].shape[0]
    if num_obs != len(layout["columns"]):
        raise SystemExit(
            f"checkpoint takes {num_obs} columns, layout lists {len(layout['columns'])} of {layout['full_dim']}"
        )
    if critic_obs == num_obs:
        dummy = TensorDict({"policy": torch.zeros(1, num_obs)}, batch_size=[1])
        groups = {"policy": ["policy"], "critic": ["policy"]}
    elif critic_obs == num_obs + 6:
        dummy = TensorDict({"policy": torch.zeros(1, num_obs), "privileged": torch.zeros(1, 6)}, batch_size=[1])
        groups = {"policy": ["policy"], "critic": ["policy", "privileged"]}
    else:
        raise SystemExit(f"unsupported actor/critic observation dimensions {num_obs}/{critic_obs}")
    with contextlib.redirect_stdout(io.StringIO()):
        policy = ActorCritic(dummy, groups, num_actions, **policy_cfg)
    policy.load_state_dict(state, strict=True)
    return policy.eval(), layout, saved.get("iter")


def build(policy, layout) -> ColumnSelectPolicy:
    normalizer = policy.actor_obs_normalizer
    columns = torch.tensor(layout["columns"], dtype=torch.long)
    if hasattr(normalizer, "_mean"):
        mean, std, eps = normalizer._mean[0].clone(), normalizer._std[0].clone(), float(normalizer.eps)
    else:
        mean, std, eps = torch.zeros(len(columns)), torch.ones(len(columns)), 0.0
    return ColumnSelectPolicy(columns, mean, std, eps, policy.actor).eval()


def generate_indexed_action_noise(sample_count: int, step_count: int, action_dim: int, seed: int):
    """Fixed [sample, step, joint] Gaussian noise without touching global or simulator RNG state."""
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn((sample_count, step_count, action_dim), generator=generator, dtype=torch.float32)


def gaussian_kl_reference_to_current(reference_mean, reference_std, current_mean, current_std):
    """KL(N_reference || N_current), summed over independent action dimensions.

    This compares two checkpoints on the same observations. It is not the KL
    between a deterministic mean action and a sample from one unchanged policy.
    """
    reference_var = reference_std.square()
    current_var = current_std.square()
    return (
        torch.log(current_std / reference_std)
        + (reference_var + (reference_mean - current_mean).square()) / (2.0 * current_var)
        - 0.5
    ).sum(dim=-1)


def reference_inputs(policy, layout):
    generator = torch.Generator().manual_seed(0)
    normalizer = policy.actor_obs_normalizer
    kept = len(layout["columns"])
    mean = normalizer._mean[0] if hasattr(normalizer, "_mean") else torch.zeros(kept)
    std = normalizer._std[0] if hasattr(normalizer, "_std") else torch.ones(kept)
    obs = torch.randn(max(CHECK_BATCHES), layout["full_dim"], generator=generator)
    obs[:, torch.tensor(layout["columns"])] = mean + std * torch.randn(max(CHECK_BATCHES), kept, generator=generator)
    obs[0] = 0.0
    return obs


def selfcheck(model_path: Path, ref_path: Path, columns: list[int]) -> dict:
    """Run in a fresh process so the check cannot depend on anything imported by the exporter."""
    code = f"""
import json, sys, torch
ref = torch.load({str(ref_path)!r})
cols = torch.tensor({columns!r})
drop = torch.tensor(sorted(set(range(ref['obs'].shape[1])) - set({columns!r})), dtype=torch.long)
out = {{'passed': True, 'max_abs_err': {{}}, 'problems': []}}
for device in ('cpu',) + (('cuda',) if torch.cuda.is_available() else ()):
    model = torch.jit.load({str(model_path)!r}, map_location=device)
    for n in {CHECK_BATCHES!r}:
        x = ref['obs'][:n].to(device)
        y = model(x)
        if tuple(y.shape) != (n, ref['ref'].shape[1]) or y.dtype != torch.float32 or not bool(torch.isfinite(y).all()):
            out['problems'].append(f'{{device}} batch {{n}}: bad output {{tuple(y.shape)}} {{y.dtype}}')
    x = ref['obs'].to(device)
    y = model(x)
    err = float((y.cpu() - ref['ref']).abs().max())
    out['max_abs_err'][device] = err
    if err > {ATOL}:
        out['problems'].append(f'{{device}}: differs from training network by {{err:.2e}}')
    rows = torch.cat([model(x[i:i + 1]) for i in range(16)]).cpu()
    if float((rows - y[:16].cpu()).abs().max()) > {ATOL}:
        out['problems'].append(f'{{device}}: row-by-row differs from batched')
    shifted = x.clone()
    shifted[:, drop] += 1000.0
    if float((model(shifted) - y).abs().max()) > 0:
        out['problems'].append(f'{{device}}: output depends on dropped columns')
out['passed'] = not out['problems']
print(json.dumps(out))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"passed": False, "problems": [proc.stderr[-800:]]}
    return json.loads(proc.stdout.strip().splitlines()[-1])


def write_player_cfg(layout, target: Path, params: Path) -> str | None:
    """Copy the command player config with the training command mode fixed; None for official-observation runs.

    The source is the copy the run saved at the start of training, so exporting an old checkpoint later does not pick
    up a planner edited since.
    """
    mode = layout.get("command_mode")
    if mode is None:
        return None
    saved = params / "command_player_cfg.py"
    if saved.is_file():
        source = saved
    else:
        source = COMMAND_CFG
        print(f"[export] {saved} is missing; using the workspace file {COMMAND_CFG}", file=sys.stderr, flush=True)
    text = source.read_text()
    text, count = re.subn(r'^COMMAND_MODE = "[a-z]+"', f'COMMAND_MODE = "{mode}"', text, flags=re.M)
    if count != 1:
        raise SystemExit(f"cannot set COMMAND_MODE in {source}")
    target.write_text(text)
    return mode


def export(checkpoint: Path, output: Path | None = None) -> dict:
    checkpoint = checkpoint.resolve()
    output = (output or checkpoint.parent / "exported" / f"policy_{checkpoint.stem.split('_')[-1]}.pt").resolve()

    policy, layout, iteration = load(checkpoint)
    module = build(policy, layout)
    obs = reference_inputs(policy, layout)
    from tensordict import TensorDict

    with torch.inference_mode():
        columns = torch.tensor(layout["columns"])
        reference = policy.act_inference(TensorDict({"policy": obs[:, columns]}, batch_size=[obs.shape[0]]))
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".export-") as tmp:
        tmp = Path(tmp)
        torch.jit.save(torch.jit.script(module), str(tmp / "policy.pt"))
        torch.save({"obs": obs, "ref": reference}, tmp / "ref.pt")
        check = selfcheck(tmp / "policy.pt", tmp / "ref.pt", layout["columns"])
        if not check["passed"]:
            raise SystemExit(f"self-check failed, nothing written: {json.dumps(check, ensure_ascii=False)}")
        (tmp / "policy.pt").replace(output)
    config = output.with_name(output.stem + "_player_cfg.py")
    mode = write_player_cfg(layout, config, checkpoint.parent / "params")
    meta = {
        "model": str(output),
        "player_cfg": str(config) if mode else None,
        "command_mode": mode,
        "source_checkpoint": str(checkpoint),
        "iteration": iteration,
        "obs_dim": layout["full_dim"],
        "kept_columns": len(layout["columns"]),
        "action_dim": int(reference.shape[1]),
        "selfcheck": check,
    }
    output.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(
        f"[export] {output}: {layout['full_dim']} -> {reference.shape[1]}, {len(layout['columns'])} columns kept, "
        f"self-check passed, max error {check['max_abs_err']}" + (f", player cfg {config}" if mode else ""),
        file=sys.stderr,
        flush=True,
    )
    return meta


def find_run_dir(spec: str) -> Path:
    path = Path(spec).expanduser()
    if path.is_dir():
        return path.resolve()
    runs = sorted(d for d in LOG_ROOT.glob("*") if d.is_dir() and (d.name == spec or d.name.endswith("_" + spec)))
    if not runs:
        raise SystemExit(f"no run {spec!r}: not a directory and nothing under {LOG_ROOT} is named or ends with _{spec}")
    return runs[-1]


def resolve_checkpoint(spec: str) -> Path:
    """``model_N.pt``, a run directory (latest checkpoint) or ``<run>[@N]``."""
    path = Path(spec).expanduser()
    if path.is_file():
        return path.resolve()
    iteration = None
    if "@" in spec and not path.exists():
        spec, text = spec.rsplit("@", 1)
        if not text.isdigit():
            raise SystemExit(f"iteration must be an integer: {text!r}")
        iteration = int(text)
    run_dir = find_run_dir(spec)
    found = {int(m[1]): f for f in run_dir.glob("model_*.pt") if (m := _CHECKPOINT.fullmatch(f.name))}
    if not found:
        raise SystemExit(f"{run_dir} has no model_*.pt")
    iteration = max(found) if iteration is None else iteration
    if iteration not in found:
        raise SystemExit(f"{run_dir.name} has no iteration {iteration}; available: {sorted(found)}")
    return found[iteration]


class ZeroPolicy(torch.nn.Module):
    """The opponent that stands still: any (N, D) observation gives a zero (N, 23) action."""

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return torch.zeros(obs.shape[0], 23, device=obs.device, dtype=obs.dtype)


def is_torchscript(path: Path) -> bool:
    try:
        torch.jit.load(str(path), map_location="cpu")
    except Exception:  # noqa: BLE001
        return False
    return True


def resolve_policy(spec: str) -> dict:
    """Evaluation entry: ``zero``, a TorchScript file, or a checkpoint spec (exported and checked on demand)."""
    if spec == "zero":
        path = POLICY_CACHE / "zero.pt"
        if not path.is_file():
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.jit.save(torch.jit.script(ZeroPolicy()), str(path))
        return {"path": str(path), "name": "zero"}
    path = Path(spec).expanduser()
    if path.is_file() and is_torchscript(path):
        return {"path": str(path.resolve()), "name": path.stem}
    checkpoint = resolve_checkpoint(spec)
    output = checkpoint.parent / "exported" / f"policy_{checkpoint.stem.split('_')[-1]}.pt"
    meta_file = output.with_suffix(".json")
    if output.is_file() and meta_file.is_file() and output.stat().st_mtime >= checkpoint.stat().st_mtime:
        meta = json.loads(meta_file.read_text())
    else:
        meta = export(checkpoint)
    run = _TIMESTAMP.sub("", checkpoint.parent.name) or checkpoint.parent.name
    return {"path": meta["model"], "name": f"{run}@{meta['iteration']}", "player_cfg": meta["player_cfg"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint", type=str, nargs="?", help="model_N.pt, a run directory, or <run>[@N]")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--resolve", metavar="SPEC", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.resolve:
        print(json.dumps(resolve_policy(args.resolve)))
    elif args.checkpoint:
        export(resolve_checkpoint(args.checkpoint), args.output)
    else:
        parser.error("give a checkpoint")


if __name__ == "__main__":
    main()
