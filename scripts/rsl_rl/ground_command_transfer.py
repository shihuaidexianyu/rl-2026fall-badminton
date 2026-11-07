"""只做202/207→202/237函数等价迁移；不启动会遗忘旧击球的B训练。"""

import argparse
import importlib.util
from pathlib import Path

import torch
from ground_command_run import atomic_json, source_hashes
from tensordict import TensorDict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(f"不覆盖已有存档：{args.out}")
    torch.set_num_threads(4)
    task = Path(__file__).resolve().parents[2] / "source/badmintonlab_game/badmintonlab_game/tasks/manager_based/badmintonlab_game"

    def load(name):
        spec = importlib.util.spec_from_file_location(name, task / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    policy_module = load("ground_command_policy")
    scale, bias = load("ground_command_interface").observation_affine()
    obs = TensorDict({"policy": torch.zeros(2, 202), "critic": torch.zeros(2, 237)}, [2])
    policy = policy_module.GroundActorCritic(obs, {"policy": ["policy"], "critic": ["critic"]}, 23,
                                           actor_hidden_dims=[512, 512, 256, 128], critic_hidden_dims=[1024, 512, 256],
                                           actor_obs_normalization=True, critic_obs_normalization=True, noise_std_type="log")
    report = policy_module.transfer_checkpoint(policy, args.source, scale, bias)
    report.update({"source_sha256": source_hashes(), "scope": "conversion_only_not_B_retention_training",
                   "formal_training_ready": False})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": policy.state_dict(), "iter": 0, "infos": {"transfer": report}}, args.out)
    atomic_json(args.out.with_suffix(".json"), report)
    print(report, flush=True)


if __name__ == "__main__":
    main()
