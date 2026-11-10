"""把189维旧策略迁移到202维指令策略，只加载可解释对应的策略权重。"""

import torch


def transfer_policy(policy, checkpoint):
    source = torch.load(checkpoint, map_location=next(policy.parameters()).device, weights_only=False)[
        "model_state_dict"
    ]
    target = policy.state_dict()
    if source["actor.0.weight"].shape[1] != 189 or target["actor.0.weight"].shape[1] != 202:
        raise ValueError("仅支持189→202维显式迁移；同接口续训请用--resume")
    mapping = list(zip(range(183), range(183))) + [(183, 194), (184, 195), (185, 197)]
    for name in target:
        if name.startswith("actor.") and name != "actor.0.weight":
            if target[name].shape != source[name].shape:
                raise ValueError(f"隐藏层结构不一致：{name}")
            target[name] = source[name]
    target["log_std"] = source["log_std"]
    target["actor.0.weight"].zero_()
    for old, new in mapping:
        target["actor.0.weight"][:, new] = source["actor.0.weight"][:, old]
    for suffix in ("_mean", "_var", "_std"):
        key = "actor_obs_normalizer." + suffix
        for old, new in mapping:
            target[key][:, new] = source[key][:, old]
    # 初始课程的落点固定(-3,0)，落地时间近似击球时间+0.23s。
    # 把旧的三列落点信息折入偏置和剩余时间，避免直接删列破坏已学到的平衡。
    mean = source["actor_obs_normalizer._mean"][0]
    scale = source["actor_obs_normalizer._std"][0] + 0.01
    weights = source["actor.0.weight"]
    target["actor.0.bias"] = target["actor.0.bias"].clone()
    target["actor.0.bias"] += weights[:, 186] * ((-3.0 - mean[186]) / scale[186])
    target["actor.0.bias"] += weights[:, 187] * ((0.0 - mean[187]) / scale[187])
    target["actor.0.bias"] += weights[:, 188] * ((mean[185] + 0.23 - mean[188]) / scale[188])
    target["actor.0.weight"][:, 197] += weights[:, 188] * scale[185] / scale[188]
    target["actor_obs_normalizer.count"] = source["actor_obs_normalizer.count"]
    policy.load_state_dict(target)
    return {
        "source": str(checkpoint),
        "old_dim": 189,
        "new_dim": 202,
        "copied_columns": len(mapping),
        "critic": "重新初始化",
        "optimizer": "重新初始化",
        "folded_forecast_columns": [186, 187, 188],
        "iteration": 0,
    }
