"""M1-b 连续考题的纯张量统计，便于不启动仿真器时检查计分口径。"""

import torch


def record_exam_resets(ids, reset_terminated, exam_done, exam_fell):
    """记摔倒并结束尚未完成的试次；同一步成功后摔倒仍算失败。"""
    falling = ids[reset_terminated[ids]]
    exam_fell[falling] = True
    unfinished = ids[~exam_done[ids]]
    exam_done[unfinished] = True


def summarize_continuation(records, plan):
    pair = records["ok"].all(-1) & ~records["fell"]
    first = records["ok"][:, 0] & ~records["fell"]
    second = records["ok"][:, 1] & ~records["fell"]
    elapsed = records["budget"][:, 1] - records["lead"][:, 1]
    labels = plan["rows"][:, 0].long()

    def group(mask):
        n = int(mask.sum())
        success = mask & second
        vals = elapsed[success]
        racket = records["racket_std"][mask.unsqueeze(-1).expand_as(records["ok"]) & records["ok"]]
        racket = racket[torch.isfinite(racket)]
        target_distance = records["racket_distance"][mask]
        target_distance = target_distance[torch.isfinite(target_distance)]
        return {
            "trials": n,
            "pair_success": float(pair[mask].float().mean()),
            "first_success": float(first[mask].float().mean()),
            "second_success": float(second[mask].float().mean()),
            "fall_rate": float(records["fell"][mask].float().mean()),
            "uncompleted_trial_rate": float((~records["seen"][mask]).any(-1).float().mean()),
            "feeder_invalid_trial_rate": float(
                (records["seen"][mask] & ~records["valid"][mask]).any(-1).float().mean()
            ),
            "second_prepare_s_median_success_only": float(vals.median()) if len(vals) else None,
            "second_prepare_s_p90_success_only": float(torch.quantile(vals, 0.9)) if len(vals) else None,
            "energy_j_mean": float(records["energy"][mask].mean()),
            "racket_std_cm_median_ready_only": float(racket.median() * 100) if len(racket) else None,
            "racket_target_distance_m_median_all_valid": (
                float(target_distance.median()) if len(target_distance) else None
            ),
            "racket_target_distance_m_p90_all_valid": (
                float(torch.quantile(target_distance, 0.9)) if len(target_distance) else None
            ),
        }

    conditions = [{**label, **group(labels == i)} for i, label in enumerate(plan["conditions"])]
    by_turn = {}
    for name in dict.fromkeys(c["turn"] for c in plan["conditions"]):
        selected = torch.tensor([i for i, c in enumerate(plan["conditions"]) if c["turn"] == name])
        by_turn[name] = group(torch.isin(labels, selected))
    return {
        "overall": group(torch.ones(len(pair), dtype=torch.bool)),
        "by_turn": by_turn,
        "conditions": conditions,
        "note": "失败和未完成均保留在成功率分母；耗时仅统计成功样本，须与成功率一起看。专项固定 5 物理步延迟，原考题保留随机延迟。",
    }
