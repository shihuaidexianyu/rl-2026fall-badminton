import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/be2e_v3"))
from badmintonlab_game.be2e_v3.e2e_gru_policy import V3EndToEndGRUCore, preprocess_raw_115_to_140
from outcome_training import active_joints, group_advantages, matched, policy_update, prepare, results, select_cases


def trajectory():
    t, n = 6, 3
    run = dict(
        raw=np.zeros((t, n, 2, 115), np.float32),
        latent=np.zeros((t, n, 2, 23), np.float32),
        mean=np.zeros((t, n, 2, 23), np.float32),
        hit=np.zeros((t, n, 2), bool),
        done=np.zeros((t, n), bool),
        timeout=np.zeros((t, n), bool),
        loser=np.full((t, n), -1),
        flags=np.zeros((t, n, 6), int),
        fell=np.zeros((t, n, 2), bool),
        frozen_side=np.array([-1, -1, 1]),
        seed=np.array(41),
    )
    run["raw"][:, :, 1, 0] = 1
    run["raw"][0, :, :, 114] = 1
    run["done"][-1] = True
    run["flags"][-1, 0, 0] = 1
    run["loser"][-1] = [0, 1, -1]
    run["timeout"][-1, -1] = True
    run["hit"][1, :, 0] = True
    run["hit"][3, :, 1] = True
    return run


def test_signs_and_draw_and_bad_referee():
    r = trajectory()
    np.testing.assert_array_equal(results(r)[1], [[-1, 1], [1, -1], [0, 0]])
    r["timeout"][-1, -1] = False
    with pytest.raises(ValueError, match="referee"):
        results(r)


def test_anchors_and_history():
    r = trajectory()
    cases, obs = select_cases(r, 8)
    by_court = {v["court"]: v for v in cases}
    assert (by_court[0]["side"], by_court[0]["start"]) == (0, 4)
    assert (by_court[1]["side"], by_court[1]["start"]) == (1, 2)
    assert sum(x["opportunities"] for x in obs.values()) > len(cases)
    second, _ = select_cases(r, 8, {by_court[0]["bucket"]}, obs)
    changed = next(c for c in second if c["court"] == 0)
    assert changed["start"] == 0 and changed["games"] == 2 * by_court[0]["games"]


def test_opponent_before_fork_must_match_after_fork_can_react():
    ref = trajectory()
    case = dict(court=0, side=0, start=3)
    r = trajectory()
    r["raw"][4, 0, 1, 101] = 1.0
    r["mean"][4, 0, 1, 0] = 0.1
    assert matched(ref, r, case)
    r["raw"][3, 0, 1, 101] = np.finfo(np.float32).eps
    assert not matched(ref, r, case)
    r = trajectory()
    r["flags"][2, 0, 1] = 1
    assert not matched(ref, r, case)


def test_uniform_groups_skip_even_if_all_win():
    for reward in (-1, 0, 1):
        np.testing.assert_array_equal(group_advantages([reward] * 4), np.zeros(4))
    z = group_advantages([-1, -1, -1, 1])
    assert abs(z.mean()) < 1e-12 and z[-1] > 0 and (z[:3] < 0).all()


def test_natural_both_sides_and_only_receiver_after_fork():
    r = trajectory()
    win = trajectory()
    win["loser"][-1, 0] = 1
    win["raw"][4, 0, 1, 17] = 1.0
    win["mean"][4, 0, 1, 8] = 0.1
    case = dict(court=0, side=0, start=3)
    full, retry, rows = prepare(r, [case], r, [r, r, r, win])
    assert len(full) == 5 and (2, 1) not in [(t[1], t[2]) for t in full]
    assert rows[0]["mixed"] and rows[0]["branches_with_opponent_response"] == 1
    assert len(retry) == 4 and all(t[2:4] == (0, 3) for t in retry)
    assert (
        len(prepare(r, [case], win, [r, r, win, win])[1]) == 4
    )  # neutral control is excluded from group normalization
    assert not prepare(r, [case], r, [win] * 4)[1]
    assert not prepare(r, [case], r, [r] * 4)[1]


def test_signed_terminal_update_and_recurrent_export_contract():
    from badmintonlab_game.be2e_v3.e2e_gru_policy import export_v3_torchscript

    torch.manual_seed(10)
    torch.set_num_threads(2)
    model = V3EndToEndGRUCore(hidden_dim=32).eval()
    anchor = V3EndToEndGRUCore(hidden_dim=32).eval()
    anchor.load_state_dict(model.state_dict())
    r = trajectory()
    h = torch.zeros(6, 32)
    prev = torch.zeros(6, 23)
    with torch.no_grad():
        for i, raw_np in enumerate(r["raw"]):
            raw = torch.from_numpy(raw_np).reshape(6, 115)
            x, reset = preprocess_raw_115_to_140(raw, prev)
            mu, h, _ = model.step_features(x, h, reset)
            latent = mu + torch.randn_like(mu) * model.action_std()
            r["mean"][i] = mu.reshape(3, 2, 23).numpy()
            r["latent"][i] = latent.reshape(3, 2, 23).numpy()
            prev = latent.clamp(-6, 6)
    old = model.fusion_head[-1].weight.detach().clone()
    full, _, _ = prepare(r, [], None, [])
    opt = torch.optim.Adam(model.parameters(), lr=5e-6)
    metrics = policy_update(model, anchor, opt, full, [], chunk=2)
    assert metrics["grad_norm"] > 0 and metrics["frames"] == 30
    assert not torch.equal(old, model.fusion_head[-1].weight)
    assert len(active_joints()) == 21
    exported = export_v3_torchscript(model)
    out = exported(torch.from_numpy(r["raw"][0, :, 0].copy()))
    assert out.shape == (3, 23) and torch.isfinite(out).all()


def test_an_untouched_out_is_not_a_receiving_opportunity():
    from outcome_training import incoming_starts

    r = trajectory()
    assert incoming_starts(r, 0, 0, 5) == [4]
    r["flags"][-1, 0, 2] = 1
    r["loser"][-1, 0] = 1
    assert incoming_starts(r, 0, 0, 5) == []


def test_repair_retries_only_unmatched_courts(tmp_path, monkeypatch):
    import json
    from threading import Barrier
    from types import SimpleNamespace

    import train_outcome_selfplay as driver

    r = trajectory()
    cases = [dict(court=0, side=0, start=2), dict(court=1, side=1, start=4)]

    first_branches = Barrier(2, timeout=5)

    def capture(path, args, policy, opponent, seed, extra):
        group = json.loads(Path(extra[1]).read_text())
        if len(group) > 1 and int(extra[3]) in (-1, 0):
            first_branches.wait()
        data = trajectory()
        if len(group) > 1:
            data["raw"][3, 1, 1, 5] = 1
        return data

    monkeypatch.setattr(driver, "rollout", capture)
    _, retry, rows, attempts = driver.collect_retries(
        tmp_path, SimpleNamespace(branches=2, workers=2), None, None, 41, r, cases
    )
    assert len(rows) == 2 and all(row["paired"] for row in rows)
    assert [a["exact"] for a in attempts] == [1, 1] and len(retry) == 0


def test_eval_reports_returns_from_the_selected_physical_side():
    from train_outcome_selfplay import match_report

    r = trajectory()
    r["frozen_side"] = np.array([1, 0, 1])
    _, score = results(r)
    p = match_report(r, score[np.arange(3), 1 - r["frozen_side"]])
    assert (p["wins"], p["losses"], p["draws"]) == (0, 2, 1)
    assert p["receive_contacts"] <= p["receive_opportunities"]
    assert p["playable_returns"] <= p["receive_contacts"]


def test_partial_capture_requires_terminal_for_every_requested_court():
    r = trajectory()
    r["done"][:, 2] = False
    with pytest.raises(ValueError, match="terminal"):
        results(r)
    _, scores = results(r, [0, 1])
    assert np.isnan(scores[2]).all()
    with pytest.raises(ValueError, match="terminal"):
        results(r, [1, 2])


def test_pilot_checkpoint_export_and_finished_restart(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import train_outcome_selfplay as driver

    torch.manual_seed(922)
    model = V3EndToEndGRUCore(hidden_dim=32)
    init = tmp_path / "init.pt"
    torch.save(dict(student_state_dict=model.state_dict(), hidden_dim=32), init)
    for side in range(2):
        (tmp_path / f"player{side}_cfg.py").write_text(f"SIDE = {side}\n")
    args = SimpleNamespace(
        init=init,
        baseline=init,
        spawn_dir=tmp_path,
        out=tmp_path / "run",
        rounds=1,
        cases=2,
        branches=4,
        workers=2,
        courts=3,
        seed=41,
        eval_seed=60,
        evaluate=False,
    )
    calls = []

    def capture(path, args, policy, opponent, seed, extra=()):
        calls.append(path)
        return trajectory()

    monkeypatch.setattr(driver, "rollout", capture)
    driver.train(args)
    assert (args.out / "complete.json").is_file()
    checkpoint = torch.load(args.out / "round_01/checkpoint.pt", weights_only=False)
    assert checkpoint["metrics"]["exact_groups"] >= 2 and checkpoint["metrics"]["mixed_groups"] == 0
    before = list(calls)
    driver.train(args)
    assert calls == before


@pytest.mark.parametrize("workers", [1, 2])
def test_side_swapped_validation_pairs_courts_and_fixed_opponent(tmp_path, monkeypatch, workers):
    import json
    from threading import Barrier
    from types import SimpleNamespace

    import train_outcome_selfplay as driver

    first_batch = Barrier(workers, timeout=5)

    def capture(path, args, policy, opponent, seed, extra):
        if path.name.endswith("_candidate_vs_1561_0.npz"):
            first_batch.wait()
        r = trajectory()
        r["frozen_side"] = (np.arange(3) + int(extra[1])) % 2
        return r

    monkeypatch.setattr(driver, "rollout", capture)
    args = SimpleNamespace(out=tmp_path, eval_seed=17, workers=workers, courts=3, init="frozen", baseline="baseline")
    driver.evaluate(args, "candidate")
    summary = json.loads((tmp_path / "validation/paired_summary.json").read_text())
    assert summary["score_vs_1561"] == dict(mean=0.5, ci95=[0.5, 0.5])
    assert summary["score_gain_vs_1559"] == dict(mean=0.0, ci95=[0.0, 0.0])
