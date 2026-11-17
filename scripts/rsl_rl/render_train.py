"""Record the single-learner training scenario (serves and feeds, player 1 standing still) of one checkpoint to MP4.

    python scripts/rsl_rl/render_train.py <run name>[@N] --output /abs/path/clip.mp4 [--video_length 1000] [--slowdown 0.5]

The checkpoint is exported and self-checked by ``export_policy.py`` first, the command mode is the one the run was
trained with, and the policy acts deterministically like in evaluation. Each frame carries the kind of the current
rally, the learner's hits so far, how the previous rally ended and a running tally.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from isaaclab.app import AppLauncher

HERE = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint", help="<run name>[@iteration], a run directory or a model_N.pt")
parser.add_argument("--task", default="BadmintonLab-Game-Play-Train")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--output", type=Path, required=True, help="Output MP4 path.")
parser.add_argument("--video_length", type=int, default=1000, help="Frames (50 per simulated second).")
parser.add_argument("--slowdown", type=float, default=1.0, help="Playback speed factor: 0.5 plays at half speed.")
parser.add_argument("--width", type=int, default=1280)
parser.add_argument("--height", type=int, default=720)
parser.add_argument("--shuttle_scale", type=float, default=1.5, help="Visual-only shuttle mesh scale.")
parser.add_argument("--camera_eye", type=float, nargs=3, default=(8.5, -11.0, 7.0))
parser.add_argument("--camera_target", type=float, nargs=3, default=(0.0, 0.0, 0.2))
AppLauncher.add_app_launcher_args(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.slowdown <= 0:
    parser.error("--slowdown must be positive")


def resolve_model(spec: str) -> dict:
    """Export (if needed) in a separate process, as evaluate.py does, and read the mode the run was trained with."""
    proc = subprocess.run(
        [sys.executable, str(HERE / "export_policy.py"), "--resolve", spec], stdout=subprocess.PIPE, text=True
    )
    lines = proc.stdout.strip().splitlines()
    if proc.returncode != 0 or not lines:
        raise SystemExit(f"cannot prepare {spec!r}")
    model = json.loads(lines[-1])
    meta = json.loads(Path(model["path"]).with_suffix(".json").read_text())
    model["command_mode"] = meta["command_mode"]
    model["iteration"] = meta["iteration"]
    return model


MODEL = resolve_model(args_cli.checkpoint)
args_cli.headless = True
args_cli.enable_cameras = True
args_cli.livestream = 0
sys.argv = [sys.argv[0]] + hydra_args
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import badmintonlab_game.tasks  # noqa: E402, F401
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import omni.replicator.core as rep  # noqa: E402
import torch  # noqa: E402
from badmintonlab_game.tasks.manager_based.badmintonlab_game.training_env import CAUSES  # noqa: E402
from isaaclab_tasks.utils.hydra import hydra_task_config  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from render_scene import MatchVisuals  # noqa: E402

BANNER_FRAMES = 75  # how long the result of a finished rally stays on screen (1.5 s)


def annotate(frame, lines, font):
    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    y = 14
    for text, colour in lines:
        draw.text((18, y), text, fill=colour, font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        y += 34
    return np.asarray(image)


@hydra_task_config(args_cli.task, "")
def main(env_cfg, _agent_cfg):
    env_cfg.scene.num_envs = 1
    env_cfg.seed = args_cli.seed
    env_cfg.command_mode = MODEL["command_mode"]
    if args_cli.device is not None:
        env_cfg.sim.device = args_cli.device
    env_cfg.sim.render_interval = env_cfg.decimation
    env_cfg.sim.render.antialiasing_mode = "DLAA"
    env_cfg.sim.render.enable_shadows = True
    env_cfg.sim.render.enable_ambient_occlusion = True
    env_cfg.viewer.origin_type = "env"
    env_cfg.viewer.env_index = 0
    env_cfg.viewer.eye = tuple(args_cli.camera_eye)
    env_cfg.viewer.lookat = tuple(args_cli.camera_target)
    env_cfg.viewer.resolution = (args_cli.width, args_cli.height)
    output = args_cli.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    env = gym.make(args_cli.task, cfg=env_cfg)
    try:
        raw = env.unwrapped
        device = raw.device
        obs, _ = env.reset()
        visuals = MatchVisuals(raw, args_cli.shuttle_scale)
        policy = torch.jit.load(MODEL["path"], map_location=device).eval()
        fps = round(1.0 / raw.step_dt)
        render_product = rep.create.render_product(env_cfg.viewer.cam_prim_path, env_cfg.viewer.resolution)
        rgb = rep.AnnotatorRegistry.get_annotator("rgb", device="cpu")
        rgb.attach([render_product])
        font = ImageFont.load_default(size=26)
        title = f"{MODEL['name']}  mode={MODEL['command_mode']}"
        tally = {kind: {"rallies": 0, "hit": 0} for kind in ("serve", "feed")}
        causes = {kind: {name: 0 for name in CAUSES} for kind in tally}
        banner, banner_left, frames = "", 0, 0
        try:
            for _ in range(10):
                raw.sim.render()
            print(f"[INFO] Recording {args_cli.video_length} frames to {output}", flush=True)
            with imageio.get_writer(
                output, fps=fps * args_cli.slowdown, codec="libx264", pixelformat="yuv420p", macro_block_size=2
            ) as writer:
                for _ in range(args_cli.video_length):
                    if not simulation_app.is_running():
                        break
                    with torch.inference_mode():
                        action = policy(obs["player_0"]).to(device=device, dtype=torch.float32)
                        obs, extras = env.step(action)
                    if bool(raw.end_mask[0]):
                        kind = "feed" if bool(raw.end_feed[0]) else "serve"
                        hits = int(raw.end_hits[0, 0])
                        cause = CAUSES[int(raw.end_cause[0])]
                        tally[kind]["rallies"] += 1
                        tally[kind]["hit"] += hits > 0
                        causes[kind][cause] += 1
                        banner = f"last: {kind}, {'hit x' + str(hits) if hits else 'no touch'}, ended: {cause}"
                        banner_left = BANNER_FRAMES
                    visuals.update()
                    raw.sim.render()
                    now = "feed" if bool(raw.is_feed[0]) else "serve"
                    lines = [
                        (title, (255, 255, 255)),
                        (f"now: {now}   learner hits: {int(raw.hits_by[0, 0])}", (255, 230, 120)),
                        (
                            f"tally  serve {tally['serve']['hit']}/{tally['serve']['rallies']}  "
                            f"feed {tally['feed']['hit']}/{tally['feed']['rallies']}  (rallies with a touch)",
                            (190, 220, 255),
                        ),
                    ]
                    if banner_left > 0:
                        lines.append((banner, (255, 150, 150)))
                        banner_left -= 1
                    writer.append_data(annotate(rgb.get_data()[:, :, :3], lines, font))
                    frames += 1
                    if frames % 200 == 0:
                        print(f"[INFO] Recorded {frames}/{args_cli.video_length} frames", flush=True)
        finally:
            rgb.detach()
            render_product.destroy()
        print(f"[INFO] Saved {frames} frames ({frames / fps:.1f} s of simulation): {output}", flush=True)
        for kind in tally:
            done = tally[kind]["rallies"]
            print(
                f"[INFO] {kind}: {done} rallies ended, {tally[kind]['hit']} with a touch; "
                f"causes { {k: v for k, v in causes[kind].items() if v} }",
                flush=True,
            )
    finally:
        env.close()


if __name__ == "__main__":
    try:
        main()
    finally:
        simulation_app.close()
