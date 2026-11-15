"""Read-only playback measurements for finite motion clips; no policy or physics changes."""

from __future__ import annotations

import math


class GaitPlaybackRecorder:
    """Capture terminal state before automatic reset, including unsuccessful attempts."""

    def __init__(self, env):
        self.env = env
        self.records = []
        self.original_reset = env._reset_idx
        env._reset_idx = self.reset

    def reset(self, ids):
        base = self.env
        errors = base.errors()
        for index in ids.tolist():
            steps = int(base.episode_length_buf[index])
            if steps == 0:
                continue
            root_height = float(base.robot.data.root_pos_w[index, 2]-base.scene.env_origins[index, 2])
            gravity_z = float(base.robot.data.projected_gravity_b[index, 2])
            reasons = []
            if root_height < .45:
                reasons.append("root_height")
            if gravity_z > -.70710678:
                reasons.append("tilt")
            if float(errors["root"][index]) > .75**2:
                reasons.append("root_tracking_error")
            if float(errors["joint"][index]) > .8**2:
                reasons.append("joint_tracking_error")
            duration = steps*base.step_dt
            ended = int(base.frame[index]) >= base.last_frame
            self.records.append({
                "env": index, "attempt": 1+sum(r["env"] == index for r in self.records),
                "start_frame": int(base.start_frame[index]), "end_frame": int(base.frame[index]),
                "duration_s": duration, "reached_reference_end": ended,
                "failed": bool(reasons), "failure_reasons": reasons,
                "root_height_m": root_height,
                "rmse": {name: math.sqrt(max(0., float(total[index])/duration))
                         for name, total in base.error_sum.items()},
                "terminal_error": {name: math.sqrt(max(0., float(value[index]))) for name, value in errors.items()},
            })
        return self.original_reset(ids)


def tracking_overlay(frame, sample, checkpoint, duration, reference_source, reset_notice=False):
    """Draw only measured state; explicitly distinguish clip resets from continuous walking."""
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    image = Image.fromarray(frame)
    draw = ImageDraw.Draw(image)
    font_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    font = ImageFont.truetype(font_path, 24)
    small = ImageFont.truetype(font_path, 20)
    width, height = image.size
    draw.rectangle((0, 0, width, 141), fill=(17, 31, 47))
    draw.text((18, 8), f"{checkpoint}  |  新数据步态跟踪 · 模型独立控制 · 原速", font=font, fill="white")
    draw.text((18, 49), f"第 {sample['attempt']} 次  |  参考 {sample['reference_time_s']:.2f} / {duration:.2f} s"
              f"  |  实际水平速度 {sample['speed_m_s']:.2f} m/s", font=font, fill=(210, 230, 244))
    error = sample["instant_error"]
    draw.text((18, 91), f"关节误差 {error['joint']:.3f} rad  |  身体位置误差 {error['root']:.3f} m"
              f"  |  脚位置误差 {error['feet']:.3f} m", font=small, fill=(210, 230, 244))
    draw.rectangle((0, height-78, width, height), fill=(17, 31, 47))
    draw.text((18, height-72), f"来源：{reference_source}  |  单段参考 {duration:.2f} 秒，末帧或失败后自动重置",
              font=small, fill="white")
    draw.text((18, height-39), f"从参考首姿态初始化 · 每次重置均保留  |  已完成 {sample['completed_attempts']} 次，"
              f"失败 {sample['failed_attempts']} 次", font=small, fill=(210, 230, 244))
    if reset_notice:
        draw.rectangle((width-290, 163, width-20, 216), fill=(147, 71, 26))
        draw.text((width-275, 173), "回合已重置到参考首帧", font=small, fill="white")
    return np.asarray(image)
