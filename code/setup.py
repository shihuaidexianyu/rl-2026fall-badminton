"""将 code/ 安装为 badmintonlab_game，不需要重复的外层目录。"""

from setuptools import setup

setup(
    name="badmintonlab_game",
    version="0.1.0",
    description="Booster T1 badminton training with Isaac Lab and RSL-RL",
    packages=["badmintonlab_game", "badmintonlab_game.assets", "badmintonlab_game.legacy"],
    package_dir={"badmintonlab_game": "."},
    python_requires=">=3.10",
    install_requires=["gymnasium", "packaging", "rsl-rl-lib>=3.0.1", "tensordict"],
    zip_safe=False,
)
