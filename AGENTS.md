# 项目说明

本仓库用 Isaac Lab 和 RSL-RL 训练、续训并评测羽毛球机器人。训练入口是 `code/train.py`；后台运行用 `bl-train`。

- 项目代码统一放在 `code/`，其下最多一层子目录；不要恢复 `source/.../tasks/manager_based/...` 的模板套层。

- 训练环境使用 `source /personal_fast_storage/badminton/activate.sh` 激活；依赖用 `uv` 管理。
- 不要中断正在运行的 `train-*` 任务。
- 训练存档和 TensorBoard 数据在工作区 `runs/`，控制台日志在 `logs/`；保留旧结果和失败记录。
- 只维护训练、存档、评测与导出所需代码；不增加队列、审批、指纹、账本或自动索引层。
- 未经用户要求，不提交或推送。
- 修改代码后运行相关测试。
