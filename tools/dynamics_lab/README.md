# Booster T1 Dynamics Lab（动作前验与奖励设计工具包）

本工具包用于**在设计或修改 RL 奖励函数之前**，直接基于仓库里的真实 [T1_23dof.urdf](../../robots/T1/T1_23dof.urdf) 和真实电机参数（[booster.py](../../source/badmintonlab_game/badmintonlab_game/assets/robots/booster.py) / [actuator.py](../../source/badmintonlab_game/badmintonlab_game/assets/robots/actuator.py)）对动作进行运动学、静力学与动力学诊断——把每个动作**应该长什么样、物理上能不能做到、有没有梯度悬崖或替代捷径**全部看清楚，再动手写奖励。

零 Isaac Sim 依赖，纯 Python + NumPy 几秒跑完。

---

## 目录结构

```text
tools/dynamics_lab/
├── README.md              # 本说明文档与标准工作流
├── t1_model.py            # 核心引擎：URDF 解析、精确/批量 FK、质心 CoM、静力矩、4Hz PD 电机模型
├── poses.json             # 可编辑动作预设库（含正手挑拍架拍、反面教材、高远、反手、弓步、扣杀等）
├── analyze.py             # 全套 30 万采样工作空间、蹲起/起跳动力学与 Stage 2 正手悬崖分析
├── diagnose_action.py     # 新动作前验 CLI：搜可行流形、测梯度悬崖、算 4Hz PD 耗时、存进 poses.json
├── build_web.py           # 生成离线单文件交互式网页 t1_dynamics_lab.html
├── serve.py               # 极简本地静态 HTTP 服务（便于 SSH 端口转发到笔记本浏览器）
├── data/
│   └── t1_analysis.json   # analyze.py 生成的结构化诊断数据
└── t1_dynamics_lab.html   # 生成好的离线单文件 3D 交互式实验室（双击或通过 serve.py 打开）
```

---

## 标准工作流：设计新动作 / 新奖励之前怎么做？

### 第 1 步：用 `diagnose_action.py` 诊断目标动作是否物理可达、有没有“悬崖”

例如，检查**右侧中位正手过网球** `(x=0.35, y=-0.40, z=1.10)`、期望仰角 `+30°`：

```bash
python tools/dynamics_lab/diagnose_action.py \
  --xyz 0.35 -0.40 1.10 \
  --face forehand \
  --elev 30
```

它会输出：
1. **可行性漏斗**（无自碰撞/触地 → 位置可达 → 拍面朝网 → 仰角达标），以及**对侧拍面（反手替代方案）是否更容易**；
2. **局部梯度悬崖检测**：从 `DEFAULT_Q`（或 `--start_pose fh_lifted_ready`）出发，沿当前 Stage 2 `racket_target_score` 做梯度上升是否会卡死在局部极值、哪些关节梯度符号与目标流形相反；
3. **4 Hz 过阻尼 PD 过渡耗时**（含 25 ms 延迟与转速拐点衰减）；
4. **推荐奖励特征区间（P10–P90）**：如 `grip_z`、`elbow_z` 和各关节角带。

如果想把求出的可行解直接加入 3D 网页可视化：

```bash
python tools/dynamics_lab/diagnose_action.py \
  --xyz 0.25 -0.35 1.55 --face forehand --elev 5 \
  --save_id fh_overhead_new --save_name "正手头顶平抽"
python tools/dynamics_lab/build_web.py --fresh
```

### 第 2 步：在浏览器打开交互式 3D 实验室细调姿态、导出关节角

- **本机**：直接双击打开 `tools/dynamics_lab/t1_dynamics_lab.html`；
- **远程服务器**：
  ```bash
  python tools/dynamics_lab/serve.py --port 8765
  # 在本地电脑执行：ssh -L 8765:localhost:8765 <your-server>
  # 浏览器访问：http://localhost:8765/t1_dynamics_lab.html
  ```
- 在网页 **Tab 1** 拖动滑块调出理想动作后，点击 **“复制当前姿态 JSON”** 或 **“复制 Python 字典”**，直接贴进 `poses.json` 或你的奖励/预备姿代码。

### 第 3 步：更新数据或 URDF 后一键重建

```bash
python tools/dynamics_lab/analyze.py
python tools/dynamics_lab/build_web.py
```

---

## 本次已验证的核心结论：Stage 2 正手上手“引拍悬崖”

1. **手臂不先挑起，正手拍面基本朝下压网**：
   - 在 `DEFAULT_Q` 垂手姿态下，`Right_Shoulder_Pitch=+0.20, Right_Shoulder_Roll=+1.30`，正手面 `+X` 仰角为 **`-15.2°`（天生朝下）**，而反手面 `-X` 天然 **`+15.2°`（朝上）**。
   - 在未抬大臂区间（`ShPitch ∈ [-0.3, +1.19]`），即使勉强朝网，**83.7% 拍面朝下（中位 `-24.2°`）**，能挑过网（`elev ≥ 15°`）的仅 **5.3%**；大臂抬至 `[-1.0, -0.3]` 配合翻肘后，可挑过网比例立即暴涨至 **33.9%**（6.4 倍）。
2. **当前 `racket_target_score` 在垂手起点存在局部梯度悬崖**：
   - 面对右侧中位来球，在 `DEFAULT_Q` 处，当前乘积核对 `Right_Shoulder_Roll` 和 `Waist` 的梯度方向与合法正手流形**完全相反**，局部梯度上升会卡死在 `ShRoll=1.58`（撞死体侧下垂限位，甜区距球还差 `0.44 m`）。
   - 同时，起点的反手初始分高于正手（`0.070 vs 0.042`），形成了明显的“悬崖 + 省力反手替代方案”陷阱——而一旦退化为纯反手，会放弃右半侧大片防守区。
3. **跨过悬崖的关键特征**：
   - 在来球进入己方半场之前（提前引拍期），先把手臂挑起架拍（特征参考：`grip_z ≥ 0.78 m`、`Right_Shoulder_Pitch < -0.4`、`Right_Elbow_Pitch < -0.8`、右侧来球提前微向右拧腰 `Waist < 0`），即可把正手面翻到朝前上方并完全消除起点梯度冲突。
