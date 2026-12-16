# Diffusion-Planner 闭环推理改造技术报告：动力学引导与连续软门控时序集成

> **语言版本**：[English Report](closed_loop_guidance_te_report.md) | 中文详细技术报告  
> **上游声明**：本项目基于 [ZhengYinan-AIR/Diffusion-Planner](https://github.com/ZhengYinan-AIR/Diffusion-Planner)（ICLR 2025 Oral）进行推理侧二次开发与闭环系统评测。  
> **复现说明**：所有实验均基于官方公开权重（`model.pth` / `args.json`）与 nuPlan 公开 `test14-hard` 全量 272 个高难场景，在单卡 Ray 并行闭环仿真流水线上完成；**零重训成本**，所有新特性均通过配置/环境变量开关控制，默认关闭，100% 向后兼容原版。

---

## 一、项目背景：我们在解决什么真实痛点？

基于扩散模型（Diffusion / DiT）的端到端规控规划器（如 `Diffusion-Planner`）能够自然建模城市道路的多模态驾驶行为（例如路口让行/抢行、左/右变道等），但在 **10 Hz 滚动时域闭环控制（Receding-Horizon Closed-Loop Planning）** 中，存在从“单帧开环好看”到“多帧闭环好开”的三大核心鸿沟：

1. **滚动重规划采样抖动（Receding-Horizon Resampling Jitter）**：每次重规划时自车状态与周边障碍物观测的微小变化，会导致扩散采样器在不同步之间采样出存在细微偏差的轨迹（重叠时间段平均偏差约 0.2 m），下游控制器直接跟踪会引发高频方向盘抖动与加减速顿挫。
2. **开环平滑与闭环安全的脱节**：在扩散去噪阶段注入动力学分类器引导（Classifier Guidance）可以明显降低单帧轨迹的横向加加速度（开环 `jy_p95` 约下降 15% 且几乎不损 ADE），但在闭环仿真中，固定权重的梯度引导一方面无法消除跨帧重采样抖动，另一方面在紧跟车、博弈变道等边界场景容易挤压安全余量。
3. **多模态轨迹平均陷阱（Naive Temporal Ensembling 的致命缺陷）**：在机械臂操作（如 ACT）中常用的时序轨迹加权平均（Temporal Ensembling），直接照搬到自动驾驶闭环中非常危险——一旦遇到突发切入、紧急避让或换道决策切换（Mode Switch），把旧模态和新模态的轨迹硬平均，会产生**相位滞后（Phase Lag）**甚至一条“撞上去的中间折衷轨迹”，直接导致碰撞率飙升。

本项目的目标，就是**在不重新训练主干模型的前提下**，构建一套完整的 **“问题诊断 → 推理侧算法改造 → 闭环分层消融 → 全量 272 场景权威验证 → 边界失效归因”** 闭环工程体系。

---

## 二、整体架构与我们的核心增量改动

```mermaid
flowchart LR
    A["nuPlan 闭环环境状态<br/>(自车 + 周边交通参与者 + 高精地图)"] --> B["Diffusion-Planner 编码器<br/>(冻结官方权重)"]
    B --> C["DiT 解码器 + DPM-Solver++<br/>(10 步去噪采样)"]
    G["[新增] 可组合动力学引导<br/>横向 (ay, jy) & 纵向 (ax, jx)<br/>可配去噪时间窗 [t_min, t_max]"] -.-> C
    C --> D["原始 8 秒规划轨迹<br/>(自车系 -> 世界坐标系)"]
    D --> E["[新增] 连续软门控时序集成<br/>w_i = exp(-(m * age + k * div_i^2))<br/>世界坐标系滑窗缓存 (h=3)"]
    E --> F["nuPlan LQR 跟踪控制器 &<br/>运动学自行车模型"]
    F --> H["闭环全量指标评测<br/>(PDMS + 18 项连续动力学统计)"]
    F --> A
```

### 相对原版开源仓库的自研改动清单

| 模块类别 | 新增 / 修改文件 | 工程与算法价值 |
| :--- | :--- | :--- |
| **推理期动力学引导** | [`lateral_dynamics.py`](../diffusion_planner/model/guidance/lateral_dynamics.py), [`longitudinal_dynamics.py`](../diffusion_planner/model/guidance/longitudinal_dynamics.py) | 基于高斯平滑线性代理梯度，惩罚横向加速度/加加速度（$a_y, j_y$）及非对称纵向舒适度阈值（加速 `1.8` / 减速 `3.4 m/s²`） |
| **可组合引导框架** | [`guidance_wrapper.py`](../diffusion_planner/model/guidance/guidance_wrapper.py), [`collision.py`](../diffusion_planner/model/guidance/collision.py) | 支持 `collision` / `lateral` / `longitudinal` 多引导注册组合、连续去噪时间窗 `guidance_time_window` 控制、batch 安全掩码且不污染原版参数字典 |
| **推理确定性与可控开关** | [`decoder.py`](../diffusion_planner/model/module/decoder.py), [`config.py`](../diffusion_planner/utils/config.py) | 配置驱动 `guidance_scale` 与 `diffusion_steps`；环境变量门控 `PLAN_SAMP_SEED`、`PLAN_GUIDANCE_SCALE`、`PLAN_DIFFUSION_STEPS`，保证严格可复现 A/B 对比 |
| **连续软门控时序集成** | [`planner.py`](../diffusion_planner/planner/planner.py) | 在世界坐标系下对齐并缓存历史规划轨迹，依次实现朴素指数衰减 TE、硬阈值模态一致性门控（`PLAN_TE_GATE_THRESH`）与 **连续软自适应衰减门控（`PLAN_TE_SOFT_GATE_K`）**，并内置逐帧轨迹落盘（`PLAN_DUMP_DIR`）与降频重规划（`PLAN_REPLAN_EVERY`）诊断钩子 |
| **自动化闭环评测与分片汇总** | [`run_test14hard_local.py`](../run_test14hard_local.py), [`compare_ab_results.py`](../compare_ab_results.py), [`aggregate_chunked_272.py`](../aggregate_chunked_272.py) | 一键触发 Ray 多进程 GPU 闭环评测、自动提取官方 Macro/Micro PDMS 与 18 项连续动力学分布，并支持大数据集 4×68 内存安全分片无损聚合 |

---

## 三、四阶段迭代排障与演进思路（核心工程方法论）

本项目的每一次算法升级，都不是“盲目调参”，而是由**上一轮闭环实验暴露的量化缺陷**直接驱动的：

### 阶段一：推理期动力学引导（Dynamics Guidance）与瓶颈定位
- **思路**：在去噪末期时间窗 $t \in [0, 0.08]$ 注入横向/纵向动力学梯度，在不改变大体路径的前提下“打磨”轨迹曲率与加加速度。
- **现象**：在 N=56 闭环实验中，可行驶区域合规率提升 `+1.79%`（`changing_lane` 从 `0.200` 升至 `0.400`），但固定引导权重在紧密跟车场景（`following_lane_with_lead: 0.962 → 0.665`）引发了安全余量折损（总体无责碰撞率 `0.8571 → 0.8393`）。
- **结论**：单帧去噪引导解决不了**跨帧重采样抖动**，且在强交互场景下固定强度的引导梯度容易干扰安全边界。

### 阶段二：朴素时序集成（Naive TE）与“相位滞后碰撞”发现（N=3 机制消融）
- **思路**：在世界坐标系下对最近 $h=8$ 帧规划轨迹做慢衰减（$d=0.3$）加权平均，直接滤除跨帧采样抖动。
- **现象**：动力学平滑度（`jerk_p90`、`lon_acc_p90`）确实下降，但**闭环安全发生灾难性崩溃**：综合分从 `0.5410` 暴跌至 `0.3183`，无责碰撞率从 `1.0000` 跌至 `0.6667`。
- **根因定位**：长历史慢衰减在突发变道/避让时引入了严重**相位滞后**，并把旧模态与新模态轨迹强行平均，导致规划轨迹反应迟钝。

### 阶段三：硬阈值模态一致性门控（Hard-Gated TE）与“单帧重置毛刺”发现（N=3 → N=56）
- **思路**：缩短缓存窗口（$h=3, d=0.8$），并引入近期 2.0 s 重叠区间的最大 L2 分歧门控（`gate = 1.0 m`）——一旦当前规划与历史规划分歧超过 1.0 m，立刻判定发生模态切换并清空缓存。
- **现象**：
  - 在 N=3 消融中，碰撞率立刻恢复 `1.0000`，同时 `jerk_p90` 下降 `3.6%`、`lon_acc_p90` 下降 `7.5%`。
  - 但扩展到 **N=56** 覆盖全部 14 类场景后，暴露了隐藏的二次缺陷：`jerk_absmax` 反而上升了 `2.0%`（`1.3952 → 1.4237`），舒适度从 `0.8929` 略降至 `0.8750`。
- **根因定位（Gate-Reset Step Transient）**：二值硬门控在分歧跨过 1.0 m 阈值的那一帧，会瞬间把轨迹从“平滑混合态”硬切回“原始未平滑态”，在切换瞬间制造出一个**阶跃型的加加速度毛刺（1-frame jerk spike）**。

### 阶段四：连续软自适应衰减门控（Continuous Soft Adaptive Decay）与全量 272 场景验证
- **改进方案**：彻底取消二值清零开关，改为对缓存中的每一条历史轨迹 $(s_i, P_i)$ 计算时间年龄 $\Delta t_i = s_{\text{cur}} - s_i$ 与近期 2.0 s 重叠区间的 L2 分歧 $d_i$，采用**连续可微的时空联合指数衰减权重**：
  $$w_i = \exp\big(-(m \cdot \Delta t_i + k \cdot d_i^2)\big), \quad m = 0.8,\; k = 3.0,\; h = 3$$
- **物理与数学直觉**：
  - **常规重采样抖动**（$d_i \approx 0.15\,\text{m}$）：$\exp(-3.0 \times 0.15^2) \approx 0.935$ → 保留约 **93.5%** 的平滑权重，充分抑制高频抖动；
  - **紧急避让 / 模态切换**（$d_i \ge 1.5\,\text{m}$）：$\exp(-3.0 \times 1.5^2) \approx 0.0012$ → 历史权重平滑衰减至接近 0，**既无相位滞后，又无硬切换毛刺**。

---

## 四、nuPlan `test14-hard` 全套闭环实验结果

### 4.1 机制验证消融（N=3）：验证 Naive TE 崩溃与门控修复

| 指标 | `baseline` | `lateral_guidance` | `te_naive` (`h=8, d=0.3`) | **`te_hard_gate` (`h=3, d=0.8, g=1.0m`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score`** | 0.5410 | 0.5410 | 0.3183 | **0.5413** |
| **`no_ego_at_fault_collisions`** | 1.0000 | 1.0000 | 0.6667 | **1.0000** |
| `jerk_p90_mean` (m/s³) | 0.2973 | 0.2976 | 0.2782 | **0.2866 (-3.6%)** |
| `lon_acc_p90_mean` (m/s²) | 0.3086 | 0.3086 | 0.2453 | **0.2854 (-7.5%)** |

### 4.2 四臂横向消融对比（N=56，覆盖全部 14 类高难场景）

| 指标 | `baseline` | `lateral_guidance` (`0.007, [0, 0.08]`) | `te_hard_gate` (`h=3, d=0.8, g=1.0m`) | **`te_soft_gate` (`h=3, d=0.8, k=3.0`)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score` (PDMS)** | 0.7156 | 0.7176 (+0.20%) | 0.7133 (-0.23%) | **0.7356 (+2.00%)** |
| **`no_ego_at_fault_collisions`** | **0.8571** | 0.8393 | **0.8571** | **0.8571** |
| **`drivable_area_compliance`** | 0.9464 | **0.9643 (+1.79%)** | 0.9464 | **0.9643 (+1.79%)** |
| **`ego_is_comfortable`** | 0.8929 | 0.8929 | 0.8750 | **0.9107 (+1.78%)** |
| **`time_to_collision_within_bound`** | **0.7857** | 0.7679 | **0.7857** | **0.7857** |
| `jerk_absmax_mean` (m/s³) | 1.3952 | 1.4021 | 1.4237 | **1.3954** |
| `lon_acc_p95_mean` (m/s²) | 1.4162 | 1.4191 | 1.4135 | **1.4080** |
| `yaw_rate_p95_mean` (rad/s) | 0.1346 | 0.1344 | 0.1338 | **0.1332** |

### 4.3 全量 `test14-hard` 权威验证（N=272/272，100% 场景覆盖）

为彻底消除小样本方差，采用 4×68 互不重叠分片并行仿真 + [`aggregate_chunked_272.py`](../aggregate_chunked_272.py) 精确聚合全部 272 个唯一场景：

#### 官方 nuPlan 聚合指标（14 类 Macro-Average & 272 场景 Micro-Average）

| 指标 | `baseline` (Macro) | **`te_soft_gate` (Macro)** | `baseline` (Micro) | **`te_soft_gate` (Micro)** |
| :--- | :---: | :---: | :---: | :---: |
| **`score` (PDMS)** | 0.7617 | **0.7628 (+0.11%)** | 0.7575 | **0.7582 (+0.07%)** |
| **`ego_is_comfortable` (舒适度)** | 0.9113 | **0.9268 (+1.55%)** | 0.9118 | **0.9265 (+1.47%)** |
| **`no_ego_at_fault_collisions` (无责碰撞)** | 0.8785 | **0.8839 (+0.54%)** | 0.8768 | **0.8824 (+0.56%)** |
| **`ego_is_making_progress` (通行效率)** | 0.9815 | **0.9851 (+0.36%)** | 0.9816 | **0.9853 (+0.37%)** |
| **`time_to_collision_within_bound` (TTC)** | 0.7833 | **0.7839 (+0.06%)** | 0.7794 | **0.7794 (+0.00%)** |
| **`speed_limit_compliance`** | 0.9654 | **0.9658 (+0.04%)** | 0.9644 | **0.9648 (+0.04%)** |
| `drivable_area_compliance` | 0.9571 | 0.9536 (-0.35%) | 0.9559 | 0.9522 (-0.37%) |

#### 全量 272 场景连续动力学指标（越低越平顺，全部 8 项全面改善）

| 动力学指标 | `baseline` (N=272) | **`te_soft_gate` (N=272)** | 变化幅度 |
| :--- | :---: | :---: | :---: |
| `jerk_absmax_mean` (m/s³) | 1.3824 | **1.3776** | `-0.35%` |
| `lon_jerk_absmax_mean` (m/s³) | 1.6561 | **1.6461** | `-0.60%` |
| `lon_acc_absmax_mean` (m/s²) | 1.5665 | **1.5609** | `-0.36%` |
| `lon_acc_p95_mean` (m/s²) | 1.3285 | **1.3254** | `-0.23%` |
| `yaw_acc_absmax_mean` (rad/s²) | 0.1168 | **0.1163** | `-0.43%` |
| `yaw_acc_p95_mean` (rad/s²) | 0.0880 | **0.0868** | `-1.36%` |
| `yaw_rate_absmax_mean` (rad/s) | 0.1732 | **0.1721** | `-0.64%` |
| `yaw_rate_p95_mean` (rad/s) | 0.1632 | **0.1624** | `-0.49%` |

#### 全量 14 类场景细分对比（N=272，格式：`综合分 (舒适度)`）

| 场景类型 | 场景数 N | `baseline` | **`te_soft_gate`** | 综合分变化 |
| :--- | :---: | :---: | :---: | :---: |
| `high_lateral_acceleration` | 20 | 0.578 (c=0.90) | **0.619 (c=0.95)** | **+0.041** |
| `behind_long_vehicle` | 17 | 0.911 (c=0.94) | **0.929 (c=0.94)** | **+0.018** |
| `low_magnitude_speed` | 20 | 0.507 (c=0.95) | **0.523 (c=0.95)** | **+0.016** |
| `following_lane_with_lead` | 15 | 0.903 (c=0.87) | **0.911 (c=0.93)** | **+0.008** |
| `high_magnitude_speed` | 20 | 0.875 (c=0.75) | **0.882 (c=0.80)** | **+0.007** |
| `near_multiple_vehicles` | 20 | 0.668 (c=0.95) | **0.673 (c=1.00)** | **+0.005** |
| `starting_straight_traffic_light_intersection_traversal` | 20 | 0.886 (c=0.90) | 0.886 (c=0.90) | 0.000 |
| `stationary_in_traffic` | 20 | 0.977 (c=0.95) | 0.977 (c=0.95) | 0.000 |
| `stopping_with_lead` | 20 | 0.991 (c=1.00) | 0.991 (c=1.00) | 0.000 |
| `starting_left_turn` | 20 | 0.657 (c=0.95) | 0.656 (c=0.95) | -0.001 |
| `waiting_for_pedestrian_to_cross` | 20 | 0.782 (c=0.95) | 0.781 (c=0.95) | -0.001 |
| `traversing_pickup_dropoff` | 20 | 0.594 (c=1.00) | 0.582 (c=1.00) | -0.012 |
| `starting_right_turn` | 20 | 0.688 (c=0.85) | 0.672 (c=0.85) | -0.016 |
| `changing_lane` | 20 | 0.648 (c=0.80) | 0.597 (c=0.80) | -0.051 |

---

## 五、核心结论与边界失效归因

1. **零重训实现舒适度与安全性的联合收益（全量 272/272 验证）**：
   连续软自适应衰减门控（`te_soft_gate`）在不重新训练模型、不增加任何神经网络推理耗时的前提下，实现全量 Macro 舒适度 **+1.55%**、无责碰撞率 **+0.54%**、通行效率 **+0.36%**、综合分 **+0.11%** 的同步正向提升，同时全部 8 项连续动力学峰值与 p95 指标全面下降。
2. **收益最显著的场景特征**：
   在高动力学与密集交互场景中改善最突出，包括高横向加速度过弯（`high_lateral_acceleration +4.1%` 综合分 / `+5.0%` 舒适度）、大型车遮挡跟车（`behind_long_vehicle +1.8%`）、低速拥堵（`low_magnitude_speed +1.6%`）、密集多车交互（`near_multiple_vehicles` 舒适度达 **100%**）。
3. **诚实的边界失效分析（`changing_lane`）与后续演进方向**：
   在全量 20 个 `changing_lane` 场景中，固定敏感度系数 $k=3.0$ 出现 `-0.051` 回退（贡献了全量 272 场景中多出的 1 例 `drivable_area` 压线）。原因在于：激进变道过程中，跨越车道线的 $0.3\text{--}0.5\,\text{m}$ 中小分歧历史轨迹仍保留了部分混合权重，轻微延迟了横向决断。
   - **后续方向 1（算法侧）**：引入**工况自适应软门控（Maneuver-Aware Gating）**，根据预测横向速度/横摆角速度动态放大 $k$，在主动变道时自动降低历史惯性权重。
   - **后续方向 2（部署侧）**：将 DiT 去噪主干导出为 ONNX / TensorRT FP16，建立端到端推理延迟与闭环数值精度对齐基准。
