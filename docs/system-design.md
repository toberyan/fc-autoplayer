# FC 自动玩家系统设计：YOLO 感知 + Laya 决策

版本 v0.1 / 2026-10-24 / 目标机器：ThinkBook X G2（Ultra 9 285H，16 核，无独显，Deepin 25）

---

## 0. 术语与前提

**Laya** 指 Convai Innovations 的非自回归 System 1 决策模型（`convaiinnovations/laya`，
421M，ModernBERT-large 编码器 + 决策头）。它的接口是 `predict(state, questions)`：
输入一段**文本** state，一次前向同时回答多个 typed question（`choice` / `score` / `noul`），
输出带校准概率的答案，不生成文本。上下文 512 token（`laya`）/ 1024 token（`laya-typed-decisions`）。

**关键约束由此推出：Laya 不吃图像。** 所以 YOLO 的职责不是"看"，而是"把画面翻译成 Laya 能读的文本"。
整条链路的成败，落在第 2 层的状态编码上，不在模型本身。

如果 "Laya" 实际指 LayaAir 引擎或别的模型，第 3/4 层要换，其余结构不变。

---

## 1. 设计定位

**目标**：本地、离线、跨游戏（至少 10 款 FC 游戏）、无人工干预地玩 FC，
不是"通关马里奥"的定制脚本。

这个目标决定了三条硬约束：

| 约束 | 来源 | 对架构的影响 |
|---|---|---|
| 不能依赖逐游戏硬编码的 RAM 地址 | 要跨 279 个 ROM | 感知必须走视觉（YOLO），RAM 只作可选增强通道 |
| 快环 ≥ 20 Hz，画面到按键 ≤ 50 ms | FC 60 fps，人类反应约 200 ms | 感知 + 反射必须在 22 ms 内闭环，Laya 不参与快环 |
| 慢环 1.5 Hz，策略延迟 ≤ 0.8 s | Laya 在本机 CPU 上就是这个量级（实测） | Laya 只出"打法"参数，不出逐帧按键 |
| 无 GPU，全部推理在 CPU | `torch.cuda` 与 `torch.xpu` 均不可用 | YOLO@320 实测 19 ms；Laya 跑慢环，M5 再做 int8/ONNX 压到 1 s 内 |

**这张表是改过的。** 初稿写的是"决策频率 ≥ 5 Hz、端到端 ≤ 250 ms"，
那是把 YOLO 和 Laya 放在同一条链上的假设；实测证明 Laya 单次前向就要 1.1 s 以上，
两者不可能同频。改成双环后，两条链各有各的指标，互不拖累。

---

## 2. 为什么是 YOLO + Laya，而不是端到端 RL

端到端 PPO 在 Super Mario Bros 上早就有成熟结果（Kautenja 的 `gym-super-mario-bros` 就是这条路线）。
但它的产物是**一个游戏一个策略网络**，换游戏要重训，且不可解释、不可插话。

YOLO + Laya 的价值在别处：

1. **可解释**：每一步都能导出"看到了什么 → 问了什么问题 → 答了什么概率"，
   失败可以归因到感知还是决策，而不是黑盒调参。
2. **可干预**：Laya 输出的是概率，天然支持"置信度低于阈值就交给规则宏或暂停求人"。
   端到端 RL 没有这个中间量。
3. **可跨游戏**：YOLO 学的是"玩家/敌人/子弹/坑"这类跨游戏共有的视觉范畴；
   Laya 学的是"威胁多大、该不该跳"，也是跨游戏共有的决策。只有这两层都通用，才谈得上跨游戏。
4. **数据效率**：Laya 是判别式小模型，微调只需要几千条决策样本，不是百万帧 RL rollout。

代价也要说清：

- **YOLO 在 256×240 上对小目标吃力**（敌人只有 16×16 像素），必须专门处理（见 4.2）。
- **Laya 的数值/空间推理弱**：双向编码器不是为几何推理训练的，state 必须离散化、方位化（见 4.3）。
- **零样本效果一定不够**：实测 Laya 对马里奥局面的校准置信度只有 0.044，最高项概率 0.328
  （附录 A.4.1）——它自己承认没把握。M3 只做冒烟，达标靠 M4 微调。

---

## 3. 系统分层

### 3.0 先看三张实测表：它们改掉了原始设计

文档初稿假设"YOLO 20 Hz + Laya 8 Hz"能闭环。在本机实测后，这个假设不成立，
架构必须改成双环。三张表是本机 16 核实测（ThinkBook X G2，无 CUDA、无 XPU）：

**YOLO11n（预训练 COCO 权重，纯 CPU，8 线程）**

| 输入尺寸 | 中位延迟 | 可用频率 |
|---|---|---|
| 256 | 12.7 ms | 78 Hz |
| 320 | 19.3 ms | 51 Hz |
| 416 | 31.5 ms | 31 Hz |
| 640 | 52.7 ms | 19 Hz |

**Laya（真实权重 421 M + 决策头，CPU fp32）**

延迟有两个决定因素，实测拆开如下。

固定 state 417 字符、5 个问题项（初稿配置）：**1840 ms**。

固定 state 约 250 字符、只改问题数：

| 问题数 | 延迟 | 可用频率 |
|---|---|---|
| 1（intent） | 333 ms | 3.0 Hz |
| 2（intent + risk） | 593 ms | **1.7 Hz** |
| 3 | 877 ms | 1.1 Hz |
| 5（初稿全部） | 1387 ms | 0.72 Hz |

**每多一个问题约 +265 ms**，是干净的线性关系（因为每个问题都要把 state 重编码一遍，
`head_max_len: 192`）。而 state 从 250 加到 417 字符，在 5 问配置下多花 453 ms。

关键验证：同一个问题在不同问题组合里答案完全一致（intent 恒为 advance_right，p=0.764），
**说明问题之间不互相干扰，可以按需增删**。

**结论：慢环的真实档位是 1.5 Hz，不是 0.5 Hz——前提是常驻问题只留 2 个。**
初稿"5 问全问"的 1.84 s 是自己给自己加的负担，砍到 2 问就快了 3 倍。
原设计里"Laya 前向 70~110 ms"是按 GPU 经验拍的，实测差 6~20 倍，已作废。

首次加载（ModernBERT-large）4.7~14.9 s，取决于页缓存是否命中；进程常驻后不再重复。

**三条推论**

1. **YOLO 不是瓶颈**：320 输入 19 ms，比 60 Hz 内核宽松得多，可以每 2 帧检测一次。
2. **Laya 只能待在慢环**：2 问配置下 1.5 Hz，输出"打法"（往哪走、激进还是保守），
   不能输出逐帧按键。离 8 Hz 差 5 倍，这条没有商量余地。
3. **快环必须有另一个控制器**：128 token 以内的小模型、或规则反射层、或从 Laya 蒸馏出来的
   小控制网——延迟必须 < 10 ms。

改造后的架构：

```
┌─ 慢环 1.5 Hz（策略层，Laya 的地盘）────────────────────────────────────┐
│  帧摘要缓冲 ──▶ L2 状态编码（≤512 token）──▶ L3 Laya（0.59 s）   │
│                                                   │                  │
│                                                   ▼ policy           │
│                                    {target: advance, risk: cautious,  │
│                                     use_item: no, stuck: reset}       │
└───────────────────────────────────────────────────┼──────────────────┘
                                                    │ 每秒刷新一次
┌─ 快环 30 Hz（反射层，决定按键）────────────────────▼──────────────────┐
│                                                                      │
│  L0 内核 60 fps ─▶ L1 YOLO11n@320（19 ms）─▶ L2' 结构化感知（1 ms）  │
│       ▲                                                  │           │
│       │ 8-bit 按键                                        ▼           │
│       └────────────────────────── L4 快环控制器（< 2 ms）             │
│                                   规则反射 / 从 Laya 蒸馏的小网       │
└──────────────────────────────────────────────────────────────────────┘

L5 调度：内核线程 60 Hz 锁步，不等感知也不等策略；感知 30 Hz；策略 1.5 Hz
L6 数据工厂：OAM 自动标注 → YOLO 训练集；Laya 慢跑轨迹 → 蒸馏快环；复盘 → Laya 微调集
```

关键变化一句话：**Laya 从"控制器"降级为"教练"**，它每秒说一次"这关该怎么打"，
真正按 60 Hz 按键的是快环。这不是妥协，是 Laya 的能力边界决定的——
它是判别式分类模型（训练场景是邮件分流），不是实时控制器。

### 3.1 L0 内核：nes-py 无头模拟器

选它而不是 FCEUX/Mesen 的理由只有一个：**它是进程内库，能锁步、能读 RAM、能存快照**。
FCEUX 要靠 Lua + IPC，Mesen 没有稳定的自动化接口，做闭环控制都得加一层进程间同步，
延迟和确定性都变差。

- **版本必须是 9.x，且必须是 Python ≥ 3.13。** 这一条不是偏好，是实测结论：
  本机 Python 3.12 只能装到 `nes-py==8.2.1`，而 8.2.1 不支持 mapper 4（MMC3）——
  本机 279 个 ROM 里有 92 个（33%）栽在这上面。另外 8.2.1 在 numpy 2 下会因
  `uint8 * int` 溢出直接拒绝所有 ROM，且个别 ROM 会在 `reset()` 时 SIGSEGV。
  完整数据见附录 A。
- 9.x 是 Gymnasium 接口，且新增了本项目正需要的三个能力：`ram_values(specs)`（批量读 RAM）、
  `dump_state()`/`load_state()`（快照）、`VectorNESEmulator`（同 ROM 批量并行）。
- **内核必须跑在独立子进程里。** 8.2.1 实测有 ROM 能把进程打成段错误；
  即便 9.x 修了健壮性，C++ 扩展崩了也不该拖垮主控。用 `multiprocessing` + 共享内存传帧，
  主控负责感知/决策/落盘，内核只负责 step 和回帧。
- **本机实测**：MMC3 ROM（冒险岛2 中文版）上 `step()` 耗时 0.826 ms，合 **1210 fps**，
  是 60 Hz 的 20 倍余量。这个余量不是浪费——它是 3.5.2 那套 MPC 微规划的前提。
- **快照能力确认**：9.x 用 `dump_state()` / `load_state()`（8.x 叫 `snapshot`/`restore`，已改名）。
  动作空间是 `Discrete(256)`（8 bit 全组合），不是 8.x 的 `MultiBinary(8)`——代码从 8.x 迁移时
  这两个地方最容易踩空，实测报错分别是 `TypeError: only 0-dimensional arrays...` 和属性不存在。
- **确定性**：同一个 snapshot + 同一串动作必须产生同一帧，否则数据工厂和复盘全部失效。
  每次采集前用 `np.random.seed` + `load_state` 复位验证一次。

### 3.2 L1 感知：YOLO11n + 可选 RAM 通道

两路并行，互为校验：

- **视觉路（主）**：YOLO11n，原图 256×240 直接送 `imgsz=320`（实测 19.3 ms，相当于 1.25× 放大）。
  **不做 4× 上采样**——320 输入已经让 16×16 的敌人落在检测头的有效尺度上，
  再放大到 1024 只是多花 3~5 倍算力买不到精度。小目标真正靠的是训练期的 mosaic 增强
  与 anchor 重设（见 4.2），不是推理期的插值。
- **RAM 路（辅）**：读 `$0200-$02FF`（多数 NES 游戏把 OAM 影子表放在这里），
  得到 64 个 sprite 的 `y / tile / attr / x`。这条路**准但不可移植**，
  只用于给视觉路做自动标注和在线一致性校验，不作为主决策输入。

### 3.3 L2 状态编码：全系统的重心

Laya 的上下文上限是 512 token，但**实测它吃不下那么多**：417 字符的 state 置信度 0.328，
202 字符的精简版 p_max 0.848 / 校准 confidence 0.611（4.3 节）。所以编码器的目标不是塞满上下文，而是
**控制在 200 字符量级，只写当前威胁和下一步**。

原则：

1. **离散化**：坐标不用像素绝对值，用 tile 单位 + 相对方位。
   `dx=+40px` → `2 tiles ahead`；`dy=+8` → `level`。
2. **方位词优先**：`left / ahead / ahead-left / above / below`，比坐标数值更容易被编码器利用。
3. **只保留决策相关的实体**：按"与玩家的距离 × 威胁权重"排序，**最多 3 个**。
   实测 5 个以上实体只会稀释判断（4.3 节的 p_max 0.328 vs 0.848；后者不是校准 confidence）。
4. **带一点历史**：最近 6 个动作、本关死亡次数、是否卡住。否则模型无法区分"刚起跳"和"站在地上"。
5. **目标提示放最前**：长程目标（1.5 Hz 更新）作为第一行，相当于给决策层一个 condition。
6. **硬断言长度**：拼装完检查字符数 ≤ 240、token ≤ 256，超了按优先级丢实体并打日志——
   不让模型静默截断，也不让自己悄悄塞满。（实测 3 个实体时要 221 字符，所以预算定 240
   而不是 220：220 会让编码器每次都退化成 2 个实体。）

### 3.4 L3 慢环决策：问战术，不问按键

这是全方案最关键的设计选择，而且是被实测数字逼出来的。

初稿问的是 `direction / jump / fire / duck`——即"下一帧按什么"。实测 Laya 一次前向 0.3~1.8 秒，
等它答完，马里奥已经冲出悬崖了。所以问题必须换成**一秒尺度上仍然有意义的问题**，
而且**问题数量直接决定延迟**（每个 +265 ms，见 3.0）。问题集因此拆成两层。

**常驻层：每轮都问，2 个，593 ms**

```python
CORE = {
    "intent": {
        "type": "choice",
        "instructions": "What should the player try to accomplish in the next second?",
        "criteria": ["advance_right", "advance_left", "hold_position",
                     "retreat", "explore_vertical"],
    },
    "risk": {
        "type": "choice",
        "instructions": "Given the threats on screen, how aggressively should the player move?",
        "criteria": ["rush", "normal", "cautious", "defensive"],
    },
}
```

**事件层：触发时才问，一次一个，+265 ms**

```python
TRIGGERED = {
    # 触发条件               问题体
    "use_item":  (lambda w: w.has_item and w.threat_ahead,
                  {"type": "noul",
                   "instructions": "Should the player use the special item or ability now?"}),
    "take_pipe": (lambda w: w.pipe_nearby,
                  {"type": "noul",
                   "instructions": "Should the player enter the pipe or door visible nearby?"}),
    "stuck_fix": (lambda w: w.stuck_frames > 120,
                  {"type": "choice",
                   "instructions": "The player has not advanced for 3 seconds. What should be tried?",
                   "criteria": ["jump_in_place", "back_up_then_jump",
                                "change_direction", "wait", "reset_level"]}),
}
```

事件层不只是省时间：`use_item` 只在真有道具时才问，避免模型对不存在的道具瞎猜；
`stuck_fix` 只在真卡住时才问，平时不污染 context。

两个实测约束必须写进编码器，否则会静默出错：

- **单问题的选项数必须在 3~10 之间**。Laya 配置里 `temperature_by_options` 的 `choice:11+` 是 0.1，
  库加载时会判定该值非法并强制 fallback 到 0.5，同时打印
  `treat confidence from the affected entries as uncalibrated`——也就是 11 项以上时概率不可信
  （实测日志确认）。本方案最多 5 项，安全。
- **问题之间在编码上完全隔离**。实测同一 state 下 intent 在 1/2/3/5 问四种组合中，
  不仅答案恒为 `advance_right`，连 `p=0.764`、`conf=0.468` 都逐位相同——
  多问或少问不会扰动已问问题的结果。所以事件层可自由开关，不必重跑常驻层，
  也可以在慢环里"临时追加一问"而不必担心污染。

两层答案拼成一份 **policy 结构体**：常驻层每 0.6 s 刷新一次，事件层的结论一直保留到触发条件消失。

```python
policy = {
    "target": "advance_right",   # 来自 intent
    "risk": "cautious",          # 来自 risk
    "use_item": False,
    "take_pipe": False,
    "stuck_fix": "back_up_then_jump",
}
```

**policy 不是动作，是快环的配置。** 它改变的是快环里几个阈值：

| policy 字段 | 来源 | 对快环的影响 |
|---|---|---|
| `target` | 常驻 intent | 目标方向（+1 / -1 / 0）；决定"向右推进"还是"回头找出路" |
| `risk` | 常驻 risk | 敌人躲避触发距离：`rush` 2 tiles / `normal` 3 / `cautious` 5 / `defensive` 7 |
| `use_item` | 事件 use_item | 允许快环周期性按 B（武器/道具），默认关闭 |
| `take_pipe` | 事件 take_pipe | 允许快环在管道/门上按"下" |
| `stuck_fix` | 事件 stuck_fix | 看门狗触发时执行哪个脱困宏 |

置信度怎么用（这层不能省，因为 Laya 零样本在游戏画面上必然不准）：

| 情况 | 行为 |
|---|---|
| `intent` 的 P ≥ 0.55 | 直接采用，policy 生效 |
| 0.30 ≤ P < 0.55 | 采用，但 `risk` 强制降一档（保守化），并记录为待复核样本 |
| P < 0.30 连续 2 次 | 保持上一份 policy 不变，标记 `needs_review`，不打断游戏 |
| 五个问题全部低置信 | 降级到纯规则模式（快环的安全检查照常），等同"没有教练" |

**为什么不把所有问题合成一个 10 类 choice**：类别越多，判别式模型的概率越摊薄，
零样本下几乎必然退化成均匀分布。拆成独立问题后每个问题只有 2~5 个候选，
Laya 的"one forward pass, many questions"正好吃下这种结构，边际成本接近零。

### 3.5 L4 快环控制器：规则反射才是真正按键的那层

快环每 22 ms 跑一次，输入是结构化感知（不是文本），输出是 8 bit 按键。
它分三档优先级，**高优先级一命中就短路，低优先级不再执行**：

```
P100 安全反射   坑/敌人/子弹进入危险距离 → 立即跳或蹲
 P80 地形反射   撞墙、需要助跑、平台边缘 → 跳跃
 P50 战术规则   按 policy.target 推进，按 policy.risk 调躲避距离
 P10 探索       长时间无进展 → policy.stuck_fix 脱困宏
```

规则表的写法（只依赖感知范畴，不依赖具体游戏，这是跨游戏的前提）：

```python
RULES = [
    # (优先级, 条件, 动作宏, 说明)
    (100, "pit_ahead <= 2t and on_ground",              "jump_hold",     "坑在脚下，立刻跳"),
    ( 98, "enemy_within(risk_dist) and same_level and closing", "jump_over", "迎面敌人，跳过去"),
    ( 96, "projectile_within(2t)",                      "jump_or_duck",  "飞行道具"),
    ( 90, "enemy_above(2t) and falling",                "move_away",     "头顶落下的敌人，先离开"),
    ( 80, "wall_ahead <= 1t and on_ground",             "jump_hold",     "撞墙，跳过"),
    ( 70, "stuck_frames > 180",                         "policy.stuck_fix", "卡住，用教练给的脱困宏"),
    ( 10, "always",                                     "move(policy.target)", "否则按教练方向走"),
]
```

动作宏表（意图 → 帧精确按键序列，这部分初稿的思路是对的，保留）：

```
run_right      → {right:1} × 6 frames
jump_right     → {jump:1, right:1} × 4 frames, then {right:1} × 8 frames
                 （起跳后必须保持方向，否则落点不够——这是规律不是参数）
jump_hold      → {jump:1} × 4 frames（可变长，按住越久跳越高）
jump_over      → {jump:1, right:1} × 3 frames, then {right:1} × 6 frames
move_away      → {left:1} × 8 frames（相对当前朝向的反方向）
shoot_run      → {right:1, b:1}，B 键每 4 帧脉冲一次（连发需要松开再按）
pause_menu     → {start:1} × 2 frames，然后 30 帧内不再发 start（防连按）
```

四条工程规矩（都是踩坑后才有的）：

- **去抖**：同一方向连续 N 次决策不变则不重复写，避免高频抖动导致角色原地抽搐。
- **防连发**：`start`、`select` 这类切换键必须加冷却窗口，否则菜单被反复开关。
- **兜底看门狗**：连续 180 帧玩家坐标无变化 → 执行 `policy.stuck_fix`；再 180 帧仍无变化 → 回放快照。
- **安全阀**：任何单次按键持续时间不超过 30 帧，防止某个条件恒真让角色一直跳。

**P100~P80 这一档不需要训练，写出来就能用**，因为它的条件全是几何判定
（"坑在 2 tile 内且脚在地上"），跟游戏无关。这一层的存在是双环架构的兜底：
即使 Laya 完全不可用，快环也能让角色躲开大部分即时威胁——只是不会通关。

### 3.5.1 从 Laya 蒸馏快环（M5 的升级路径）

规则表能躲，但不能"打得好"。要打得好，需要把 Laya 的策略判断搬进快环。
做法是离线蒸馏，不影响在线链路：

1. **采样**：让 Laya 以 1.5 Hz 慢跑，同时记录 `(结构化感知向量, policy)` 对。
   一局 10 分钟约 400 条，够训一个很小的网。
2. **训练**：输入是感知向量（YOLO 框 → 固定长度张量，约 64 维），
   输出是 5 个 policy 字段的分类头。三层 MLP 或 4 层小 Transformer，1~5M 参数。
3. **部署**：ONNX 导出，int8 量化，CPU 单次推理 < 2 ms——比规则表只贵 1 ms。
4. **验证**：在同一批快照上，蒸馏网的 policy 与 Laya 的 policy 一致率 ≥ 85% 才算可用。

这一步做成了，Laya 就从"每秒一次的教练"变成"每 22 ms 一次的教练"，
而且延迟与状态长度无关。做不成也不影响系统运行——规则表那一档一直兜着。

### 3.5.2 用内核的 20 倍余量做 MPC 微规划（M2 增强）

内核 1210 fps 意味着：快环做完一次感知后，还能在"不推进真实游戏"的前提下
往前模拟几十帧。这让另一种不依赖训练的能力变得可行——**预案搜索**：

```
遇到规则表拿不准的局面（坑宽 3~4 tile、敌人在跳跃弧线上）
  1. dump_state() 存快照                         ~0.1 ms
  2. 对候选动作 [jump_hold, jump_right, run_right, wait] 各模拟 30 帧
       每候选 30 × 0.826 ms = 25 ms，四候选 100 ms
  3. 用感知结果给每条轨迹打分：
       死亡/受伤（玩家消失或闪烁）→ -100
       前进了 N 像素               → +N/16
       位置没变                    → -5
  4. load_state() 回滚，执行最高分动作
```

代价是 100 ms（6 帧游戏时间）——比"掉进坑里重开一关"便宜得多。
触发条件必须是"规则表确实不确定"，否则每帧都做会把快环拖到 10 Hz。

两个前提：

- **快照逐位复现——已验证**：冒险岛2（MMC3）120 帧、超级马里奥（NROM）180 帧，
  同一快照 + 同一串动作两次重放逐像素一致。M2b 扩到 10 个 ROM 即可收口。
- **死亡检测——未验证**：备选玩家 sprite 从画面消失（视觉）、玩家坐标连续 30 帧不变
  （几何）、画面全屏闪烁（视觉，多数 FC 游戏死亡闪屏）。三条都不完美，
  计划是两条同时成立才判死；M3 的 SMB smoke 已经暴露“掉坑后玩家消失”检测不到的问题。

这一层做出来后，"跨游戏"的说服力比纯规则表强很多：规则表要人写，
预案搜索只需要"什么算更糟"这个通用定义。

### 3.6 L5 调度：三线程 + 帧预算

```
线程 A（内核，60 Hz 硬实时）
  每帧     : kernel.step(held)              目标 0.5 ms
  每 2 帧  : 发布最新帧到共享内存            目标 0.3 ms

线程 B（快环，30 Hz）
  抓最新帧 → YOLO@320 → 结构化感知 → 快环控制器 → 写 latest_command
  预算: 19.3 + 1 + 2 ≈ 22 ms

线程 C（慢环，1.5 Hz）
  汇总最近 1 s 感知统计 → 状态文本 → Laya → 写 policy
  预算: 0.59 s（独占一个核，不碰 A/B）
```

延迟预算（全部本机实测，非估算）：

| 环节 | 实测 | 频率 |
|---|---|---|
| nes-py step + 抓帧 | ~0.5 ms | 60 Hz |
| YOLO11n @320 | 19.3 ms | 30 Hz（每 2 帧检测一次） |
| 结构化感知 + 编码 | ~1 ms | |
| 快环控制器（规则/蒸馏网） | < 2 ms | |
| **快环周期** | **~22 ms** | **45 Hz 上限，锁 30 Hz** |
| Laya 512 token int8 | 1133 ms | 0.8 Hz |
| **慢环周期** | **~0.6 s** | **1.7 Hz** |

快环 22 ms 意味着"敌人出现在画面里"到"按下跳跃"只隔 1.3 帧，
比人类 200 ms 的反应快一个数量级。慢环 0.6 s 对"这关往哪走、要不要冒险"
这类决策绰绰有余——人玩的时候这种判断也是几秒一次的。

线程安全：**内核线程绝不阻塞在锁上**。帧发布用 seqlock（写序号 + 读序号），
读线程发现序号撕裂就重读，最多 3 次后放弃这一帧。宁可少检测一帧，不能让内核等。

---

## 4. 三个必须讲清的技术细节

### 4.1 状态编码的真实长相

```
GOAL reach the flag at the right edge | LEVEL 1-1 | LIVES 3 | T 00:42
PLAYER small mario, on ground, facing right, speed fast
GROUND continuous ahead 3 tiles, then a gap 2 tiles wide
NEAR (by priority)
  pit      ahead 2, width 2, below        <-- critical
  goomba   ahead 1, level, approaching
  koopa    ahead 5, level, stationary
  coin     ahead 1, above 2
RECENT ran right x5, jumped (success)
DEATHS this level: 1
```

约 90 token，留了大量余量给复杂场景。写法上刻意用短句而不是 `key=value`：
编码器在自然短语上的表示质量明显好于裸键值对，这一点在 BERT 类模型上很稳定。

### 4.2 YOLO 在这类画面上的正确用法

**问题**：FC 分辨率 256×240，实体 8~16 px。直接送 YOLO，目标在 640 输入下的特征图上只有
1~2 px，检测头回归不出来。这不是训练数据不够的问题，是尺度问题。

**三个对策（按实测修正）**：

1. **不做运行时 4× 上采样**（旧稿已作废）：256×240 直接送 `imgsz=320`，已是 1.25×；
   4× 再 resize 到 640 会到 **52.7 ms**，破坏 30 Hz 快环预算。小目标靠训练期 mosaic /
   尺度增强，不靠推理期插值。召回仍不够就加 tile 网格/分割头，而不是放大输入。
2. **类别少而稳**（必做）：只留 6 类——`player` / `enemy_walker` / `enemy_flyer` /
   `projectile` / `hazard` / `item`。不要按游戏分"马里奥/坦克/魂斗罗的敌人"，
   跨游戏类别一多，样本被摊薄，哪类都学不好。
3. **补一个 tile 网格头**（**不是选做**）：FC 画面本质是 32×30 的 8px tile 网格。
   P100/P80 规则需要 `pit_ahead` / `on_ground` / `wall_ahead`，检测框天然表达不了；
   OAM 也只能标 sprite，标不了坑。当前基线用底部条带 + 天空色做几何估计，M2b 要把它
   升级成真正的 tile/分割头。

**自动标注流水线（这是能规模化的唯一路径）**：

```
nes-py 跑脚本 agent（向右 + 遇障碍跳 + 遇敌跳/射）
        │
        ├─ 每帧读 $0200-$02FF 的 OAM 影子表 → 64 个 sprite 的 (y, tile, x)
        │     └─ bbox = (x, y, 8, 8)，相邻 sprite 聚成 16×16 / 16×32 实体
        │
        ├─ 帧差通道（无 RAM 依赖的兜底）：
        │     背景以恒定速度滚动 → 全局位移估计 → 残差连通域 = 前景实体
        │
        └─ 输出 YOLO txt 标注 + 可视化抽检图
```

**tile 号不是跨游戏语义**：CHR bank 切换后同一个 tile ID 可能是不同图形，
按 tile 号硬聚类会把标签弄脏。实际做法是按游戏/关卡建 `tile→class` 映射，
或用 sprite 像素聚类；`hazard`（坑）来自背景，OAM 标不出来，必须由 tile 网格/
分割通道补。因此“零人工标注”只在 sprite 框这一层成立，语义映射仍需要每游戏
一次性的小表。OAM 布局也不是所有游戏都在 `$0200`，接入前要先做 64 sprite
合理性校验（数量、坐标范围、与帧差的相关性）。

### 4.3 Laya 的边界：它不擅长什么

必须提前认账，否则会在 M3 卡死。前两条是本机实测出来的，后四条是结构性的：

- **延迟由问题数决定，也由 state 长度决定**。每多一个问题 +265 ms（每个问题都要把 state
  重编码一遍），state 每多一个字符约 +1.4 ms。两个都省着用：常驻 2 问、state 控制在 200 字符量级。
- **信息塞满反而更差**。同一个局面，202 字符的精简 state 给出 p=0.848，
  417 字符的完整 state 只有 p=0.328。多出来的"coin above / koopa 5t / DEATHS 1"
  没有帮助，反而稀释了判断。**编码器的目标不是"塞满 512 token"，是"只留当前威胁和下一步"。**
- **数值推理弱**：`dx=+40, dy=+8` 这种输入它理解不了，所以 3.3 节强调离散化。
- **多步规划弱**：它是 System 1，一次前向一个判断。**不要让它做"先去拿蘑菇再打 boss"**。
  长程目标由 L5 的 1.5 Hz 复盘给出，作为 state 第一行注入，Laya 只负责"这一瞬间怎么动"。
- **上下文 512 token**：state 超了就截断，且截断是静默的。编码器必须在拼装时断言 token 数，
  超预算时按优先级丢实体，而不是让模型自己截。
- **零样本拉不住**：M3 的验收只能定"存活 30 秒"，达标必须走 M4 微调。

---

## 5. 数据闭环

```
              ┌──────────────────────────────────────────┐
              │ 阶段 A：脚本教师（无需训练）              │
              │ 通用启发式 agent 跑 20 款游戏 × 30 分钟   │
              │ 产出：帧 + OAM 标注 + 动作轨迹 + 死亡点   │
              └───────────────┬──────────────────────────┘
                              │
        ┌─────────────────────┴─────────────────────┐
        ▼                                           ▼
┌───────────────────┐                     ┌────────────────────┐
│ YOLO 训练集        │                     │ Laya 决策数据集     │
│ 帧 → bbox（自动）  │                     │ state 文本 → 动作   │
│ 6 类，约 20 万张   │                     │ 正样本：存活轨迹    │
│                   │                     │ 负样本：致死前 30 帧│
└─────────┬─────────┘                     └──────────┬─────────┘
          │                                          │
          ▼                                          ▼
┌───────────────────┐                     ┌────────────────────┐
│ YOLO11n 微调        │                     │ Laya 微调（RLCD）   │
│ mAP@0.5 ≥ 0.85    │                     │ 决策准确率 ≥ 0.70   │
└─────────┬─────────┘                     └──────────┬─────────┘
          └──────────────┬───────────────────────────┘
                         ▼
            在线自博弈 → 新轨迹 → 回流（每轮 +5% 通关率预期）
```

负样本的构造是这套闭环的关键：**死亡不是随机事件**。取每次死亡前 30 帧的 state
作为"应该做别的动作"的样本，比随机采样高效一个数量级。这也是 Laya 的 RLCD 训练目标
（对严格适当评分规则做强化）能对齐的地方——它要求模型输出诚实的概率，
正好对应"这个动作把握有多大"。

---

## 6. 目录结构

```
fc-autoplayer/
├── .venv/                    # py3.12 + torch 2.14：感知与推理（ultralytics / laya）
├── .venv314/                 # py3.14 + nes-py 9.0.1：内核，独立子进程用它启动
├── configs/
│   └── games.toml            # 每游戏启动序列、玩家锚点、进度指标（TOML，零依赖）
├── src/fca/
│   ├── contracts.py          # 跨层契约：PerceptionFrame/ActionCommand/Policy/GameProfile
│   ├── accel.py              # OpenVINO/torch 后端探测（GPU/NPU/CPU）
│   ├── config.py             # GameProfile 加载
│   ├── play.py               # 真实闭环 smoke（内核→感知→规则→按键）
│   ├── kernel/               # L0：worker 子进程 + client + 共享内存（已实现）
│   ├── perceive/             # L1：OAM/帧差基线 + YOLO OpenVINO（已实现）
│   ├── encode/               # L2：state schema、token 预算断言、实体排序
│   ├── decide/rules.py       # L4：规则快环（已实现）
│   ├── decide/laya_client.py # L3：Laya 2 问客户端（已实现）
│   ├── decide/policy.py      # 仲裁 + PolicyStore（已实现）
│   ├── decide/slow_loop.py   # 慢环线程，non-blocking submit（已实现）
│   ├── act/                  # 按键位表、宏状态机（已实现）
│   ├── loop.py               # L5：完整双环调度（已实现）
│   └── eval/                 # 指标、回放、抽检可视化（未开始）
├── data/
│   ├── roms -> ~/Documents/FC游戏/roms
│   ├── roms_fixed/           # iNES 1.0 header 修好的 ROM（不改原件）
│   ├── rom_survey_9x.json    # 原始普查：209/279
│   ├── rom_survey_fixed.json # 修 header 后普查：211/279
│   ├── yolo/{images,labels,dataset.yaml}   # SMB 自动标注已生成（gitignore）
│   └── laya/{train.jsonl,val.jsonl}        # 未开始（M4）
├── models/{yolo11n.pt,yolo11n_openvino_model/,fc_smb1.pt,fc_smb1_openvino_model/,laya/}
├── tests/                    # 契约/动作/内核/感知/规则/加速/慢环测试
├── scripts/                  # probe_*.py、survey_roms.py、fix_rom_header.py、
│                             # collect_smb_dataset.py、train_yolo_smb.py
├── runs/                     # 每局录像、日志、指标
└── docs/system-design.md
```

---

## 7. 里程碑与验收

每个里程碑的验收标准都可机器判定，不达标不进下一步。

| 阶段 | 内容 | 验收标准 | 状态 |
|---|---|---|---|
| **M1 内核** | nes-py 9.0.1、mapper 普查、快照确定性 | 211/279 可跑；重放 120/180 帧逐像素一致；`step()` ≤ 1 ms（**实测 0.70~0.82 ms**） | ✅ 完成 |
| **M2a 感知基线** | contracts + OAM/几何 + OpenVINO GPU 封装 | SMB 1-1 启动/移动；快环 30 Hz；COCO 实测 0 框 | ✅ 完成 |
| **M2b YOLO** | 自动标注 + 单游戏训练 + MPC 预案搜索 | 人工留出集 mAP@0.5 ≥ 0.85；enemy/projectile recall ≥ 0.9；`hazard` 由 tile/背景补标 | 🟡 1200 帧/4 类：all 0.663、block 0.838、enemy 0.668、item 0；未达 0.85 |
| **M3 双环冒烟** | 快环规则反射 + 慢环 Laya 教练 + 仲裁 + 动作宏 | 单游戏连续存活 ≥ 30 s **且推进 ≥ 1/4 关**；快环 p99 ≤ 30 ms；log 能导出完整链 | 🟡 world x 899、p99 27.5 ms；deaths=2，未正式判定 1/4；MPC opt-in |
| **M4 微调** | 教师数据 → Laya 微调 → 闭环 | 首关通过率 ≥ 30%（50 局，带 CI）；平均单局存活 ≥ 90 s；对比 rules-only | ❌ 未开始 |
| **M5 泛化** | 扩到 10 款游戏 + 蒸馏快环 + ONNX int8 | 10 款里 ≥ 6 款进度显著高于随机基线；蒸馏一致率 ≥ 85%；快环 p99 ≤ 50 ms | ❌ 未开始 |

M1 已收口：`data/rom_survey_9x.json` 原始 209/279 runnable；修完 2 个 iNES 1.0 header 后
`data/rom_survey_fixed.json` 实测 **211/279**。快照重放已在冒险岛2（MMC3）120 帧、
超级马里奥（NROM）180 帧验证逐像素一致，MPC/复盘的前提成立。

M2a 基线已完成：`contracts.py`、OAM/底部几何感知、OpenVINO GPU YOLO 封装、规则快环、
`play.py` 闭环都能跑。**M3 仍未达标，但 world x 口径修正后进度大幅前进**：
SMB `$03AD` 是屏幕 x，必须加 `$071C` 相机滚动才是 world x；旧 smoke 的 `x≈112`
是镜头锁定，不是卡住。修正后，900 快环帧（30 s）组合路径：

| 模式 | max world x | p50 / p99 | deaths | 备注 |
|---|---:|---|---:|---|
| Laya + 规则（默认） | **899** | 10.7 / **27.5 ms** | 2 | 53 次 policy 更新 |
| 规则-only | 899 | 11.8 / **14.9 ms** | 1 | 无慢环 |
| Laya + MPC | 701 | 14.9 / 109.0 ms | 2 | 21 次 probe / 7 次成功 |

默认配置已改为 **Laya + 规则、MPC 关闭**；MPC 改为 opt-in。当前 SMB 配置下
MPC 反而降低进度、抬高 p99。world x=899 比修复前大幅前进；按 1-1 约 3.4k px
估算约 26%，但代码还没有 goal/关卡长度判定，不能正式判 1/4。
deaths=1~2，连续存活 30 s 仍未稳定达标。

实时窗口另用 **ActionLoop 单问动作**：Laya 只看 YOLO/OAM 转成的 state，回答
`run_right / run_up_jump / jump_now / jump / back / wait / shoot`，约 3 Hz
（实测 267~550 ms）；快环 30 Hz 读取后立即按键。P100 坑/墙和踩敌/闪避反射仍
高于 Laya 动作，避免 0.3 s 旧决策导致死亡。

新增 **预留距离 + 助跑跳**：`GroundEstimator` 输出 `pit_distance_t` / `wall_distance_t`，
Laya state 写成 `GROUND gap ... starts Nt ahead`；接近坑/墙时慢环追加 `jump_plan`
（run_up_jump / jump_now / back_up / wait）。规则层在距离 >2 tile 时保持 B 助跑，
≤2 tile 才起跳；Laya 置信不足时 `auto` 走同一套确定性逻辑。

另有一命求解器 `src/fca/solver.py`：内核 `plan` 逐帧执行、`probe` 前瞻 24/40 帧跳跃，
只接受“生命不减且 world x 最大”的计划。实测 300 帧一命推进到 **world x=1560**，
真实生命仍为 2；第二个水管/坑前所有候选都会掉命，求解器拒绝执行并停止。
因此一命通关仍未达成，卡点不是候选数量，而是缺少关卡地图/路线。

M2b 已开始：`scripts/collect_smb_dataset.py` 自动标注了 1200 帧，4 类
（player / enemy_walker / question_block / item），`scripts/train_yolo_smb.py`
训练 4 epochs：

| class | mAP50 | 说明 |
|---|---:|---|
| player | 0.591 | — |
| enemy_walker | 0.668 | — |
| question_block | **0.838** | 窗口实测 0.97 |
| item | 0.0 | 1 个 val 实例，样本不足 |
| all | **0.663** | mAP50-95=0.524 |

**RGB/BGR 修复**：训练图是 BGR，推理输入是内核 RGB；之前通道反了，YOLO 全漏。
`YoloDetector.predict` 现在先反转通道，问号箱/玩家恢复检测。item 类仍不可用，
窗口中的道具框来自 OAM 红帽/米色底启发式。M2b 的 0.85 验收未过，需要扩数据。
权重在 `models/fc_smb4.pt` / `models/fc_smb4_openvino_model/`（gitignore）。

M4 之后才是"能不能打过去"。M5 的蒸馏是把 Laya 的判断力搬进快环，做不成也不影响系统运行。

---

## 8. 风险清单

| 风险 | 影响 | 对策 |
|---|---|---|
| **Laya 慢到 1.84 s/次（5 问）** | 若误放进快环，按键延迟 60+ 帧，必死 | 双环架构：Laya 只在 1.5 Hz 慢环（常驻 2 问）出战术参数，按键由规则反射出（3.5） |
| Laya 零样本几乎不会玩 | M3 指标定得太高会卡住 | M3 只验存活时长，不验通关；把期望放在 M4 |
| YOLO 对 8px 敌人漏检 | **实测 COCO 权重在 SMB 帧上 0 个框**；决策层拿不到敌人 | M2b 自建 sprite 数据集；输入仍用 320（2.93 ms on Arc GPU）；配 mosaic/尺度增强，仍漏检则回落 OAM/帧差通道 |
| 512 token 截断静默 | 复杂场景信息丢失且无法察觉 | 编码时硬断言 token 数，超预算按优先级丢实体并打日志 |
| CPU 推理抖动 | 决策间隔不均，动作错拍 | 内核与决策线程分离 + 宏按帧计数消耗；Laya 用 ONNX int8 |
| `dump_state` 不逐位复现 | MPC（3.5.2）与复盘全部作废 | **已在 2 个 ROM 验证**（冒险岛2 120 帧 / 马里奥 180 帧）；M2b 扩到 10 个 ROM，不一致才砍 MPC |
| ROM mapper 不支持 | 67/279 直接跑不了；另 1 个 PAL | 已普查；修 2 个 iNES 1.0 header 后 211/279，冷门 mapper/PAL 不进 M1~M5 |
| **NPU 当前不可用** | OpenVINO 只列 CPU/GPU；`/dev/accel/accel0` 在 render 组且缺 `libze_intel_npu` | 先用 Arc iGPU（YOLO 2.93 ms）；用户加 render 组 + 装驱动后 `FCA_YOLO_DEVICE=intel:npu` |
| **YOLO 数据不足** | 4 类：all 0.663、block 0.838、item 0；跨关卡不可靠 | 扩多关卡/多游戏；item 专门补撞箱帧；当前权重只用于 SMB 1-1 |
| **规则快环未达标** | 900 帧 world x=899，但 deaths=2；连续存活不稳 | 用 tile/关卡地图补坑/终点判定；MPC 默认关闭，异步化后再评估 |
| Laya 权重下载断流 | hf-mirror 到 610/808 MB 断流，ModelScope 仅 367 B/s | 断点续传重试；架构结论已由 BERT-large 代理定下，权重到位后只替换数字 |
| 过拟合单游戏 | M5 全军覆没 | 训练集按游戏切分，验证集必须含未见游戏 |

---

## 9. 与"更简单方案"的对比

诚实地说，如果你只想让 AI 玩**一款**游戏且要效果，那不该用这套：

| 方案 | 跨游戏 | 效果上限 | 工程量 | 可解释 |
|---|---|---|---|---|
| 逐游戏 RAM 脚本 | 差 | 高（人写死） | 每游戏 1~3 天 | 高 |
| 端到端 PPO | 差 | 高（单游戏） | 每游戏数小时训练 | 低 |
| **YOLO + Laya（本方案）** | **中** | **中** | **一次投入，多游戏复用** | **高** |
| 纯 VLM 打游戏 | 好 | 低（延迟高、动作粗糙） | 低 | 中 |

本方案赌的是"通用感知 + 通用决策"能跨游戏复用，代价是效果上限不如定制方案。
这个赌注在 M5 才见分晓。

---

## 附录 A：本机实测记录（2026-10-24，ThinkBook X G2）

### A.1 ROM 库结构

`~/Documents/FC游戏/roms` 下 279 个 `.nes`：262 个来自"262合一"合集，17 个是独立 homebrew。
全部有合法 iNES 头。7 个 header 的 byte 11~15 非零，但其中 **4 个是 NES 2.0**
（byte 12~15 是 TV system / mapper 等扩展字段，不是填充），只有 2 个是 iNES 1.0 的坏填充；
另外 1 个 NES 2.0 的 `Super Tilt Bro.nes` 是 PAL，byte 12 不能清零——清零会把 PAL
伪装成 NTSC，虽然能跑但时序/颜色是错的。

mapper 分布（决定"能跑多少"，不是"有多少游戏"）：

| mapper | 名称 | 数量 | 占比 | nes-py 8.2.1 | nes-py 9.x |
|---|---|---|---|---|---|
| 4 | MMC3 | 95 | 34% | 不支持 | 支持 |
| 0 | NROM | 44 | 16% | 支持 | 支持 |
| 1 | MMC1 | 28 | 10% | 支持 | 支持 |
| 3 | CNROM | 23 | 8% | 支持 | 支持 |
| 2 | UxROM | 21 | 8% | 支持 | 支持 |
| 74/245/241/15/112/… | 合卡与改版专用 | 68 | 24% | 不支持 | 多数不支持 |

**结论（已实测，不是估算）：8.2.1 只能跑 113/279（40%），9.0.1 原始跑通 209/279（75%）。**
70 个跑不了的当中，67 个是冷门 mapper（74/245/241/15/112 等，盗版合卡与汉化改版专用），
2 个是 iNES 1.0 header 尾部非零（已用 `scripts/fix_rom_header.py` 清零并复测），1 个是 PAL 制式。
修 header 后用 `data/rom_survey_fixed.json` 复测：**211/279（76%）**，68 个失败 =
67 个不支持 mapper + 1 个 PAL。脚本会跳过 NES 2.0，避免把 PAL 的扩展字段清掉。
剩下 67 个要跑只能挂 Mesen 做纯视觉输入（放弃 RAM 直读与快照），不建议纳入 M1~M5 范围。

### A.2 nes-py 8.2.1 的三个硬伤

1. **numpy 2 全线拒绝**：`_rom.py` 里 `16 * self.header[4]` 中 `header[4]` 是 `np.uint8`，
   NEP 50 下结果仍是 uint8，1024 溢出直接抛 `OverflowError`。修法是把三处算术改成
   `int(self.header[4])`（`prg_rom_size` / `chr_rom_size` / `prg_ram_size`）。
   patch 完才能到 113，patch 前是 0。
2. **mapper 4 缺失**：33% 的库直接判死。这是必须上 9.x 的决定性理由。
3. **SIGSEGV**：构造成功的 ROM 里仍有若干在 `reset()`/`step()` 时把进程打成段错误
   （实测退出码 139）。所以 ROM 普查必须一 ROM 一子进程 + 超时，
   `scripts/survey_roms.py` 已按这个前提写。

### A.2.1 升到 9.0.1 后的四个 API 变化（实测踩坑）

从 8.2.1 迁到 9.0.1，代码要改的不止版本号：

1. **动作空间**：8.x 是 `MultiBinary(8)`（传 `np.zeros(8, np.uint8)`），9.x 是 `Discrete(256)`
   （8 bit 全组合整数）。硬编码 8 维数组会 `TypeError: only 0-dimensional arrays can be converted`。
   写法改成 `env.action_space.sample()` 或自己按位构造整数。
2. **快照改名**：8.x 的 `snapshot()`/`restore()` 在 9.x 里不存在，换成 `dump_state()`/`load_state()`。
   这两句决定了 MPC 微规划（3.5.2）能不能做。
3. **RAM 读取签名**：`ram_values(specs)` 必须传地址序列，无参调用直接 TypeError。
   传 `range(0x200, 0x300)` 可读 OAM 影子页，实测 64 个 sprite 全有值。
4. **header 校验变严**：尾部保留字节非零会抛 `ValueError: ROM header zero fill bytes are not zero`，
   8.x 不校验。本机命中 2 例。

### A.3 环境可用性

| 组件 | 状态 | 备注 |
|---|---|---|
| Python 3.14 + nes-py 9.0.1（`.venv314`） | **可用** | 主力内核环境；`uv venv --python 3.14` 创建（3.13 下载 33 MB 后断流，改 3.14 成功） |
| Python 3.12.9 + torch 2.14.1（`.venv`） | 可用 | 感知/推理环境；需 `LD_LIBRARY_PATH` 指向 `nvidia/cu13/lib`，否则 `libnvrtc.so.13` 找不到 |
| ultralytics 8.4.187 | 可用 | 装它会强升 torch 2.13→2.14.1，且报 `flashinfer-python` 缺 `nvidia-cudnn-frontend`——不影响 CPU |
| laya 0.4.14 | **可用** | 权重 808 MB 已从 `hf-mirror.com` 下载完；ModelScope 实测 367 B/s 不可用；直连 HF 不通 |
| 无 NVIDIA GPU | 确认 | `torch.cuda.is_available()==False`、`torch.xpu` 也不可用，全部推理在 16 核 CPU 上 |

### A.4 推理与内核延迟实测

| 项 | 输入/条件 | 耗时 | 折算 |
|---|---|---|---|
| NES 内核 `step()` | MMC3 ROM | **0.826 ms** | 1210 fps，60 Hz 的 20 倍余量 |
| YOLO11n | imgsz 256，8 线程 | 12.7 ms | 78 Hz |
| YOLO11n | imgsz 320 | 19.3 ms | 51 Hz |
| YOLO11n | imgsz 416 | 31.5 ms | 31 Hz |
| YOLO11n | imgsz 640 | 52.7 ms | 19 Hz |
| **Laya（真实权重，5 问）** | 417 字符 state | 1840 ms | 0.54 Hz |
| **Laya（真实权重，2 问）** | 250 字符 state | **593 ms** | **1.7 Hz** |
| Laya 首次加载 | ModernBERT-large 421 M | 14929 ms | 一次性，之后常驻 |
| BERT-large 代理 int8 | 512 token（scaling 参考） | 1133 ms | 0.88 Hz |
| BERT-large 代理 fp32 | 512 token（scaling 参考） | 1802 ms | 0.55 Hz |

三条推论：

1. **YOLO 不是瓶颈**（320 输入 19.3 ms），每两帧检测一次，快环稳在 30 Hz。
2. **Laya 的延迟主要由问题数决定**：5 问 1840 ms、2 问 593 ms、1 问 333 ms，
   每问约 +265 ms。常驻只留 2 问 → 慢环 1.7 Hz。原稿假设的 8 Hz 差 5 倍，
   这是全部实测里对架构影响最大的一条。
3. **内核有 20 倍余量**，60 Hz 实时只用了 5%，剩下的给 MPC 预案搜索（3.5.2）。

### A.4.2 加速实测（2026-10-25，Arc iGPU）

同一张 SMB 240×256 帧，YOLO11n `imgsz=320`，20 次，Ultralytics OpenVINO 后端：

| 路径 | 中位 | p90 | 说明 |
|---|---:|---:|---|
| OpenVINO **GPU**（Arc，COCO） | **2.93 ms** | 11.68 ms | `device="intel:gpu"`，默认路径 |
| OpenVINO **GPU**（Arc，SMB 4 类） | **7.10 ms** | 13.26 ms | `models/fc_smb4_openvino_model` |
| OpenVINO CPU | 13.01 ms | 20.08 ms | GPU 不可用时回退 |
| PyTorch CPU | 8.45 ms | 9.23 ms | 旧路径 |

COCO 权重在这张 SMB 帧上 **0 个框**——2.93 ms 只证明后端可用，不证明 FC 检测有效；
FC sprite 权重必须走 M2b。

NPU：`/dev/accel/accel0` 存在、内核 `intel_vpu` 已加载，但缺 `libze_intel_npu` 且当前
用户不在 `render` 组，OpenVINO 只列出 `CPU`、`GPU`。驱动/权限修好后：

```bash
export FCA_YOLO_DEVICE=intel:npu
```

Laya 仍是 CPU：当前 `.venv` 的 torch 是 CUDA 构建，`torch.xpu` 不可用；`fca.accel`
会在 `xpu`/`cuda` 可用时自动切过去。

### A.4.1 Laya 零样本输出的实测（直接决定 M3 的期望值）

输入 417 字符的马里奥局面，`laya.load("convaiinnovations/laya").predict(state, QUESTIONS)` 的回答：

```
intent  : advance_right 0.328 | hold_position 0.210 | advance_left 0.191
          explore_vertical 0.177 | retreat 0.094
risk    : normal 0.347 | rush 0.288 | defensive 0.228 | cautious 0.137
use_item: 不用 0.912
校准后 confidence: 0.044        answer_confidence（max prob）: 0.328
```

**指标再确认（2026-10-25）**：同一 202 字符 state 的 `answer_confidence` 是 0.848，
校准 `confidence` 是 **0.611**；旧 `encode()` 的 221 字符输出只有 `p_max≈0.50 / conf≈0.15`；
417 字符仍是 0.328 / 0.044。因此 0.848 只能称为 max prob，不能写成“编码器置信度”。
Laya 对 state 措辞很敏感：把 `pit/goomba` 换成 `hazard/walker`，p_max 到 0.953、conf 0.842；
把 header 改成旧编码器风格，p_max 掉到 0.457。

新的 `encode(style="laya")` 已对齐到 **205 字符、p_max=0.953 / conf=0.842**：
`GOAL/PLAYER/GROUND/NEAR` 自然短语，只留 2 个实体，2t 内坑排第一，不带 `DEATHS`。
同一局面加第 3 个实体或 `DEATHS 1` 会把 p_max 拉回 0.68~0.71，所以这两项不进 Laya state。

三件事必须记下来：

- **模型对马里奥这个域基本没把握**。最高项 0.328 离均匀分布（0.2）只差一点，
  `confidence` 0.044 是模型自己承认"我不知道"。所以 M3 只能验"存活 30 秒"，
  不能验"打得好"——这比设计稿里预想的零样本能力还要弱。
- **`confidence` 是最有用的信号**。它和 max prob 差 7 倍，说明校准在起作用。
  仲裁层应该用 `confidence < 0.1` 作为"忽略 Laya、走规则表"的开关，
  而不是看 max prob 谁大。
- **唯一有明确倾向的是"否"判定**（use_item 0.912 不用）。二元判断比多项选择可靠，
  所以问题集里 `use_item`/`take_pipe` 这类 noul 问题保留，多项 choice 要少而精。

配置里的一个坑：`rl_agent_config.json` 的 `temperature_by_options` 中 `choice:11+`
只有 0.1（训练时没有 11 项以上的样本），该档 confidence 未校准。**问题选项数必须
控制在 3~10 个**；5 个选项落在 `choice:3-5` 档（温度 1.76，已校准），是安全区。
本方案的问题集最多 5 项，避开了这个坑。

训练规模参考：7313 updates / 1.96 小时 / 1 epoch（`fine_tuned_from_checkpoint: true`），
说明它是在 ModernBERT-large 上做的轻量微调，不是从零训练——这也解释了为什么它通用性尚可、
但特定域信心不足。
