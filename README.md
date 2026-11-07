# FC 自动玩家（fc-autoplayer）

本地、离线、跨游戏的 FC（NES）自动玩家。链路：**感知看画面 → 编码成文本状态 → Laya 出战术决策 → 规则快环按 60 Hz 执行按键**。

目标不是给某个游戏写脚本，而是尽量覆盖本机 ROM 库里的全部游戏。
设计文档：[`docs/system-design.md`](docs/system-design.md)。

---

## 现状（2026-10，代码优先）

| 部分 | 状态 |
|---|---|
| 系统设计 / 实测标定 | ✅ 完成 |
| ROM 可运行性普查 | ✅ **211/279 可跑**（修完 2 个 iNES 1.0 header） |
| 共享契约 `contracts.py` | ✅ `PerceptionFrame` / `ActionCommand` / `Policy` / `GameProfile` |
| 内核 `kernel/` | ✅ `.venv314` 子进程 + 共享内存 + Unix socket；SMB 重放 120 帧逐像素一致 |
| 动作层 `act/` | ✅ NES 位表、宏状态机、单测 |
| 感知 `perceive/` | 🟡 OAM + 10 类 YOLO；mAP50=0.535，ground/block/pit 可用，pipe/item/goal/koopa 样本不足 |
| 快环 `decide/rules.py` | 🟡 能跑，能推进/躲坑/脱困；M3 存活验收尚未达标 |
| 编码器 `encode/state.py` | ✅ `compact` + `laya` 两种格式；laya 205 字符实测 `p_max=0.953 / conf=0.842` |
| Laya 慢环 | 🟡 `ActionLoop` 单问 `action` 约 3 Hz，快环 30 Hz 立即执行；坑/墙时 `jump_plan`，规则预留 2 tile 助跑 |
| 端到端 1-1 | 🟡 双环 900 帧 world x=899、p99 27.5 ms；deaths=2，未正式判定 1/4 |
| 一命求解器 `solver.py` | 🟡 前瞻搜索到 world x=1556、生命未减；probe/plan 绑定后仍为 `no progress`，未通关 |

真实代码已不止一个模块：`src/fca/{contracts,accel,config,play,loop}.py` + `kernel/` + `act/` + `perceive/` + `decide/`。

### 三个关键假设的最新状态

1. **YOLO 认不认 FC sprite** — 实测 COCO 权重在 SMB 画面上 **0 个框**；必须走 M2b 自建 sprite 数据集。
2. **`dump_state` / `load_state` 是否逐位复现** — ✅ 已在冒险岛2（MMC3）120 帧、超级马里奥（NROM）180 帧验证逐像素一致。
3. **规则快环能不能让画面动起来** — ✅ 能；❌ 还不能稳定过 1-1。规则层是兜底，不是通关方案。

---

## YOLO 数据集与短训练

`scripts/collect_smb_dataset.py` 从 SMB 1-1 自动标注了 **300 帧**
（240 train / 60 val），当前 10 类：

```text
player, enemy_walker, question_block, item, pipe,
pit, ground, goal, coin, enemy_koopa
```

`scripts/train_yolo_smb.py` 训练 3 epochs（CPU）后，
整体 precision 0.865、recall 0.469、mAP50 **0.535**、mAP50-95 0.339。

| 类别 | mAP50-95 | 状态 |
|---|---:|---|
| ground | 0.793 | 可用 |
| question_block | 0.700 | 可用 |
| pit | 0.521 | 可用 |
| enemy_walker | 0.317 | 偏弱 |
| coin | 0.202 | 伪标噪声，需重训 |
| player | 0.177 | 偏弱 |
| pipe | 0 | 仅 14 个训练标签 |
| item | 0 | 仅 4 个标签 |
| goal | — | 无验证标签 |
| enemy_koopa | — | 无验证标签 |

**关键修复：RGB/BGR**。训练图由 `cv2.imwrite` 写成 BGR；推理时内核给的是 RGB。
`YoloDetector.predict` 现在先做 RGB→BGR，问号箱/玩家立即恢复检测。

结论：10 类闭环是实验性的；ground/block/pit 可用，pipe/item/goal/koopa
仍然不能算可用。验证集按相邻帧每 5 张切分，指标偏乐观，后续需按局/关卡区域划分。

权重：`models/fc_smb11.pt`、`models/fc_smb11_openvino_model/`（均 gitignore）。

## 加速：Arc iGPU 已用上，NPU 暂不可用

本机：Intel Core Ultra 9 285H / Arc iGPU（`/dev/dri/renderD128`）/ Meteor Lake NPU（`/dev/accel/accel0`）。

| 路径 | 延迟（SMB 240×256 帧，imgsz=320） | 说明 |
|---|---:|---|
| YOLO11n OpenVINO **GPU**（COCO） | **2.93 ms** 中位 / 11.68 ms p90 | 默认路径 |
| YOLO11n OpenVINO **GPU**（SMB 10 类） | **7.10 ms** 中位 / 13.26 ms p90 | `models/fc_smb11_openvino_model`，`--yolo` |
| YOLO11n OpenVINO CPU | 13.01 ms 中位 | 回退 |
| YOLO11n PyTorch CPU | 8.45 ms 中位 | 旧路径 |

NPU 当前不可用：`/dev/accel/accel0` 属于 `render` 组且缺少 `libze_intel_npu`，当前用户无权限；OpenVINO 只列出 `CPU`、`GPU`。代码已保留 `intel:npu` 设备串，等驱动/权限就绪后：

```bash
export FCA_YOLO_DEVICE=intel:npu
```

Laya 是 PyTorch 自定义模型，当前 `.venv` 的 torch 是 CUDA 构建、`torch.xpu` 不可用，所以 Laya 仍走 CPU；`fca.accel` 会优先选择 `xpu`/`cuda`，没有则回退 `cpu`。

探测：

```bash
.venv/bin/python -m fca.accel
```

---

## 架构：双环

Laya 实测一次前向 0.3~1.8 秒，管不了逐帧按键。所以拆成快慢两环——Laya 出「打法」，规则层出「按键」。

```
   ┌──────────── 慢环 ~1.5 Hz（Laya，常驻 2 问 ≈ 0.55 s）────────────┐
   │   文本 state ──► laya.predict(state, CORE) ──► policy            │
   └───────────────────────────┬──────────────────────────────────────┘
                               │ target / risk / 事件开关
   ┌───────────────────────────▼──────────────────────────────────────┐
   │  快环 30 Hz：P100 安全 → P90 地形 → P80 脱困 → P50 推进           │
   └───────────────────────────┬──────────────────────────────────────┘
                               │ 8 bit 按键 + ttl
   ┌───────────────────────────▼──────────────────────────────────────┐
   │  内核 60 Hz：nes-py 9.0.1 子进程（step 0.7~0.8 ms）               │
   └──────────────────────────────────────────────────────────────────┘
```

---

## 实测数字

| 环节 | 实测 | 说明 |
|---|---|---|
| nes-py `step()` | **0.70~0.82 ms** | 60 Hz 只用 5% 左右 CPU |
| YOLO11n OpenVINO GPU（COCO） | **2.93 ms** | imgsz=320，Arc iGPU |
| YOLO11n OpenVINO GPU（SMB 2 类） | **4.22 ms** | `models/fc_smb1_openvino_model` |
| Laya（2 问，CPU） | **0.52~0.58 s** | 常驻档 |
| Laya（5 问，CPU） | 1.39~1.84 s | 初稿配置，已废弃 |
| SMB 启动到 1-1 | **~273 帧 / 4.7 s** | 等待 90 + Start 3 + 关卡介绍 180 |
| 内核重放 | 120/180 帧逐像素一致 | 冒险岛2 / 马里奥 |
| **Laya + 规则（默认，900 帧）** | **p50 10.7 ms / p99 27.5 ms** | max world x=899，deaths=2，53 次 policy 更新 |
| **规则-only（900 帧）** | **p50 11.8 ms / p99 14.9 ms** | max world x=899，deaths=1 |
| **Laya + MPC（900 帧）** | **p50 14.9 ms / p99 109.0 ms** | max world x=701；21 次 probe / 7 次成功；deaths=2 |
| **一命求解器（probe/plan）** | 每步约 2~4 s | world x=**1560**，真实生命仍为 2；第二个水管/坑前无安全计划 |

**进度口径**：SMB `$03AD` 是屏幕 x，`$071C` 是相机滚动；world x = `$03AD + $071C`。
旧 smoke 看到的 `x≈112` 是镜头锁定，不是卡住；修正后 world x 才能反映真实推进。

**指标纠正**：`0.848` 是 `answer_confidence`（max prob），同一 202 字符 state 的校准 `confidence` 是 **0.611**。
新的 `encode(style="laya")` 已经对齐到 **205 字符、p_max=0.953 / conf=0.842**；旧 compact 格式 221 字符只有
`p_max≈0.50 / conf≈0.15`。双环现在默认用 `laya` 格式，`scripts/calibrate_encoder.py` 可复现。

---

## 快速开始

```bash
# 内核环境（Python 3.14）
uv venv --python 3.14 .venv314
.venv314/bin/pip install -r requirements-core.txt

# 感知/决策环境（Python 3.12）
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-perceive.txt

# torch 动态库
export LD_LIBRARY_PATH=~/miniforge3/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
export HF_ENDPOINT=https://hf-mirror.com

# YOLO 权重 + OpenVINO GPU 导出
wget -O models/yolo11n.pt https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11n.pt
.venv/bin/python - <<'PY'
from ultralytics import YOLO
YOLO("models/yolo11n.pt").export(format="openvino", imgsz=320)
PY

# 探测后端
.venv/bin/python -m fca.accel

# 完整双环：内核 60 Hz + 快环 30 Hz + Laya 慢环（首次加载 ~6 s）
PYTHONPATH=src .venv/bin/python -m fca.loop --game supermario --frames 600

# 只跑规则快环（不加载 Laya）
PYTHONPATH=src .venv/bin/python -m fca.play --game supermario --frames 600
PYTHONPATH=src .venv/bin/python -m fca.loop --game supermario --frames 600 --no-laya

# MPC 实验（默认关闭；probe 帧 p99 会升高）
PYTHONPATH=src .venv/bin/python -m fca.loop --game supermario --frames 600 --yolo --mpc

# 一命前瞻求解器（probe 时内核暂停，适合离线/慢速）
PYTHONPATH=src .venv/bin/python -m fca.solver --game supermario --max-frames 900

# 生成 SMB 自动标注数据集（OAM/RAM → YOLO）
PYTHONPATH=src .venv/bin/python scripts/collect_smb_dataset.py --frames 900

# 训练 + 导出 OpenVINO（训练 CPU，推理 GPU）
PYTHONPATH=src .venv/bin/python scripts/train_yolo_smb.py --epochs 3

# 带 YOLO 实体源的双环
PYTHONPATH=src .venv/bin/python -m fca.loop --game supermario --frames 600 --yolo

# 编码器 A/B（p_max vs 校准 confidence）
PYTHONPATH=src .venv/bin/python scripts/calibrate_encoder.py

# 单测
PYTHONPATH=src .venv/bin/python -m pytest -q
```

### ROM

ROM 不入库（版权物）。本机 ROM 库在 `~/Documents/FC游戏/roms/`。
2 个 iNES 1.0 header 坏掉的 ROM 可用 `scripts/fix_rom_header.py` 修到 `data/roms_fixed/`；脚本会跳过 NES 2.0（byte 12~15 是扩展字段，不能清零）。

```bash
.venv314/bin/python scripts/survey_roms.py --json data/rom_survey_9x.json
```

---

## 目录结构

```
configs/games.toml          每游戏启动序列/玩家锚点/进度指标
docs/system-design.md       设计文档
src/fca/
  contracts.py              跨层数据契约
  accel.py                  OpenVINO / torch 后端探测
  config.py                 GameProfile 加载
  play.py                   规则快环 smoke
  loop.py                   完整双环（内核 + 快环 + Laya 慢环）
  solver.py                 一命前瞻求解器（probe/plan + 生命门控）
  kernel/                   L0：worker 子进程 + client + 共享内存协议
  perceive/                 L1：OAM/帧差基线 + YOLO OpenVINO
  encode/state.py           L2：状态编码器（compact / laya）
  decide/rules.py           L4：规则快环
  decide/laya_client.py     L3：Laya 客户端（单问 action / 2 问 intent+risk）
  decide/policy.py          Policy 仲裁 + PolicyStore
  decide/slow_loop.py       SlowLoop 2 问 + ActionLoop 单问 action（non-blocking）
  act/                      按键位表 + 宏状态机
tests/                      69 项单测/集成测试
scripts/survey_roms.py      ROM 可运行性普查
scripts/collect_smb_dataset.py  OAM/RAM 自动标注
scripts/train_yolo_smb.py       YOLO 训练 + OpenVINO 导出
scripts/calibrate_encoder.py    Laya state A/B
data/rom_survey_9x.json     原始普查（209/279）
data/rom_survey_fixed.json  修 header 后普查（211/279）
data/yolo/                  自动生成数据集（gitignore）
```

---

## 性能（2026-10-25 实测，同一台机器）

| 配置 | 显示 FPS | 说明 |
|---|---|---|
| 全量：YOLO + Laya action + OAM + 渲染 | **30.3** | viewer 目标 30 Hz |
| 关 Laya，保留 YOLO | 29.8 | YOLO 每帧推理被 30 Hz 预算吸收 |
| 关 Laya/YOLO，仅 OAM + 渲染（scale 3） | 30.0 | 之前 20.5 |

结论很明确：**18 FPS 的主因不是 YOLO、Laya 或内核，而是 viewer 每帧末尾无脑
`sleep(1/30)`**，把 8~22 ms 的处理时间又额外加了 33 ms。改成按截止时间补 sleep 后，
全量稳定 30 FPS。内核仍是 60 Hz 独立子进程（step 0.826 ms），Laya 仍是 3 Hz
（单问 267~550 ms），两者都不在显示瓶颈上。

另外两处启动/稳定性开销：

- Laya 已缓存的 808 MB 权重在联网校验时实测卡过 60 s+；`LayaClient` 检测到
  HF 缓存后默认 `HF_HUB_OFFLINE=1`，实测装载 **5.6 s**。首次下载仍需联网；
  可用 `HF_HUB_OFFLINE=0` 强制在线。
- 原 viewer 的 `lives0` 只在启动时赋值，掉命后每帧重复打印
  `LIFE_LOST 2->1`，并和 game-over 重启循环一起放大日志；现在只在生命值
  变化时打印一次。`journalctl` 没有 OOM 记录，exit 137 更像 supervisor 的
  输出/生命周期限制，而不是内核 OOM；修完日志后仍需观察长跑。

进一步可选优化（当前 30 FPS 下不急）：

- YOLO 从每帧降到每 2~3 帧（state 本来 3 Hz，框显示 10~15 Hz 够用），省 ~3 ms。
- Laya 挪到独立进程，彻底消除它和 viewer 的 GIL/CPU 争用；当前 30.3 FPS
  说明还没被争用卡住，收益主要在 60 FPS 显示目标。
- Laya int8/ONNX 或更小的问题集（M5），把 267 ms 压到 100 ms 量级。
- 降低 `--scale` 只是 20.5→24.4 FPS 的次因；现在不是瓶颈。

---

## 里程碑

| 阶段 | 目标 | 状态 |
|---|---|---|
| M1 | 内核封装 + 快照复现性 | ✅ 子进程/共享内存/动作位表/重放验证 |
| M2a | 感知契约 + OAM/几何基线 | ✅ 可跑；M3 用它解耦 YOLO |
| M2b | 自动标注 + YOLO 单游戏训练 | 🟡 300 帧/10 类，all 0.535、ground 0.793；pipe/item 0，未达 0.85 |
| M3 | 双环冒烟（存活 30 s + 推进） | 🟡 world x 899、p99 27.5 ms（默认），但 deaths=2；MPC opt-in 反而 701/109 ms |
| M4 | Laya 微调 | ❌ 未开始 |
| M5 | 10 游戏 + 蒸馏 + ONNX | ❌ 未开始 |

---

## 已知风险

- 规则快环在 SMB 1-1 会掉进第一个坑/卡水管；需要更好的地形感知或 Laya 仲裁，不能靠调参数硬过。
- Laya 单问 `action` 约 3 Hz（实测 267~550 ms），快环 30 Hz 执行；零样本动作质量有限，安全/反射规则保留更高优先级。
- Laya 零样本在 SMB 上 intent 恒为 `advance_right`，risk 多为 `rush`；`jump_plan` 也经常低置信，规则 fallback 到 `auto`（2 tile 内起跳）。
- 10 类 YOLO 的 pipe/item 标签只有 13/3 个训练实例，goal/enemy_koopa 无验证标签；窗口里的道具框仍可能来自 OAM 红帽启发式，不能算 YOLO 识别。
- YOLO 训练只覆盖 SMB 1-1；跨关卡/跨游戏前必须扩数据，不能把当前权重当通用感知。
- MPC 已改为 opt-in：当前 SMB 配置下它把 max_x 从 899 降到 701、p99 从 27.5 升到 109 ms。需要异步 probe 或预算裁剪后才值得默认开启。
- 一命求解器到 world x=1560 后所有候选都会掉命，说明通用动作集在第二个水管/坑前不够；需要关卡地图/路线表，而不是继续加候选。
- OAM 跟踪在玩家跳跃/敌人重叠时会拆簇；SMB 用 `$03AD/$03B8` 做玩家框锚点，其他游戏需要各自的 `GameProfile` 或视觉跟踪。
- `wall_ahead_t` 的颜色启发式会把背景山丘当墙；SMB 现在开启 `wall_jump`（B 助跑跳），误跳通常无害，但仍需 tile 地图消除误判。
- Laya 零样本置信度会波动（同一局面 p_max 0.5~0.95）；仲裁已用校准 confidence 门控，但 M4 微调前不能依赖它做关键决策。
- 67/279 个 ROM 是冷门 mapper（74 / 245 / 241 / 15 / 112 等），nes-py 不支持；1 个 PAL 不支持。
- NPU 需要 `render` 组权限和 `libze_intel_npu`，当前不可用。

## 许可

设计文档与代码为个人项目，未附许可证。ROM 与游戏镜像的版权归各自权利人所有，本仓库不包含任何 ROM。
