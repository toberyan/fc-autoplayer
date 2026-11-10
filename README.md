# FC 自动玩家（fc-autoplayer）

本地、离线、跨游戏的 FC（NES）自动玩家。链路：**感知看画面 → 编码成文本状态 → Laya 出战术决策 → 规则快环按 60 Hz 执行按键**。

目标不是给某个游戏写脚本，而是尽量覆盖本机 ROM 库里的全部游戏。
设计文档：[`docs/system-design.md`](docs/system-design.md)。

**2026-11-10 画面控制结果**：参考 ROM / FCEUX 上，视觉示范检索策略已从开机实时连续通过
**32 关**，60 FPS，处理 p99 9.179 ms，未读 RAM、未加载电影、未回档。入口、验收条件和复现命令见
[`画面控制与连续通关`](docs/visual-reference-32-2026-11-10.md)。

当前机器上一键打开游戏窗口并自动游玩（参考版超级马里奥，60 FPS）：

```bash
cd /home/toberyan/workspace/fc-autoplayer
./scripts/play_reference.sh
```

脚本自动启动 FCEUX、载入 ROM、按 Start 并运行已验证的视觉策略；`Ctrl+C` 停止。
正常结束后，结果与画面/按键记录保存在 `runs/visual-日期时间-进程号/`。
只需后台计算时用 `./scripts/play_reference.sh --headless`。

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
| 本地模型实时操作 1-1 | ✅ 2048→256→128 MLP（本地 `.npz`）；60 Hz 内核闭环 **2046 帧、0 掉命、level_clear**；推理 p50 1.0 ms / p99 2.1 ms |
| 一命求解器 `solver.py` | 🟡 前瞻搜索到 world x=1556、生命未减；probe/plan 绑定后仍为 `no progress`，未通关 |
| 参考 ROM 整轮通关（2026-11-10） | ✅ FCEUX 视觉检索策略连续 **32/32**，60 FPS、未回档；固定 ROM/示范条件，见 [`视觉验收`](docs/visual-reference-32-2026-11-10.md)。nes-py 路线链仍为 3/32 |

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

### 本地模型实时操作（1-1 一命）

`scripts/play_local.py` 不加载 Laya、不走规则、也不回放 route：内核每帧发布 2 KB
RAM，本地 numpy MLP 现场算 8 bit 按键，再逐帧 `plan` 到内核。实测：

| 本地模型 | 实时闭环（60 Hz 内核） | 推理 | 单帧扰动回归 |
|---|---|---|---|
| 专家轨迹（2046 帧） | **2046 帧、0 掉命、level_clear** | p50 1.0 ms / p99 2.2 ms | 轨迹精确复现 |
| 专家 + 扰动增广（2067 帧） | **2067 帧、0 掉命、level_clear** | p50 0.8 ms / p99 3.3 ms | **17/24** 仍清关 |

```text
# 增广模型的一次实时运行（headless）
{"level_clear":true,"life_lost":false,"frames":2067,"end_x":3266,"max_x":3266,
 "lives_start":2,"lives_final":2,"level_id_end":1,
 "infer_p50_ms":0.764,"infer_p99_ms":3.34,"stale":0,"skipped":0}
```

模型文件约 2 MB（2048→256→128→5），训练/推理都在本机，不联网。
当前权重只覆盖 SMB 1-1；换关卡/ROM 需要重新采集/训练，不能当跨游戏通用策略。

> 扰动回归的 7 个失败集中在第 50/300 帧的 1 帧「停/右」扰动（起跳时机被改后
> 没有找回节奏）；无扰动的从零一命通关不受影响。要覆盖这些残差，需要把
> 整关搜索的恢复轨迹加入训练，而不是只做单步增广。

训练链路：

```bash
# 1) 从 route 采集专家帧：动作前的 RAM + 按键
PYTHONPATH=src .venv314/bin/python scripts/collect_local_policy.py \
  --route data/routes/supermario_1-1.json \
  --out data/local_policy/smb_1-1_expert.npz

# 2) 扰动增广：每个专家快照注入 1/2/3/6 帧替代动作，标签取后续专家动作
PYTHONPATH=src .venv314/bin/python scripts/augment_policy_data.py \
  --route data/routes/supermario_1-1.json \
  --out data/local_policy/smb_1-1_aug.npz --stride 1 --lengths 1 2 3 6

# 3) 训练 + 导出 numpy 权重（sklearn 在 .venv）
PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \
  --data data/local_policy/smb_1-1_expert.npz \
  --data data/local_policy/smb_1-1_aug.npz \
  --dedupe --max-samples 24000 --max-iter 100 --n-iter-no-change 15 \
  --out models/fc_smb_local_policy_aug.npz

# 4) 实时操作（headless；退出码 0 = 清关且未掉命）
PYTHONPATH=src .venv/bin/python scripts/play_local.py \
  --game supermario --model models/fc_smb_local_policy_aug.npz --max-frames 2200

# 5) 开窗口：独立 viewer 进程 attach 共享内存，不拖慢 60 Hz 控制
PYTHONPATH=src .venv/bin/python scripts/play_local.py \
  --game supermario --model models/fc_smb_local_policy_aug.npz \
  --max-frames 2200 --render --scale 3 --hold 8

# 6) 扰动鲁棒性评测（在专家轨迹若干帧注入 1/3/6 帧错误动作）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  .venv314/bin/python scripts/eval_local_policy.py \
  --model models/fc_smb_local_policy_aug.npz --quick --workers 16

# 7) 全模型启动：Start/过场/游玩按键全部由模型产生（bootalign 权重）
PYTHONPATH=src .venv314/bin/python scripts/play_local.py \
  --game supermario --model models/fc_smb_local_policy_bootalign.npz \
  --boot-model models/fc_smb_boot_policy.npz --max-frames 2200 --strict
```

#### 固定扰动集 ≠ 任意扰动的成功率

旧 24 例是 6 个固定时刻 × 4 个按键 × 1 帧；`17/24` 只说明这组 case 的通过
比例。比较模型应先用固定 seed 生成 case 清单并落盘，再在一份未参与调参的
seed 上复测：

```bash
# 生成并落盘一套可复现 case（之后用 --suite 复用）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  .venv314/bin/python scripts/eval_local_policy.py \
  --model models/fc_smb_local_policy_aug.npz --seed 11 --count 64 \
  --workers 12 --write-suite data/eval/smb_1-1_seed11.json

# 用留出集复测（不再改参数）
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  .venv314/bin/python scripts/eval_local_policy.py \
  --model models/fc_smb_local_policy_aug.npz \
  --suite data/eval/smb_1-1_seed11.json --workers 12
```

汇总行给出 `wilson95` 区间和 early/mid/late 分段通过率；同一份 suite 上
`stale/skipped` 之外的控制时延看 `play_local.py` 的 `ack_p50/p99_ms`。
验收报告使用的固定留出集是 `data/eval/review-2026-11-08/holdout.json`
（seed=20261108, 64 例）；`fc_smb_local_policy_aug.npz` 在该集为 **47/64**。
新封存留出集为 `data/eval/smb_1-1_sealed_seed20261109.json`（64 例），
aug 基线 **48/64**；候选晋级前不得用它调参。

`compare_eval.py` 默认把单模型结果缓存到 `runs/eval_cache/`，key 含模型、
suite 与 eval 代码的 SHA256；重复比较多个候选时基线只跑一次。`--no-cache`
可强制重跑。

运行入口（`play_local.py`/`play_campaign.py`/`eval_local_policy.py`）在导入
NumPy 前默认设置 `OMP/OPENBLAS/MKL/NUMEXPR/VECLIB=1`；显式环境变量优先。
本机实测 1 线程相对默认 16 线程显著降低推理 p99 和 CPU 时间。

成对回归（同一 suite、逐 case 比较修复/回归）：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=src \
  .venv314/bin/python scripts/compare_eval.py \
  --baseline models/fc_smb_local_policy_aug.npz \
  --candidate models/fc_smb_local_policy_dynamic.npz \
  --suite data/eval/smb_1-1_sealed_seed20261109.json --workers 12
```

#### 严格时序口径

`send_bits` 默认不再在 `expect_frame_id` 失败后偷偷发送旧动作：plan 失败返回
`stale`，调用方必须重新观察、重新推理后重试。`play_local.py` 默认在 stale 时
重观察一次，仍失败才显式 `send` 兜底并计入 `stale_sent`；`--strict` 下任何
stale 直接判本次评测无效（`protocol_violation=true`，退出码 1）。

```bash
# 严格评测：stale 即失败
PYTHONPATH=src .venv/bin/python scripts/play_local.py \
  --game supermario --model models/fc_smb_local_policy_aug.npz \
  --max-frames 2200 --strict
```

内核 60 Hz、快环 30 Hz 时，MPC `probe` 的实际暂停帧通常比快环手里的
`pkt.frame_id` 新 1~2 帧；`DualLoop` 现在用 `KernelClient.last_probe_frame`
发空 plan 解除暂停。实测 600 帧从“只跑 220 帧就停”恢复为 `processed=600`、
`mpc_resumes=12`。

#### 教师重标注：恢复轨迹，而不是“原路线同一时间的动作”

`augment_policy_data.py` 的标签是 `actions[min(n-1, t+k)]`，不保证能从偏离态
恢复。`audit_policy_labels.py` 从偏离态继续回放原路线后缀来验证：

```bash
PYTHONPATH=src .venv314/bin/python scripts/audit_policy_labels.py \
  --route data/routes/supermario_1-1.json \
  --suite data/eval/smb_1-1_fail7.json
```

实测 7 个失败 case 只有 **3/7** 的原标签仍能清关；随机 24 例为 **16/24**。
其余样本的“标签”会让角色继续走向死亡或停在终点前，不能当作纠错动作。

`relabel_recovery.py` 改为：学生跑到偏离态 → 整关搜索教师在该完整快照上求解
→ 从同一快照回放验证（清关、不掉命、达到 `goal_x`）→ 才写入训练集；教师
失败的状态单独存难例。每个 case 的结果增量写到 `_parts/`，中断后可续跑。

缓存身份包含学生模型 SHA256、ROM 指纹、关卡/起点和搜索配置；同一 tag 下
还会在 worker 里回放学生到偏离态并比对 2048 字节 RAM 的哈希，哈希不符就
重查。换模型或改 beam/step/fingerprint 必然生成新的 part 名；预算变化后
失败会重试，`--retry-failures` 可强制重试。教师验收先判“生命是否减少”，
同一帧“清关标记变化 + 掉命”返回失败，不能算清关。

```bash
# 教师重标注（beam 64 才能过 1-1 中段坑；见下方预算说明）
PYTHONPATH=src .venv314/bin/python scripts/relabel_recovery.py \
  --model models/fc_smb_local_policy_aug.npz \
  --suite data/eval/smb_1-1_fail7.json \
  --out data/local_policy/smb_1-1_recovery_fail7.npz \
  --hard-out data/local_policy/smb_1-1_hard_fail7.npz \
  --workers 7 --beam 64 --max-seconds 900 --stride 1

# 用单条恢复轨迹 + 专家数据重训（本次实验的实际命令）
PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \
  --data data/local_policy/smb_1-1_expert.npz \
  --data data/local_policy/smb_1-1_recovery_50_80.npz \
  --dedupe --max-iter 500 --n-iter-no-change 50 \
  --out models/fc_smb_local_policy_recovery.npz

# 从闭环失败前 N 帧取查询态（DAgger），而不是扰动注入点
PYTHONPATH=src .venv314/bin/python scripts/relabel_recovery.py \
  --model models/fc_smb_local_policy_aug.npz \
  --suite data/eval/smb_1-1_fail7.json \
  --out data/local_policy/smb_1-1_failure.npz \
  --workers 4 --beam 64 --max-seconds 300 --query failure --backoff 30

# 注意：50/0x80 在 death-30 / death-120 查询，教师都只能到 x=315；
# `--query divergence`（首次与专家动作不同，frame 63）也只能到 x=390；
# 而扰动后的 frame 51 状态教师能清关。失败点/首次动作分歧都可能已经太晚，
# 查询点应选“最后一次可恢复”的状态，而不是固定 backoff 或盲目取分歧点。

# 聚合多条恢复轨迹（fail6 是 4 条成功轨迹；1000_40 是第二轮 DAgger 补的）
PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \
  --data data/local_policy/smb_1-1_expert.npz \
  --data data/local_policy/smb_1-1_recovery_50_80.npz \
  --data data/local_policy/smb_1-1_recovery_fail6.npz \
  --data data/local_policy/smb_1-1_recovery_1000_40.npz \
  --dedupe --max-iter 300 --n-iter-no-change 30 \
  --out models/fc_smb_local_policy_recovery_all.npz
```

预算敏感性（1-1 第 50 帧注入 1 帧右键的偏离态）：`beam=32` 在 240 s 内到
`x≈2007` 全灭；`beam=64` 在 388 s 找到清关解（1953 帧，`end_x=3267`）。

> 之前的 `--fingerprint dynamic` 实验作废：节点在返回前把 `y_prev` 更新成当前
> `y`，`_dy_sign` 永远读到 0，升降相位实际没有生效。现已单独保存逐帧 `dy`
> 并加回归测试。修复后同一偏离态、同 beam/step：legacy `beam=32` 在 ~225 s
> 到 `x≈2007` 全灭；dynamic `beam=32` 的教师搜索 **197.7 s** 找到 1995 帧
> 轨迹，回放验证 **清关、生命 2→2、end_x=3266**，已保存为可训练轨迹。
> 这说明升降相位确实影响分支保留，但还只是单状态证据，1-2 与多状态仍需
> 同预算对照。`solve_level.py` 支持 `--fingerprint dynamic`。

> 训练准确率不是闭环保证：2046 帧专家数据用 `--max-iter 100` 只到 98.5%，
> 第 50 帧被预测成 `0x83`（应为 `0x82`），闭环直接 0/24。教师恢复轨迹
> 必须用闭环评测验收，不能只看训练集 accuracy；收敛设置与标签质量同样重要。

##### 首轮教师重标注结果

| 项 | 结果 |
|---|---|
| 旧标签审计（fail7） | **3/7** 后缀仍能清关 |
| 旧标签审计（seed7 24 例） | **16/24** |
| 教师重标注（fail7 7 例） | **5/7** 回放验证通过；2 例搜索自称清关但回放卡在旗杆前，按难例保存 |
| 教师单例（第 50 帧 + 1 帧 `0x80`） | 1953 帧轨迹，搜索 404 s，回放 `end_x=3267` |
| 单例恢复模型（专家 + 该轨迹） | 实时基线 **2046 帧清关**；legacy **17/24**；seed11 **44/64** |
| 单例恢复模型的变化 | 修好第 50 帧 `0x80`；新增失败第 1000 帧 `0x40`（卡在 x≈2851） |

单条恢复轨迹能修好它覆盖的偏离态，但不足以在独立扰动集上净提升：训练分布
只多了一个状态邻域，模型在别处的行为仍会漂移。下一步应聚合多条恢复轨迹并
迭代“学生 rollout → 教师重标注 → 重训”，同时比较 RAM 与结构化状态表示能否
稳定区分 1~2 px 的偏离态。

聚合 5 条恢复轨迹（11334 样本，256→128）训练准确率 99.83%，实时闭环却卡在
`x≈434`：整段覆盖会与专家数据冲突，而少量训练错误已足以破坏基础路线。
把每条轨迹截到前 240 帧（下段）同样失败：丢掉教师改变后的后续时序。可行
方向是保留到重新进入可靠走廊（或整关），并把训练误差压到闭环可接受的水平
（更高收敛、更强表示或门控），而不是简单截断或整段混训。

6 条恢复轨迹只保留前 240 帧（3486 样本，256→128）训练准确率 99.94%，实时
基线 2046 帧清关，但 legacy 只有 **14/24**：连训练覆盖的偏离态也会在 240 帧
之后失败。恢复轨迹必须覆盖到重新进入可靠走廊（或整关），不能只学“第一跳”。

更关键的是错误位置：专家 + 2 条完整恢复轨迹（5086 样本）训练准确率 **99.98%**
（仅 1 个训练错误），实时闭环仍卡在 `x≈434`。总准确率接近 100% 不能保证
关键帧正确；训练/验收必须按闭环状态定位错误，而不是只看全局 accuracy。
`train_local_policy.py` 现在会额外打印 `query_accuracy/query_n`，但不作为
晋级依据。

> 权重晋级门槛（流程约束）：候选权重先用 `play_local.py --strict` 验证默认
> 起点 1-1 清关、0 掉命、stale=0，再在固定开发集和未参与调参的留出集上比较；
> 两者都满足才替换默认基线。当前默认仍是 `fc_smb_local_policy_aug.npz`
> （review holdout 47/64，sealed 48/64）；恢复模型不晋级。

##### 新恢复数据候选（未晋级）

| 候选 | 默认起点严格 | legacy 24 成对 | sealed 64 成对 |
|---|---|---|---|
| `dynamic`（专家 + dynamic 轨迹） | 2046 帧清关 | 17/24（+1/−1：50/`0x80` 修复，600/`0x81` 回归） | **40/64**（+0/−8） |
| `recovery`（专家 + legacy 轨迹） | 2046 帧清关 | 17/24（+1/−1：50/`0x80` 修复，1000/`0x40` 回归） | **45/64**（+1/−4） |
| `dynamic+1000`（专家 + 2 条轨迹） | 2046 帧清关 | 14/24（+0/−3） | **37/64**（+0/−11） |
| `aug_dynamic`（基线覆盖 + dynamic，固定 24000/100 iter） | 2046 帧清关 | 16/24（+0/−1） | **46/64**（+0/−2） |
| `aug`（当前基线） | 2067 帧清关 | 17/24 | **48/64** |

教师能对单个查询态给出可复现轨迹，但学生仍只在训练覆盖的偏离态附近获益，
在成对留出集上是净回归。`aug_dynamic` 保留了基线 24000 样本/100 iter 的固定
预算，只加入 dynamic 轨迹，仍为 legacy 16/24、sealed 46/64，且训练准确率只有
99.57%；说明当前瓶颈不是单纯“缺一条恢复轨迹”，而是采样/加权与闭环关键帧
拟合。下一步应从闭环失败状态批量采样并平衡专家/恢复数据，而不是继续加
单条轨迹或盲目加预算。

`play_local.py` 用“空 plan + pause_at_end”把内核停在已知帧，再把整个 boot 序列
作为一个 plan 原子执行，保证模型看到的第一帧严格等于训练第 0 帧；控制循环
每帧带 `expect_frame_id` 提交按键，`stale/skipped` 会写进结果 JSON。

### 纯视觉策略原型（1-1）

控制输入只有最近 4 帧灰度画面（240×256 每 4 像素取均值 → 60×64），RAM 只用于
关卡/生命验收。链路：

```bash
# 1) 采集动作前画面 + 按键
PYTHONPATH=src .venv314/bin/python scripts/collect_vision_policy.py \
  --route data/routes/supermario_1-1.json \
  --out data/local_policy/smb_1-1_vision.npz --downsample 4

# 2) 训练 4 帧堆叠的本地 MLP（纯 numpy 推理）
PYTHONPATH=src .venv/bin/python scripts/train_vision_policy.py \
  --data data/local_policy/smb_1-1_vision.npz \
  --out models/fc_smb_vision_policy.npz --stack 4

# 3) 纯视觉实时闭环（3 倍窗口）
PYTHONPATH=src .venv/bin/python scripts/play_vision.py \
  --game supermario --model models/fc_smb_vision_policy.npz \
  --max-frames 2400 --render --scale 3
```

首版实测：60×64 模型训练准确率 99.27%，推理 p99 1.54 ms，但闭环在
`x≈722` 卡住；120×128 模型训练准确率 98.34%，推理 p99 6.6 ms，在
`x≈898` 掉命。说明单纯逐帧 BC 不足以闭环，需要视觉 DAgger：

```bash
# 学生卡住/掉命 → RAM 教师求解 → 回放成画面恢复轨迹
PYTHONPATH=src .venv314/bin/python scripts/collect_vision_recovery.py \
  --model models/fc_smb_vision_policy.npz \
  --out data/local_policy/smb_1-1_vision_recovery.npz --beam 64 --max-seconds 600
```

本次从 `x=722` 得到 2193 帧、`end_x=3267` 的教师恢复轨迹（搜索 540 s）。
旧版训练器先把多条轨迹拼接再堆 4 帧；恢复首帧混入专家终点前三帧，且没有
保存学生真实前置历史。v2 已改为单轨迹堆帧、保存 `pre_frames/pre_actions`、
空间块平均下采样，并把上一个实际按键拼进输入；训练支持 query/后缀/专家
`sample_weight` 并输出逐类 recall。

v2 专家模型（block-mean + 动作历史）训练准确率 **98.48%**，逐类 recall：
`0:0.71, 64:1.00, 66:0.50, 130:0.991, 131:0.978`；闭环在 `x≈306` 掉命。
旧 v1 的 99.27% 使用不同预处理，不能与 v2 直接比较。纯视觉闭环尚未通关；
下一步是用 v2 的学生真实失败态做加权 DAgger，并比较小型 CNN。

> 旧恢复数据没有 `preprocess/pre_frames`，训练器会拒绝；需用 v2 采集器
> 重新生成。一次合并恢复轨迹不等于可用的纠错数据。

v2 恢复查询：`backoff=30`（x≈276）教师 25.5 s 内 `search_failed`；
`backoff=120` 教师到 600 s deadline 时已到 `end_x=3267`，但没有验证通过；
更长预算在 1200 s 前被中止，仍未得到可训练 v2 轨迹。说明查询点已比死亡点
更早，但仍需更早的首次偏离/更长搜索；加权 DAgger 尚未得到有效 v2 轨迹。

v2 + 温和类权重（`--class-weight-power 0.5`）：稀有动作 recall 提升到
`0:0.93, 64:1.00, 66:1.00, 130:0.983, 131:0.992`，但闭环仍在 `x≈306` 掉命。
这支持“总体 accuracy/类别召回都不是闭环充分条件”，也说明需要 CNN/更好
的空间表示，而不是继续只调权重。

#### 视觉数据契约 v2

旧训练器先把多条轨迹拼成一条再堆 4 帧，恢复首帧会混入专家终点前三帧；现在
统一由 `src/fca/vision.py` 构建：

- `to_gray` 使用空间块面积平均（`blockmean_v1`），不是隔点采样；
- `build_feature` 只在**单条轨迹内**取最近 `stack` 帧，并拼接上一个实际按键；
- 恢复数据保存 `pre_frames/pre_actions`（学生真实前置画面与动作）、`frame_ids`、
  `preprocess`、`traj_id`；训练首查询点的输入与学生现场输入逐项一致；
- 训练支持 `sample_weight`：query 默认 3×、恢复后缀 0.5×、专家 1×，并打印
  每类 recall，避免总体准确率掩盖稀有动作丢失；
- `play_vision.py` 同时维护画面和实际动作历史，严格模式把缺帧/跳帧计入
  `protocol_violation`。

旧版视觉数据（无 `preprocess`）会被训练器拒绝，需重新采集。

#### 视觉推理契约修复与快速迭代工具链（2026-11-09）

`LocalPolicy` 之前只接受 2048/2056 维 RAM，`play_vision.py` 构造的 15360/15365
维画面特征会被直接拒绝。现在由模型元数据决定输入契约：

- `frame_hw`/`stack` 存在 → 视觉模型；`input_dim - H×W×stack` 为 0 或
  `len(classes)`，后者表示训练时拼了上一实际按键 one-hot；`build_feature(...,
  with_action=policy.uses_action_history)` 保证采集/训练/部署同一布局；
- RAM 模型仍严格按 2048/2056 校验，视觉特征不会误送进 RAM 编码器；
- 新增 `arch=cnn`：卷积权重以 numpy 前向部署（`_conv2d/_maxpool2`），运行期
  不需要 torch；`info()` 报告 `modality/arch/uses_action_history`。

同批新增三个工具：

```bash
# 快速离线闭环（并行、无实时节拍；最终仍以 play_vision --strict 为准）
PYTHONPATH=src .venv314/bin/python scripts/eval_vision_policy.py \
  --model models/fc_smb_vision_policy_dagger.npz --workers 4

# 训练视觉 CNN（训练用 torch；导出 .npz 用 numpy 部署）
PYTHONPATH=src .venv/bin/python scripts/train_vision_cnn.py \
  --data data/local_policy/smb_1-1_vision_v2.npz \
  --stack-freeze-p 0.35 --out models/fc_smb_vision_cnn.npz

# 人工示范（FCEUX FM2）→ 纯视觉训练数据；只截画面、只存人按的键
PYTHONPATH=src .venv314/bin/python scripts/ingest_fm2_demo.py \
  --fm2 ~/demos/smb_1-3.fm2 --out data/local_policy/smb_1-3_demo.npz
```

本轮实测（1-1，60 Hz 内核，`play_vision.py`）：

| 模型 | 卡住/掉命位置 | 推理 p99 |
|---|---:|---:|
| `fc_smb_vision_policy` | x≈314 掉命 | 2.4 ms |
| `fc_smb_vision_policy120` | x≈314 掉命 | 7.4 ms |
| `fc_smb_vision_policy_v2(_cw)` | x≈306 掉命 | 2.5 ms |
| `fc_smb_vision_policy_dagger` | x≈434 永久卡住 | 2.4 ms |
| CNN（同一份 1-1 示范） | x≈434 永久卡住 | 3.3 ms（numpy） |
| CNN + 冻结历史增广 | x≈314 掉命 | 4.5 ms（内核实测） |
| CNN + 恢复轨迹混合 | x≈316 掉命 | — |

两侧 ack p99 ≈16.2 ms、stale/skipped=0，链路本身已达 60 Hz 预算。CNN 与 MLP
在同一份示范上卡在同一处；冻结历史（把 4 帧复制成静态）和混入 x≈722 之后的
恢复轨迹都让闭环变差（314/316 掉命）。这说明当前瓶颈不是容量或推理速度，
而是**示范没有覆盖“被挡住/画面静止”的学生状态**，且乱加不相干状态会破坏
已学路线。诊断实测该状态画面逐帧差≈0、水平位移=0；用“位移为 0 且按住右键”
触发跳跃技能可把最远 x 从 434 推到 680，但仍不足以覆盖后续坑位。下一步应
优先补该机制的现场示范/纠错数据，而不是继续调大模型或混入更多整段轨迹。

`ingest_fm2_demo.py` 用现有 1-1 路线合成 FM2 回放验证过：导入的 `F`/`y` 与
参考数据集 `smb_1-1_vision_v2.npz` 逐元素完全一致（2046 帧），说明“人工示范
→ 训练数据”的截帧口径与旧采集器一致。

### 跨关会话（1-1 → 1-2，已验证）

`scripts/play_campaign.py` 在**同一个内核会话**里逐关加载模型，不重启内核、不重跑
boot，生命从 `$075A` 继承：

```bash
# 已验证：1-1 单关 campaign（沿用脚本 boot）
PYTHONPATH=src .venv/bin/python scripts/play_campaign.py \
  --manifest configs/campaigns/supermario.json --max-frames 2200

# 已验证：模型化 boot + 1-1 → 1-2 连续 campaign
PYTHONPATH=src .venv314/bin/python scripts/play_campaign.py \
  --manifest configs/campaigns/supermario_full.example.json \
  --boot-model models/fc_smb_boot_policy.npz --max-frames 3500 --strict

# 后续关卡模板：1-3+ 仍需教师路线/权重；缺模型会明确失败
PYTHONPATH=src .venv/bin/python scripts/play_campaign.py \
  --manifest configs/campaigns/supermario_full.example.json \
  --render --scale 3 --hold 8
```

1-1 单关严格实测：

```json
{"campaign_clear":true,"life_lost":false,"frames":2067,"end_x":3266,"max_x":3266,
 "lives_start":2,"lives_final":2,"stale":0,"stale_sent":0,"skipped":0,
 "protocol_violation":false,"strict":true,
 "levels":[{"id":"1-1","clear":true,"frames":2067,"end_x":3266,"max_x":3266}]}
```

campaign 现在与单关共享 stale 契约：stale 时重观察/重推理，`--strict` 下
任何 stale 判定 campaign 无效；`--strict --sync send` 直接拒绝。跨关结果里
的 `stale/stale_sent/skipped/protocol_violation` 必须与单关同样验收。

**1-2 已打通（2026-11-08 修正）。** 出口不是站在短管顶按 Down，而是短管
`y≈128` 的**侧向开口**：从管顶左侧下到 `y≈128` 的台阶，按住 Right 走进开口；
进入 above-ground 区域后约 518 帧完成降旗/走向城堡，marker 才从 2 变 3。
旧 frontier 在 `x≈2674` 停住后跳进了 warp zone（marker 仍为 2），所以
Down/jump 都不会清关；这也是此前“末段触发不了”的根因。

已验证教师路线 `data/routes/supermario_1-2.json`（prefix=1-1，2890 帧）：

```bash
PYTHONPATH=src .venv314/bin/python -m fca.replay \
  --game supermario --route data/routes/supermario_1-2.json
# {"level_clear":true,"life_lost":false,"frames":2890,"end_x":3266}
```

模型化启动 + 两关连续（纯内存闭环；启动/过场/游玩按键全部来自模型）：

```bash
PYTHONPATH=src .venv314/bin/python scripts/verify_campaign.py \
  --manifest configs/campaigns/supermario_w1.json
# RESULT {"clear":true,"levels":[
#   {"id":"1-1","clear":true,"frames":2044,"max_x":3266},
#   {"id":"1-2","clear":true,"frames":2808,"max_x":3266}]}
```

同一 manifest 在 60 Hz 内核上的严格实测（`--strict`，stale/skipped=0，
生命 2→2，证据 `data/eval/campaign-2026-11-08/supermario_1-1_1-2_strict.json`）：

```json
{"campaign_clear":true,"life_lost":false,"frames":4852,"end_x":142,"max_x":3266,
 "lives_start":2,"lives_final":2,"stale":0,"stale_sent":0,"skipped":0,
 "protocol_violation":false,"strict":true,
 "levels":[{"id":"1-1","clear":true,"frames":2044,"end_x":3266,"max_x":3266},
           {"id":"1-2","clear":true,"frames":2808,"end_x":142,"max_x":3266}]}
```

1-2 学生权重为 `models/fc_smb_local_policy_1-2.npz`（1-2 轨迹 2890 帧，
训练 100%）。启动模型 `models/fc_smb_boot_policy.npz` 在标题态按 RAM 输出
Start；boot 把 `[Start,2]+[0,178]` 作为一个原子 plan 绑定观察帧并
`pause_at_end`，内核精确停在 `Start+180`，关卡策略不再受 per-frame 调度
抖动影响。1-1 使用 `models/fc_smb_local_policy_bootalign.npz`。命令：

```bash
PYTHONPATH=src .venv314/bin/python scripts/play_campaign.py \
  --manifest configs/campaigns/supermario_full.example.json \
  --boot-model models/fc_smb_boot_policy.npz --max-frames 3500 --strict
```

`--max-minutes` 是**从命令开始计算的绝对预算**，包含 1-1 前缀回放/等待；
宏候选和每个宏段内部都会检查 deadline，超时不会继续枚举整轮网格。

搜索失败时会写 `*_frontier.json`（到当前 best 节点的完整动作链）；下次可用
`--resume-frontier` 从该状态继续，并换 beam/step。若 frontier 末帧已经必死
（续搜立即 `all_dead`），加 `--resume-backoff N` 从末帧前 N 帧的可恢复状态
继续，而不是在死亡边缘浪费预算：

```bash
PYTHONPATH=src .venv314/bin/python scripts/solve_level.py \
  --game supermario --level 1-2 --beam 64 --step 2 --max-minutes 10 \
  --frontier-out data/routes/supermario_1-2_frontier.json \
  --out /tmp/supermario_1-2.json
PYTHONPATH=src .venv314/bin/python scripts/solve_level.py \
  --game supermario --level 1-2 --beam 128 --step 2 --max-minutes 10 \
  --resume-frontier data/routes/supermario_1-2_frontier.json \
  --out data/routes/supermario_1-2.json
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
  decide/local_model.py     本地 numpy MLP 策略（RAM -> 按键）
  live.py                   实时会话共享口径（boot/坐标/关卡号/逐帧按键）
  act/                      按键位表 + 宏状态机
tests/                      194 项单测/集成测试（不含 accel 环境项）
scripts/survey_roms.py      ROM 可运行性普查
scripts/collect_smb_dataset.py  OAM/RAM 自动标注
scripts/train_yolo_smb.py       YOLO 训练 + OpenVINO 导出
scripts/calibrate_encoder.py    Laya state A/B
scripts/collect_local_policy.py 本地策略专家帧采集（支持前缀/关卡起点）
scripts/augment_policy_data.py  专家轨迹扰动增广
scripts/train_local_policy.py   本地策略训练 + numpy 导出
scripts/play_local.py           本地模型实时单关操作
scripts/play_campaign.py        同内核跨关会话
scripts/frame_viewer.py         独立共享内存帧查看器
scripts/eval_local_policy.py    扰动鲁棒性评测
configs/campaigns/              跨关 manifest（1-1 已验证，1-2 pending）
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
