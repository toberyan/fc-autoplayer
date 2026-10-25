# FC 自动玩家（fc-autoplayer）

本地、离线、跨游戏的 FC（NES）自动玩家。链路：**YOLO 看画面 → 编码成文本状态 → Laya 出战术决策 → nes-py 按 60 Hz 执行按键**。

目标不是给某个游戏写脚本，而是尽量覆盖本机 ROM 库里的全部游戏。

设计文档：[`docs/system-design.md`](docs/system-design.md)（728 行，含全部实测数据）

---

## 现状（诚实版，2026-10）

| 部分 | 状态 |
|---|---|
| 系统设计文档 | ✅ 完成，关键假设全部实测过或明确证伪 |
| 环境与延迟标定 | ✅ 完成（内核 / YOLO / Laya 三处，见附录 A） |
| ROM 可运行性普查 | ✅ 完成：279 个中 209 个可跑（75%） |
| 状态编码器 | 🟡 `src/fca/encode/state.py`，221 字符 / 3 实体，5 项自测通过 |
| 内核封装（`kernel/`） | ❌ 未开始 |
| YOLO 感知封装（`perceive/`） | ❌ 未开始 |
| 快环规则控制器（`decide/`） | ❌ 未开始 |
| 三线程主循环（`loop.py`） | ❌ 未开始 |
| 端到端跑通一关 | ❌ 未开始 |

**真实代码只有 1 个模块**，其余 `scripts/probe_*.py` 是一次性探测脚本，不是产品代码。

### 三个尚未验证的关键假设

1. **YOLO 认不认 FC sprite**。当前 `models/yolo11n.pt` 是 COCO 预训练权重，不认识 goomba / koopa / 马里奥。
   这是全系统最大的悬空假设——如果不成立，L1 感知层要先自建 sprite 数据集微调。
2. **`dump_state` / `load_state` 是否逐位复现**。MPC 微规划（§3.5.2）完全依赖它。
3. **规则快环能不能真的让画面动起来**。规则表只写在文档里，没跑过一秒。

---

## 架构：双环

Laya 实测一次前向 0.3~1.8 秒，管不了逐帧按键。所以拆成快慢两环——Laya 出「打法」，规则层出「按键」。

```
   ┌──────────── 慢环 ~1.5 Hz（Laya，常驻 2 问 = 593 ms）────────────┐
   │   文本 state ──► laya.predict(state, CORE) ──► policy            │
   └───────────────────────────┬──────────────────────────────────────┘
                               │ target / risk / 事件开关
   ┌───────────────────────────▼──────────────────────────────────────┐
   │  快环 30 Hz：规则反射 P100 安全 → P80 地形 → P50 战术 → P10 探索  │
   │             + MPC 微规划（内核有 20 倍余量，可试推 30 帧）         │
   └───────────────────────────┬──────────────────────────────────────┘
                               │ 8 bit 按键
   ┌───────────────────────────▼──────────────────────────────────────┐
   │  内核 60 Hz：nes-py 9.0.1 独立子进程（step 0.826 ms = 1210 fps）  │
   └──────────────────────────────────────────────────────────────────┘
```

三个线程：A 内核 60 Hz（绝不阻塞）、B 快环 30 Hz、C 慢环 ~1.5 Hz。

---

## 实测数字（ThinkBook X G2 / Ultra 9 285H / 16 核 / 无独显）

| 环节 | 实测 | 说明 |
|---|---|---|
| nes-py `step()` | **0.826 ms**（1210 fps） | MMC3 ROM，60 Hz 只用 5% CPU |
| YOLO11n | 12.7 / 19.3 / 31.5 / 52.7 ms | imgsz = 256 / 320 / 416 / 640 |
| Laya（1 问） | 333 ms | — |
| Laya（2 问，常驻） | **593 ms** | 每多一问 +265 ms |
| Laya（5 问） | 1387 ms | 初稿的错误配置 |
| Laya 首次加载 | 4.7~14.9 s | 取决于页缓存 |

两条被实测推翻的原设计：

- 「Laya 前向 70~110 ms」→ 实际差 6~20 倍，已作废。
- 「慢环 5 Hz」→ 实际 1.5 Hz（砍问题数换来的），见 §3.0。
- 「state 塞满 512 token」→ 202 字符置信度 0.848，417 字符只剩 0.328，**越少越好**，见 §4.3。

---

## 目录结构

```
docs/system-design.md      设计文档（主交付物）
src/fca/
  encode/state.py          L2 状态编码器（已实现）
  kernel/                  L0 nes-py 子进程封装        ← 未开始
  perceive/                L1 YOLO 推理               ← 未开始
  decide/                  L3 Laya 客户端 + L4 规则快环 ← 未开始
  act/                     按键映射与动作宏            ← 未开始
  loop.py                  三线程主循环                ← 未开始
scripts/probe_*.py         一次性标定脚本（保留作证据）
scripts/survey_roms.py     ROM 可运行性普查
data/rom_survey_9x.json    279 个 ROM 的普查结果
models/yolo11n.pt          YOLO 权重（gitignore，见下）
```

---

## 环境搭建

两套虚拟环境，因为 nes-py 9.x 要求 Python ≥ 3.13，而当前 torch / ultralytics 生态在 3.12 更稳。

```bash
# 内核环境（Python 3.14，只装 nes-py）
uv venv --python 3.14 .venv314
.venv314/bin/pip install -r requirements-core.txt

# 感知 / 决策环境（Python 3.12，torch + ultralytics + laya）
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-perceive.txt
```

模型与权重（均需从 `hf-mirror.com` 走，直连 HF 不通）：

```bash
export HF_ENDPOINT=https://hf-mirror.com
mkdir -p models
wget -O models/yolo11n.pt https://hf-mirror.com/Ultralytics/YOLO11/resolve/main/yolo11n.pt
```

Laya 权重在首次 `laya.load("convaiinnovations/laya")` 时自动下载（约 808 MB）。

若 torch 报动态库缺失：

```bash
export LD_LIBRARY_PATH=~/miniforge3/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH
```

### ROM

**ROM 不入库**（版权物）。本机 ROM 库在 `~/Documents/FC游戏/roms/`。
`scripts/survey_roms.py` 会逐个 ROM 起子进程试跑并记录结果：

```bash
.venv314/bin/python scripts/survey_roms.py --json data/rom_survey_9x.json
```

---

## 里程碑

| 阶段 | 目标 | 状态 |
|---|---|---|
| M1 | 内核封装 + 快照复现性验证 | 未开始 |
| M2 | YOLO 感知 + 自建 sprite 数据集 | 未开始 |
| M3 | 端到端跑通超级马里奥 1-1（存活 30 秒） | 未开始 |
| M4 | Laya 少样本微调 | 未开始 |
| M5 | 蒸馏到快环，覆盖更多 ROM | 未开始 |

---

## 已知风险

- Laya 慢到 1.84 s/次（5 问配置）→ 已通过「常驻 2 问」缓解到 593 ms。
- `dump_state` 不复现 → MPC 这条加分项直接砍掉，不影响主线。
- 67/279 个 ROM 是冷门 mapper（74 / 245 / 241 / 15 / 112 等），nes-py 不支持，只能换模拟器。
- COCO 预训练 YOLO 在 FC 画面上大概率漏检 → 见上面「三个尚未验证的假设」。

## 许可

设计文档与代码为个人项目，未附许可证。ROM 与游戏镜像的版权归各自权利人所有，本仓库不包含任何 ROM。
