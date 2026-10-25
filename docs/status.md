# FC 自动玩家：当前成果与遗留问题

- 日期：2026-10-25
- 代码基线：`a45e9a8 feat: add multi-class perception and reusable level runner`
- 目标机器：ThinkBook X G2，Ultra 9 285H，16 核，无独显，Deepin 25
- 验证：`pytest -q` → **53 passed**

---

## 1. 结论

系统已经打通“内核 → 感知 → 状态 → 决策 → 按键 → 关卡判定”的完整链路，
实时窗口稳定 30 FPS，YOLO 从 4 类扩到 10 类，Laya 的 action 已经能被执行，
多关卡 `LevelSpec` / `LevelRunner` 已落地。

**但一命通关 1-1 没有完成。** 求解器卡在 world x≈1559 的水管
（世界坐标约 1548–1563）；60 个动作候选全部掉命或掉出屏幕。
当前证据不足以继续靠“增加候选”解决，需要换成分支搜索/教师轨迹这一层能力。

---

## 2. 已完成

### 2.1 性能与稳定性

| 项 | 结果 |
|---|---|
| 实时窗口 FPS | 30.2~30.5（目标 30 Hz；之前 18~20） |
| 根因 | viewer 每帧末尾固定 `sleep(1/30)`，把 33 ms 叠加在处理时间上；已改为按截止时间补 sleep |
| 内核 | 独立 `.venv314` 子进程，60 Hz，step 约 0.826 ms |
| Laya 单问 action | 约 3 Hz，实测 267~550 ms |
| Laya 启动 | 缓存完整时默认 `HF_HUB_OFFLINE=1`，实测 2.6~5.6 s（联网校验曾卡 60 s+） |
| 掉命日志 | 原来每帧重复 `LIFE_LOST`，已改成仅在生命值变化时打印一次 |
| Laya state 生命 | 原来读配置 `lives=3`，已改成读 RAM 实际生命 |
| 窗口 137 | **未彻底解决**。`journalctl` 无 OOM，21 GB 可用；`mode=persist` 仍被 supervisor 清理。需要看 supervisor 生命周期/日志，不是代码崩溃 |

### 2.2 感知：YOLO 10 类

数据集：`data/yolo11/`，300 张（240 train / 60 val），由 OAM/RAM + 屏幕颜色自动标注。

类别：

```text
0 player
1 enemy_walker
2 question_block
3 item
4 pipe
5 pit
6 ground
7 goal
8 coin
9 enemy_koopa
```

模型：`models/fc_smb11_openvino_model`（未入库，按脚本重新生成）。

整体指标：

| 指标 | 数值 |
|---|---|
| precision | 0.865 |
| recall | 0.469 |
| mAP50 | 0.535 |
| mAP50-95 | 0.339 |

各类别 mAP50-95（有验证样本的类别）：

| 类别 | mAP50-95 |
|---|---:|
| ground | 0.793 |
| question_block | 0.700 |
| pit | 0.521 |
| enemy_walker | 0.317 |
| coin | 0.202 |
| player | 0.177 |
| pipe | 0 |
| item | 0 |

`goal` 和 `enemy_koopa` 没有验证标签，不能评估，也不能当作已识别。
`coin` 混入问号块内部黄色 `?` 的伪标，已在标签器中用 block IoU 剔除，
但模型尚未用去噪后的数据重训。

### 2.3 状态、规则、Laya

- `encode/state.py` 已接入 `pipe / pit / ground / goal / coin / enemy_koopa`，
  增加对应威胁权重与短语。
- `decide/rules.py` 新增：
  - `goal_advance`
  - `pipe_jump`
  - `coin_jump / coin_collect`
  - `enemy_koopa` 的踩敌与闪避
  - Laya 的 `laya_duck / laya_stomp / laya_collect`
- Laya action 从 7 项扩到 10 项：

```text
run_right, run_up_jump, jump_now, jump, back, wait, shoot,
duck, stomp, collect
```

零样本 Laya 的实际水平仍有限：窗口实测常见
`action=run_right, p≈0.3~0.55, conf≈0.2~0.35`，
所以它只能做提案，不能直接承担一命帧精确操作。

### 2.4 多关卡复用

- `src/fca/levels.py`
  - `LevelSpec`：`id / level / goal / goal_x / level_addr / expected_level / boot / advance_bits`
  - `load_levels()`：从 `configs/games.toml` 读取关卡序列
  - `LevelRunner`：逐关调用控制器；`one_life=True` 时掉命/未清关立即停止
- `src/fca/runner.py`
  - `python -m fca.runner --game supermario --levels 1-1 --one-life`
- 配置已加入 1-1、1-2：
  - 1-1：`goal_x=2900`
  - 1-2：`goal_x=0` 占位，尚未进入/测量

### 2.5 求解器、地图、TAS 分析

- `OneLifeSolver` 用内核 `probe` 在快照上尝试候选动作，选择不掉命且 x 最大的计划。
- 新增逐帧 `frame_hook`，可用于建地图/记录状态。
- `scripts/map_level.py` 已能由 solver 驱动建世界 tile 地图：
  - 文件：`data/level_maps/supermario_1-1.json`
  - 关键结果：`pipe_spans` 包含 `[1548, 1563]`
  - 求解器最终 `max_world_x≈1562`
- 公开 TAS 分析：
  - Rus_Lupus 版 1-1 FM2（4504 帧）回放 desync：`max=435, lives0=0`
  - 原始 SMB 1-1 FM3 头部：`length=1428`、`binary=1`、`romFilename Super Mario Bros.`
  - TAS 的 ROM MD5：`8e3630186e35d477231bf8fd50e54cdd`
  - 本机汉化 ROM MD5（去 iNES 头）：`9c1f8d9b87bcc769b252639bbe4c171a`
  - **不匹配**，公开 TAS 不能直接回放
  - fm3 二进制体下载不完整（1.8 MB / 3.0 MB），也未实现二进制解析器

---

## 3. 遗留问题

### P0：一命 1-1 未完成

- 卡点：world x≈1559，`pipe_spans=[1548,1563]`
- 60 个候选（基础跑跳、助跑距离、长按跳、两次跳、pipe-specific）全部失败
- 失败特征：除少数掉出屏幕的候选外，几乎全部 `lost_life=True`
- 当前判断：不是“再调一个参数”，而是**缺少对当前平台/管口高度的分支搜索**，
  或缺少一条与本机 ROM 对齐的教师轨迹

### P1：YOLO 数据缺口

- `pipe` 仅 14 个标签，mAP=0
- `item` 仅 4 个标签，mAP=0
- `goal`、`enemy_koopa` 无标签
- `coin` 伪标噪声已修，但需重训
- 需要跑到 1-1 后半段/1-2 采集 pipe、goal、koopa、item

### P1：Laya 一命能力

- 零样本置信度低，动作质量不足
- 3 Hz 延迟无法承担帧精确起跳
- 尚未做 M4 微调或行为克隆
- 当前定位：Laya 提案 + 规则/守卫执行

### P1：多关卡未闭环

- 1-1 未清，1-2 无法自然进入
- 1-2 `goal_x=0`，需要路线/地图
- `LevelRunner` 目前只接 solver，尚未把 Laya 提案接入并验证守卫

### P2：服务生命周期

- `smb-window` 多次 exit 137
- 无 OOM 记录；`mode=persist` 仍被清理
- 需要查 supervisor 的会话/输出/生命周期限制，或改成系统级 systemd 服务

### P2：工程/环境

- 两套 venv：`.venv`（3.12，感知/Laya）与 `.venv314`（3.14，nes-py 内核）
- ROM 不入库；模型/数据集不入库，需按脚本重建
- `data/yolo11/` 已加入 `.gitignore`

---

## 4. 下一步建议

按优先级：

1. **分支搜索**：保存 1548 前的完整快照，向前搜索“跳上管顶/从管顶跳”，
   不再用 150 帧 probe 盲试动作。
2. **教师轨迹**：公开视频/攻略抽帧，或找与本机 ROM checksum 一致的 TAS；
   只作路线参考，不直接把不匹配输入当回放。
3. **补 YOLO 数据**：1-1 后半段 + 1-2，重点 pipe/goal/koopa/item；
   coin 用去噪后数据重训。
4. **Laya 定位**：先做技能选择/风险判断，M4 微调后再谈直接动作。
5. **1-2 闭环**：1-1 通关后记录 1-2 的 `goal_x`，复用 `LevelRunner`。
6. **窗口服务**：改为可观测的 systemd/supervisor 配置，解决 137。

---

## 5. 复现命令

```bash
cd ~/workspace/fc-autoplayer
export PYTHONPATH=src
export LD_LIBRARY_PATH=~/miniforge3/lib/python3.12/site-packages/nvidia/cu13/lib:$LD_LIBRARY_PATH

# 测试
.venv/bin/python -m pytest -q

# 窗口（Laya + 10 类 YOLO）
.venv/bin/python scripts/watch_smb.py --game supermario

# 地图
.venv/bin/python scripts/map_level.py --frames 1700 --block-frames 80

# 一命求解/多关卡 runner
.venv/bin/python -m fca.solver --game supermario --max-frames 1700 --block-frames 80
.venv/bin/python -m fca.runner --game supermario --levels 1-1 --one-life

# 重新采集/训练（模型不入库）
.venv/bin/python scripts/collect_smb_dataset.py --frames 600 --out data/yolo11
.venv/bin/python scripts/train_yolo_smb.py \
  --data data/yolo11/dataset.yaml --epochs 3 --name smb11 \
  --target models/fc_smb11.pt
```

---

## 6. 相关文件

```text
configs/games.toml                  启动序列/关卡序列/地址
src/fca/kernel/                     L0 内核 client/worker/共享内存
src/fca/perceive/labels.py          SMB 10 类伪标注
src/fca/perceive/yolo.py            YOLO OpenVINO 封装/类别映射
src/fca/encode/state.py             Laya 状态编码
src/fca/decide/rules.py             快环规则
src/fca/decide/laya_client.py       Laya 单问/双问
src/fca/decide/slow_loop.py         SlowLoop / ActionLoop
src/fca/levels.py                   LevelSpec / LevelRunner
src/fca/solver.py                   一命快照求解器
src/fca/runner.py                   多关卡 CLI
scripts/watch_smb.py                实时窗口
scripts/map_level.py                世界 tile 地图
scripts/collect_smb_dataset.py      数据集采集
scripts/train_yolo_smb.py           训练/导出
scripts/replay_fm2.py               FM2 回放验证
docs/status.md                      本文档
```
