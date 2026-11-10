# 参考 ROM 的画面控制与连续通关

日期：2026-11-10。目标：只从游戏画面决策，约 60 FPS 连续操作，局内不读 RAM、不回档、不重置。

## 当前结果：32/32 连续通关

参考 ROM / FCEUX 的第二轮运行已通过全部 32 关，并看到完整结局文字：

| 项目 | 第二轮实测 |
|---|---|
| 关卡 / 总帧数 | 32/32，67828 帧 |
| 时间 / 实际 FPS | 1130.468 秒，60.000 FPS |
| 推理 / 含截图传输的处理 p99 | 6.056 ms / 9.179 ms |
| 实际帧间隔 p99 | 16.789 ms |
| RAM / 存档恢复 / 电影加载 | 0 / 0 / 无 |
| 初始化 / 局内重置 | 一次开机初始化 / 0 |
| 未匹配画面 / 视觉死亡 / 关卡顺序错误 | 0 / 无 / 无 |
| 截止时间超时 | 3 次；软实时合格，硬实时零超时未达成 |

结果：`data/eval/visual-campaign-2026-11-10/memory_32_realtime_v2.json`。完整画面、按键、匹配距离与时间戳保存在同名 NPZ；最终画面为 `memory_32_v2_ending.png`。实际运行参数与 Lua 的检查记录为 `memory_32_v2_runtime_audit.json`。
逐帧录屏 NPZ（`memory_*.npz`，单文件 3–34 MB）不入库，按下方命令用同一 demo 与策略重建。

这项结果达成了**当前参考 ROM / 固定模拟器 / 已知示范路线**下的“只看画面、实时操作、不回档”。它没有证明未知路线恢复能力、跨 ROM 泛化或硬实时零抖动。

## 先前验证

FCEUX 2.6.5 / old PPU / NTSC 上，画面检索策略已从开机连续通过 1-1、1-2、1-3、1-4，出现 WORLD 2-1：

- 7939 帧，132.319 秒，平均 59.999 FPS。
- 未加载电影；RAM 读取 0，恢复存档 0，只有一次会话初始化。
- 每一帧实际画面都找到距离为 0 的示范画面，没有未知画面。
- 推理 p99 8.884 ms；181 次调度超时，因此不满足“所有帧均零超时”的更严格条件。
- 证据：`data/eval/visual-campaign-2026-11-10/memory_1-4_realtime.json` 与同名 NPZ。

第一轮全 32 关已从开机连续到达完整结局：**67828 帧 / 1130.469 秒 / 60.000 FPS**，只读画面、没有加载电影或回档。32 个关卡介绍依次出现，生命显示从 3 增加到 6；独立录制审计也通过。但是包含截图传输的处理 p99 为 **16.762 ms**，略高于 16.667 ms 的预算，因此 `realtime_compliant=false`，不能宣称完整性能验收已通过。

去除重复的缩图/灰度处理，并将数字识别限定到字形区域后，第二轮完整复测通过上述性能验收。第一轮原始结果保留，不修改验收阈值。

## 采用的方法

离线用已经校验过的 warpless TAS 在 **同一个 FCEUX 核心**采集画面与下一动作。数据包含 68318 条画面/动作示例，含最后 1200 帧零输入结局等待；首个实际帧号 0 有两条观察，保留两条以复现同一启动接口的语义。

运行时不打开 FM2，不加载教师 RAM，也不使用 FM2 帧号。`VisualMemory` 在上一次视觉匹配附近比较当前灰度画面，选择最接近的示例并执行其动作。相同画面用历史匹配位置消歧；找不到符合阈值的画面就松开按键，持续不认识则结束本次尝试。

这是依赖示范轨迹的视觉检索基线。当前结论限定于参考 ROM、固定模拟器和这条示范；对受击、改变开局时机、偏离路线后的恢复，尚无广泛验证。它可以作为后续视觉网络训练和纠错示范的教师，不能据此宣称跨 ROM 或跨游戏泛化。

采用同一核心避免了继续逐关修补跨模拟器 TAS 相位差。原 nes-py 的路线链仍只保留已验收的前三关，不能把 FCEUX 的结果写进 nes-py 的 chain。

## 如何验收

`play_screen.py` 从新进程开机启动，控制器只能拿到 RGB 画面。传输层的模拟器帧号只用于离线采集定位，不进入在线策略。正式入口拒绝离线电影采集源。

- 关卡：从画面上的 8×8 数字读取 WORLD / level；必须依次看到全部 32 个关卡介绍。
- 死亡：已经进入游戏后再次出现相同关卡介绍会锁存失败；介绍卡上的生命数字也会记录。
- 最终通关：必须看到完整结局文字，包含 YOUR QUEST IS OVER，并且已经依序看到 32 关。普通城堡的 THANK YOU MARIO 不满足条件。
- 实时性：报告实际 FPS、推理 p99、含截图传输的处理 p99、帧间隔 p99 和全部截止时间超时次数。`realtime_compliant` 表示平均 FPS 与 60 相差不超过 0.5，且处理 p99 不超过 16.667 ms；`strict_deadline_compliant` 另要求零截止时间超时。加速测试不计为实时合格。
- 回档：传输没有 RAM / savestate API；开机后再次 reset 会报错。模拟器以 `--no-config 1 --loadstate 10 --savestate 10 --periodicsaves 0` 启动，其中大于 9 的槽位按 FCEUX CLI 定义关闭自动载入/保存。

## 复现

在仓库根目录执行。当前机器已经保存所需本地运行时和数据；ROM、运行时、模型数据不进入 Git。

### 打开游戏界面并实时自动游玩

```bash
cd /home/toberyan/workspace/fc-autoplayer
./scripts/play_reference.sh
```

脚本自动打开 3 倍大小的 FCEUX 游戏窗口，载入参考 ROM，从开机开始按 Start 并自动游玩，默认按 60 FPS 运行。无需手动打开模拟器或加载电影。`Ctrl+C` 停止并关闭游戏窗口；也可以直接关闭游戏窗口。

正常通关或达到帧数上限后自动退出，在 `runs/visual-日期时间-进程号/` 保存 `result.json` 与 `result.npz`。手动提前停止不生成完整验收结果。启动脚本可从任意目录用绝对路径调用，会自动切到仓库目录。

```bash
# 无窗口运行；--headless 放在第一个参数位置
./scripts/play_reference.sh --headless
# 只演示 20 秒，达到帧数上限后退出；该结果不算通关
./scripts/play_reference.sh --max-frames 1200
```

有窗口模式已实测 1200 帧 / 20.000 秒 / 60 FPS，处理 p99 10.845 ms，视觉匹配全程为零距离。它复用同一视觉策略；上文完整 32 关的验收采用无窗口模式。相关视觉测试 15 项通过。

### 底层入口

以下命令默认无窗口；需要界面时加 `--show`（仅 FCEUX 后端支持）：

```bash
FCA_GAMES=configs/games_reference.toml PYTHONPATH=src OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -u scripts/play_screen.py \
  --policy memory --backend fceux \
  --model data/local_policy/reference_fceux_vision_ending.npz \
  --events data/local_policy/reference_fceux_32_events.npz \
  --smb-font data/local_policy/reference_smb_screen_font.npz \
  --max-frames 70000 \
  --out data/eval/visual-campaign-2026-11-10/memory_32_repeat.json
```

默认运行时位于 `.cache/runtime/fceux` 与 `.cache/runtime/lua51`，可用 `FCA_FCEUX` / `FCA_FCEUX_LUA_LIB` 指定其他安装。ROM payload MD5 为 `8e3630186e35d477231bf8fd50e54cdd`。二进制、电影 SHA256 和数据语义见 `offline_dataset_provenance.json`。

重新采集示范和生成视觉验收素材：

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/collect_fceux_vision.py \
  --movie data/demos/reference/happylee_mars608-smb-warpless.fm2 \
  --tail-frames 1200 --out data/local_policy/reference_fceux_vision_ending.npz
PYTHONPATH=src .venv/bin/python scripts/build_visual_assets.py \
  --screens data/local_policy/reference_fceux_vision_ending_screens.npz
```

电影仅在这一步离线采集时使用，不是正式通关证据。

保存记录后的独立复核：

```bash
PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/audit_visual_recording.py \
  --report data/eval/visual-campaign-2026-11-10/memory_32_realtime_v2.json \
  --recording data/eval/visual-campaign-2026-11-10/memory_32_realtime_v2.npz \
  --memory data/local_policy/reference_fceux_vision_ending.npz \
  --font data/local_policy/reference_smb_screen_font.npz \
  --events data/local_policy/reference_fceux_32_events.npz \
  --out data/eval/visual-campaign-2026-11-10/memory_32_v2_recording_audit.json
```

该复核逐帧检查保存的画面/动作确实对应视觉匹配结果，并从录制的 RGB 缩略图独立解码 32 个介绍卡数字，再核对原分辨率的最后一帧结局文字。

代码回归：`PYTHONPATH=src OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q` → **313 passed**。合成环境会在访问 RAM、恢复存档或局中重置时直接让测试失败；另有意外关卡、死亡重进关、结局误判、未知画面与处理速度不足的负例。

## 本轮失败记录与修正

1. nes-py 1-4：修复局部搜索的快照恢复/动作重复执行、压缩段回退截断、意外 marker 假成功与未验收候选晋级。修复后局部搜索仍失败；六个受击前位置 × 33 个等待时长共 198 条分支也未清关。相关日志保留在本目录的证据目录。
2. 旧 `reference_1-4.json`：自报清关，独立实测实际掉命、最大 wx=2242、终点 wx=40、marker=4。已备份原文件并更正假成功标记；它不属于通过的路线链。
3. CNN 1-1：训练拟合不等于闭环成功。实际画面运行在第 844 帧死亡。早期模板错误地把死亡后的 WORLD 1-1 识别成 WORLD 1-2，相关两份结果已标为 `invalid_event_detector`；修正 ROI、阈值并加入区分关卡数字的负例后，确认失败。
4. 离线回放器：`end_x` 改为实际末态位置，死亡检测逐帧锁存，覆盖先加命再掉命的情况。

证据目录：`data/eval/visual-campaign-2026-11-10/`。原有其他工作区改动保留，未提交或推送。
