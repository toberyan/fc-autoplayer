# 匹配 ROM 的 32 关 TAS 教师验证（2026-11-09）

状态：教师验证通过；学生模型尚未训练，不代表 32 关已由端侧模型完成。

> **2026-11-10 更正**：本文“TAS 学生 1-1/1-2 失败”的结论来自教师状态与动作
> 错位一帧的旧数据。按 `X[frame+1] → y[frame]` 对齐后，1-1/1-2 学生已在同一
> FCEUX 环境零死亡清关；1-3 仍未通过 marker=4。详见
> `docs/new-rom-blockers-fixes-2026-11-10.md`。下面保留原始失败记录作为对照。

## 匹配 ROM

- 本地路径：`data/roms_reference/smb_world.nes`
- payload MD5：`8e3630186e35d477231bf8fd50e54cdd`
- 与 TAS 头 `romChecksum base64:jjYwGG411HcjG/j9UOVM3Q==` 完全一致。
- 本机原有 667 个 NES 均不匹配；该 ROM 从公开归档取得，仅用于本地回放/教师验证。

## TAS 与模拟器

- Movie：`happylee_mars608-smb-warpless.fm2`（TASVideos #3728M）。
- 原模拟器：FCEUX 2.2.1；本地用便携 FCEUX 2.6.5（`/tmp/fceux_portable`）。
- TAS 在 **nes-py** 上仍 desync（1-1 即掉命，marker 0），说明瓶颈是模拟器核心，
  不是 ROM；在 FCEUX 上同步。

## 全流程验证

`FCEUX + 匹配 ROM + FM2`，Lua 以 maximum 速度逐帧读取
`$03AD/$03B8/$071C/$071A/$075A/$075F/$0760`：

| 项目 | 结果 |
|---|---|
| 总帧数 | 67117 |
| 最终 marker | 115 |
| 最终生命 | 5 |
| 生命下降次数 | **0**（2→3→4→5，仅增加） |
| 最终 max_wx | 6114 |
| 事件记录 | `data/eval/reference-tas-2026-11-09/events.jsonl` |

marker 序列包含 0/1、2/3、3/4、16/17、18/19、20…32…48…64…80…96…
112/113/114/115；世界/城堡关的 marker 不是每关唯一编号，教师分段必须结合
真实关卡事件，不能只按 marker 差 1。

## 结论与边界

- 这是项目第一次获得**完整 32 关、零死亡**的参考 ROM 教师，解决了此前
  “1-3 教师不存在”的前提。
- 它不是端侧模型通关证据：TAS 仍是外部输入；尚未采集/训练学生，也没有
  在参考 ROM 上做实时模型闭环。
- 中文 hack（`data/roms_reference` 之外的原始目标 ROM）仍为 2/32；参考 ROM
  的 TAS 不能直接迁移到 hack 的 nes-py 运行（ROM/模拟器均不同）。

## 下一步

1. 用 FCEUX Lua 从该 TAS 导出逐帧 RAM/按键/关卡事件，形成参考 ROM 教师数据。
2. 按关卡/机制切分，训练参考 ROM 的学生策略；先做 1-1→1-3 的闭环对照。
3. 决定部署后端：FCEUX + 本地推理接口，或把参考 ROM 的教师路线迁移到
   nes-py 可复现的等价路线；不能假定 TAS 按键在 nes-py 上逐帧有效。
4. 学生连续 32 关验收前，不宣称端侧模型完成 32 关。

## 学生 1-1 的最小闭环（FCEUX 桥）

- 教师数据：`data/local_policy/smb_world_tas_teacher.npz`（67117 帧）。
- 1-1 子集：帧 200–1944，训练 `models/smb_world_1-1_tas.npz`；
  训练准确率 99.94%。
- FCEUX↔Python 桥 `scripts/fceux_policy_bridge.py`：TAS 到第 200 帧，
  `movie.stop()` + 内存 savestate，之后所有按键由本地模型逐帧给出。
- 闭环结果：`data/eval/reference-tas-2026-11-09/student_1-1_tas.json`
  —— `clear=false, life_lost=true, frames=661, max_wx=157`。

结论：TAS 是速通/glitch 教师，行为克隆在第一个难点就出现分布偏移并掉命；
教师有效不等于学生可吸收。下一阶段必须先获得**普通路线**的 1-1 教师或
DAgger 恢复数据，不能把 TAS 教师当成学生通关证据。

## 参考 ROM 普通 1-1 学生（同环境）

TAS 学生失败后，改在参考 ROM/nes-py 上生成普通 1-1 教师：

- 教师路线 `data/routes/reference_1-1.json`：2088 帧，end_x=3266，自回放清关。
- 学生 `models/reference_1-1_normal.npz`：采集 2088 帧，训练准确率 100%。
- `play_local --strict`：2088 帧清关，生命 2→2，stale/skipped=0。

这说明“同环境普通教师 → 学生闭环”可行；TAS 的速通/glitch 路线不适合
直接行为克隆。1-2/1-3 继续按同一流程推进。

## 参考 ROM 1-2 进展

- 1-1 学生 strict 清关后，1-2 以 `data/routes/reference_1-1.json` 为前缀搜索。
- 初始 y 判死在 x≈877 全灭；`death_mode=lives` + frontier/backoff 后推进到
  **x≈1318**；beam 512、12 分钟后到 **x≈1443**
  （frontier `data/routes/reference_1-2_frontier4.json`）；marker 档案继续到
  **best_wx≈2020**（best_landing 1831），仍未 marker=3。最新最佳分支
  `/tmp/ref12_route3.json` 的 12 帧支撑复认证失败，不能作为稳定入口。
- 1-2 TAS 教师学生对照也在 frame 350、wx≈190 掉命，不能直接 BC。
- 1-2 尚未生成普通教师/学生；当前参考 ROM 学生覆盖仍只有 1-1。

## 1-2 TAS 学生对照

从教师数据帧 2443–4488 训练 `models/smb_world_1-2_tas.npz`（2046 帧，
训练 99.95%），FCEUX 桥从 1-2 起点闭环：
`clear=false, life_lost=true, frames=350, max_wx=190`。
TAS 的 1-2 同样不适合直接行为克隆；继续走普通路线教师。

## 1-2 档案续搜（不稳定入口）

最新最佳分支 `/tmp/ref12_route3.json` 未通过 12 帧 hold 复认证；为继续教师
搜索，档案新增 `--allow-unstable-entry`：未认证入口只作为离线探索锚点，
不记为稳定落点或完成证据。当前从该分支（best_wx≈2020）继续搜 marker=3。

## 1-2 x≈2020 现场

稳定支撑分支的末态：`x=168,y=176,scroll=1456,wx=1624`，画面是 1-2 地下
的 Piranha Plant 管道与 Goomba 段；marker 仍为 2。档案 best_wx≈2020 的
状态不是稳定支撑，不能作为 1-2 出口。1-2 仍缺普通教师/学生。
