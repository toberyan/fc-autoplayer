# 新 ROM 后 1-2 / 1-3 卡关的实测分析

日期：2026-11-10。分析对象：当前工作区（包含未提交改动），新参考 ROM 为 `data/roms_reference/smb_world.nes`，payload MD5 `8e3630186e35d477231bf8fd50e54cdd`。

> 后续修复与验证见 `docs/new-rom-blockers-fixes-2026-11-10.md`：教师对齐已修正，
> 对齐后的 1-1/1-2 TAS 学生已在 FCEUX 零死亡清关；支撑检测与清关闸门已更新。

本分析轮次只新增诊断材料，未修改业务代码、既有路线、训练数据或模型。证据目录：`data/eval/diagnosis-new-rom-2026-11-10/`。

## 1. 最优先的问题：TAS 教师的状态与动作错位一帧

此前文档将“训练 99.94% / 99.95%，学生仍早死”解释为 TAS/glitch 不适合行为克隆。当前实测发现，在这个判断之前必须先修正教师对齐。

原导出脚本 `/tmp/export_ram.lua` 在 `emu.frameadvance()` 前写 RAM，没有把真实 `emu.framecount()` 一并写入。旧采样记录开头出现两次 frame=0；教师数据 X[0] 和 X[1] 也完全相同。随后将顺序 RAM 行与同序号 FM2 输入配对，导致状态与动作错位。

采用现有 `fceux_policy_bridge.py` 的同一段 Lua，保持 ROM、movie、起点和 savestate 切换方式不变，仅替换 Python 返回的动作，做六次对照：

| 关卡 / 起点 | 输入方式 | 结果 | 控制帧数 / 最远 wx |
|---|---|---|---|
| 1-1 / frame=200 | 正确 FM2[frame] | 清关、零死亡 | 1744 / 3267 |
| 1-1 / frame=200 | 提前一帧 FM2[frame+1] | 掉命 | 396 / 291 |
| 1-1 / frame=200 | 现有 TAS 学生 | 掉命 | 661 / 157 |
| 1-2 / frame=2443 | 正确 FM2[frame] | 清关、零死亡 | 2045 / 3266 |
| 1-2 / frame=2443 | 提前一帧 FM2[frame+1] | 掉命 | 472 / 173 |
| 1-2 / frame=2443 | 现有 TAS 学生 | 掉命 | 350 / 190 |

关键交叉验证：

- 桥的 frame=200 RAM 与教师 **X[201]** 逐字节相同，而非 X[200]；frame=2443 对应 **X[2444]**。
- 正确按键对照中，整个 1-1、1-2 的每个实测状态都与 **X[frame+1]** 逐字节一致。由此确认这两个区间应配对 `X[frame+1] → y[frame]`。
- 1-1 学生和提前一帧对照，都在控制第 16 步首次给错动作：frame=216 应输出 Right=128，却输出 0；第 17 步首次状态分歧。
- 1-2 两者都在控制第 42 步首次给错动作：frame=2485 应输出 0，却输出 Right=128；第 43 步首次状态分歧。

这说明现有学生首先复现了错位标签，而不是在正确教师上单纯欠拟合。99.95% 是对错误配对的训练拟合率，不能证明闭环正确。

证据：`bridge_audit.json`。正确按键仍是外部教师回放，不是模型通关；本轮未重训，不能保证对齐后即可完成 32 关。TAS 的精确时序和恢复数据覆盖仍须在对齐修正后的学生上重新评估。

建议重新导出明确的 `(actual_frame_id, RAM_before_action, actual_next_action)`，处理启动时 frame=0 重复，再分段训练。不要用固定数组行号代替模拟器帧号，也不要将本结论套用到采用动作前 RAM 逐帧采集的普通路线数据。

## 2. 1-2 的已清关文件实际没有清关

`data/routes/reference_1-2.json` 自报 `level_clear=true`，但从规范启动直接回放得到：

```json
{"level_clear":false,"life_lost":false,"frames":924,"end_x":1730,"max_x":1731}
```

末态 marker=2、x=169、y=176、scroll=1561，仍在地下 1-2。额外零输入等待 240 帧，marker 和位置不变。文件中的 true 不可信，不能当作完整教师或下一关前缀。

复现命令：

```bash
FCA_GAMES=configs/games_reference.toml PYTHONPATH=src \
  .venv314/bin/python -m fca.replay \
  --game supermario_reference --route data/routes/reference_1-2.json
```

局部档案的默认成功条件是“经过支撑认证且 wx>=1700”（`scripts/archive_search.py:107,257`）；这与命中清关 marker=3 不同。`/tmp/ref12_marker2.json` 的局部结果实际记录的是 `goal_x=1700`。无法仅凭现有文件确定谁把局部成功改成了 level_clear=true，但可确定清关产物没有经过有效的最终回放闸门。

证据：`reference12_replay.json`。

## 3. 支撑检测会把马里奥自身像素当平台

`src/fca/platform_phase.py:66` 在 `y+32 ±2`、玩家宽度范围内只要找到任意绿色/橙色像素就返回 true。橙色条件同样匹配马里奥身体、鞋子；检测范围没有排除角色，也没有要求平台顶面、横向连续性或相对运动。

实测新 ROM 普通 1-2 路线：

- 第 100 帧，玩家 x=112、y=85，计算 foot=117。检测到的橙色像素全部在 row=115，是角色自身像素。画面中最近的问号砖顶在约 y=144，玩家仍悬空，函数却返回 true。
- 第 698 帧，玩家仍在空中，`_verify_support(...,12)` 返回 true；12 帧中有 10 帧被判为接触，但玩家 y 从 123 经上升再下落到 129。画面与像素记录显示不能将这个结果解释为平台支撑。

`_verify_support` 只要求 12 帧中至少 7 帧命中色阈值（frames-5），不要求连续接触同一平台，因此假接触可以通过“稳定落脚”认证。

另一个确定的计数缺陷在 `scripts/archive_search.py:192-199`：长于 16 帧的宏只每 4 帧检测一次，其余帧直接令 `on_support=False` 并把累计 support 清零。因此长宏末态的 support 最大为 1，永远无法触发 `support>=5` 的认证；宏中间真正落脚的状态也没有保存。

证据：`false_support.json`、`support_audit.json` 及 `reference12_actual_f100.png` / `reference12_actual_f698.png`。后续应区分角色和支撑面，校准真实碰撞位置，用平台顶面/接触运动验证，而非继续扩大颜色匹配范围。

## 4. 搜索目标仍不适合平台接力

整关搜索的主排序仍是路径最远 x、当前 x、向前位移（`src/fca/search.py:548`）。dynamic 指纹补了玩家速度代理与升降方向，却没有移动平台的位置/运动方向。相同玩家状态、不同平台相位仍可能合并，等待与向左接上层平台也更容易被前沿分支挤掉。

档案虽然补了 OAM/画面相位，但队列和 reservoir 仍按 `(scroll,wx)` 优先（`scripts/archive_search.py:275`），并且支撑身份只是颜色与玩家 wx//32，不能稳定标识一个物理平台。错误支撑判定与横向优先共同使“最远点增长”不能可靠转化为“下一段可接续”。

旧 ROM 的 1-3/1611 锚点本轮复测：12 帧 hold 通过，零输入第 **145 帧扣命**，180 帧 hold 失败。它至多是需要及时接续的瞬态候选，不能用来证明已接通高柱；这也不证明该状态绝对不可恢复。

证据：`old13_audit.json`。此锚点属于旧中文 ROM，不是新参考 ROM 的 1-3 进度。

## 5. 新 ROM 的配置和模型覆盖没有完成迁移

- 默认加载仍是 `configs/games.toml`，其中 supermario 指向旧中文 ROM；新参考配置须显式通过 `FCA_GAMES=configs/games_reference.toml` 加载。
- `supermario_reference.levels` 只有 1-1、1-2。调用 `load_level_entry('supermario_reference','1-3')` 直接报未配置。该文件上部的 `supermario.levels` 1-3 属于另一个游戏键。
- campaign 清单仍引用旧 game / 旧权重；给 campaign 换 game 不会自动换模型。
- 新 ROM 已有普通路线学生只有 `reference_1-1_normal.npz`。1-2 有对齐错误的 TAS 学生；没有参考 ROM 的 1-3 学生权重。
- 模型文件没有绑定 ROM / 模拟器指纹，无法自动拒绝旧权重与新环境混用。

没有本次用户实际启动命令，不能断言用户最近某一次运行一定选错了配置；可以确认仓库默认入口尚未整体切到新 ROM。

## 6. 推荐的处理顺序

1. 首先修正 FCEUX 教师对齐，用相同 ROM、模拟器、真实帧号重导出；在同一桥上依次重训验证 1-1、1-2，再接 1-3。正确教师动作已验证可通过这两个关卡，没必要先因现有错误数据的结果放弃 TAS 主线。
2. 以独立实测回放决定清关产物是否晋级；纠正 reference_1-2 的误标，补齐参考 ROM 的关卡和 campaign 配置，给数据与模型记录 ROM/后端/帧语义。
3. 若继续 nes-py 普通路线主线，先修正支撑检测、长宏接触计数与中间接触快照，再优化平台相位搜索。不要在这些判据错误时继续单纯加大 beam。
4. 两条路线分别验收：FCEUX 教师在 FCEUX 上训练和评估；nes-py 普通教师在 nes-py 上训练和评估。新 ROM 与 TAS 匹配，不意味着 TAS 输入会自动在另一模拟器同步。

当前最有价值的下一项验证是“修正教师对齐后的 1-2 学生闭环”，而不是更大模型、更多整关搜索预算或再次换 ROM。
