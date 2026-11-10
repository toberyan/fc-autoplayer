# 新 ROM 卡关修复记录（教师对齐 / 支撑检测 / 清关口径）

日期：2026-11-10。对应分析：`docs/new-rom-blockers-analysis-2026-11-10.md`。
本轮修改了教师数据、TAS 学生、支撑检测和清关闸门；没有把旧 ROM 的 1-3
探索进度当作新 ROM 成果。

## 1. TAS 教师对齐已修正

旧数据 `data/local_policy/smb_world_tas_teacher.npz` 的 `(X[i], y[i])` 实际是
“frame=i-1 的 RAM + frame=i 的动作”。按 bridge 逐字节对照确认的映射重建：

```text
X_new[j] = X_old[j + 1]
y_new[j] = y_old[j]      # 在 frame=j 执行，产生 frame=j+1 的状态
frame_new[j] = j         # RAM 状态所在的真实模拟器帧号
prev_action_new[j] = y_new[j - 1]
```

新脚本 `scripts/fix_tas_teacher_alignment.py` 在写出前用三个 marker 锚点自检：

| 锚点 | 旧下标 | 修正后 frame | marker |
|---|---:|---:|---|
| 1-1 清关 | 1945 | 1944 | 0→1 |
| 1-2 起点 | 2444 | 2443 | 1→2 |
| 1-2 清关 | 4489 | 4488 | 2→3 |
| 1-3 清关 | 6229 | 6228 | 3→4 |

产物：

| 文件 | 行数 | 真实帧范围 |
|---|---:|---|
| `data/local_policy/smb_world_tas_teacher_aligned.npz` | 67116 | 0–67115 |
| `data/local_policy/smb_world_tas_teacher_1-1_aligned.npz` | 1745 | 200–1944 |
| `data/local_policy/smb_world_tas_teacher_1-2_aligned.npz` | 2046 | 2443–4488 |
| `data/local_policy/smb_world_tas_teacher_1-3_aligned.npz` | 1741 | 4488–6228 |

审计文件：`data/eval/diagnosis-new-rom-2026-11-10/teacher_realign.json`。
原始文件保持不动，避免覆盖证据；新数据带 `meta_frame_semantics`。

## 2. 对齐后的 TAS 学生在 FCEUX 闭环通关

训练命令（`.venv`，scikit-learn；输入 2048 维 RAM，输出 8 bit 按键）：

```bash
PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \
  --data data/local_policy/smb_world_tas_teacher_1-1_aligned.npz \
  --out models/smb_world_1-1_tas_aligned.npz --max-iter 800 --seed 0
PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \
  --data data/local_policy/smb_world_tas_teacher_1-2_aligned.npz \
  --out models/smb_world_1-2_tas_aligned.npz --max-iter 800 --seed 0
# 1-3 的 256/128 版本（99.77%）闭环失败；最终通过的是 512/256 版本：
PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \
  --data data/local_policy/smb_world_tas_teacher_1-3_aligned.npz \
  --out models/smb_world_1-3_tas_aligned_big.npz \
  --hidden 512 256 --max-iter 2000 --n-iter-no-change 120 --seed 1
```

训练脚本现支持 `--rom-md5/--backend/--frame-semantics`。本轮模型先按上述参数
训练，再用这三个字段补齐 provenance（权重未变）；新模型应训练时直接写入。

1-1：1745 样本，训练准确率 1.0000（337 iter）；1-2：2046 样本，
训练准确率 1.0000（254 iter）。日志在
`data/eval/diagnosis-new-rom-2026-11-10/train_1-*_aligned.log`。

FCEUX bridge 从教师对应帧接管，模型逐帧给动作：

| 关卡 | 起点 frame | 结果 | 控制帧数 | 最远 wx | 证据 |
|---|---:|---|---:|---:|---|
| 1-1 | 200 | 清关、零死亡 | 1744 | 3267 | `bridge_1-1_aligned.json` |
| 1-2 | 2443 | 清关、零死亡 | 2045 | 3266 | `bridge_1-2_aligned.json` |
| 1-3 | 4488 | 清关、零死亡（512/256 模型） | 1740 | 3266 | `bridge_1-3_aligned_big.json` |

1-3 的 1741 样本、256/128 模型训练准确率 99.77%（4 个错帧：frame
4686/4687 在 wx≈80，frame 5611/5636 在 wx≈2035）。该模型在 bridge 中跑到
关底又回卷到 wx=402，未触发 marker=4；说明少量错帧就足以错过 1-3 的出口。
改用 512/256、2000 iter 后训练准确率 1.0000，bridge 从 frame=4488 零死亡
清关（1740 帧，end_wx=2418）。这是“训练准确率不是闭环证据”的正面反例：
容量/优化到 100% 后仍需独立 bridge 验收。

1-1、1-2、1-3 的结果直接反驳了“TAS 太难、模型学不会”的旧结论：错位标签
修正后，同一桥、同一 ROM、同一 savestate 切换方式，三关都能零死亡清关。
训练准确率仍然是拟合指标，真正的验收是上面的闭环结果。

模型已写入 provenance：`rom_md5=8e3630…cdd`、`backend=FCEUX 2.6.5 / …fm2`、
`frame_semantics=state frame f, action applied on f`。bridge 启动前用
`fca.route.rom_md5` 校验；声明了不同 ROM 的模型直接拒绝运行。老模型没有该
字段时返回 `unverified`，保持兼容。复验结果见
`bridge_1-*_aligned_provenance.json`，三关均为 `provenance=match`。

## 3. 支撑检测不再认马里奥自己

`src/fca/platform_phase.py` 的 `foot_support` / `support_id` 改为：

1. **模拟器接地状态优先**：SMB `$001D == 0` 才可能接地；空中直接返回 false。
   这消除了“马里奥橙色像素在脚底附近命中”的根因。
2. **像素只检查脚底及以下**：`foot = y + height`，不再看 `foot ± tol` 中脚
   上方的行；马里奥自身像素在 `y..foot-1`。
3. **要求平台顶面 + 实体 + 横向连续**：至少 8 px 连续平台色，下一行仍是实体；
   纯绿色山丘因为没有“顶面边界”被拒绝；土黄地面顶面允许绿色背景山丘。
4. **身份固定为 3 元组** `(颜色, world 桶, 顶行)`，不再有两种元组长度。

`scripts/archive_search.py` 的 `_verify_support` 现在要求：

- 生命不降；
- 最长连续接地段 ≥ `frames - 2`；
- 末帧仍接地；
- 接地期间平台颜色一致（`grounded` 作为遮挡时的通配身份）。

长宏也不再每 4 帧抽查一次、其余帧强制 `on_support=False`；现在每帧读取
`$001D`，因此长宏末态可以正常达到 `support >= 5` 并触发落地认证。

回归测试：`tests/test_platform_phase.py` 11 项通过，包含
“脚上方橙色自身像素不算支撑”“绿色山丘不算平台”“只有一行颜色不算平台”
“grounded 标志优先”等用例。

旧 ROM 的 1-3/1611 锚点用新闸门复测（`old13_anchor_new_support.log`）：
`archive_search` 直接以退出码 2 拒绝 “entry not certified by hold”，不再
重复“12 帧 hold 通过、零输入第 145 帧掉命”的假锚点。

## 4. 1-2 的“假清关”已纠正

`data/routes/reference_1-2.json` 的 `level_clear` 已从 `true` 改为 `false`；
`fca.replay` 现在会在 route 自报值与本次实测不一致时显式写 stderr，并以实测
决定退出码。复现实测：

```bash
FCA_GAMES=configs/games_reference.toml PYTHONPATH=src \
  .venv314/bin/python -m fca.replay \
  --game supermario_reference --route data/routes/reference_1-2.json
```

输出：

```json
{"level_clear":false,"life_lost":false,"frames":924,"end_x":1730,"max_x":1731}
```

退出码 1。该文件现在只表示“1-2 前缀推进到 wx=1730”，不再表示整关完成。
新增测试 `test_declared_clear_true_cannot_override_measured_false` 固定这一口径。

## 5. 配置迁移

- `configs/games_reference.toml`：删除不属于本文件 game 键的
  `[[supermario.levels]]` 旧块（它们让 1-3 看起来“已配置”，实际属于另一个
  game 键）；保留 `supermario_reference` 的 1-1/1-2。
- 新增 `configs/campaigns/reference_1-1.json`：新 ROM + 已验证的普通 1-1
  学生 `models/reference_1-1_normal.npz`。campaign 不再只能引用旧 ROM。
  `play_campaign --strict` 实测 2088 帧清关、生命 2→2、stale/skipped=0。
  证据 `campaign_reference_1-1.log`。
- 1-2 正常路线已清关并提升为 `reference_1-2.json`（2535 帧，marker 3）；
  采集 2535 帧训练 `models/reference_1-2_normal.npz`（训练准确率 99.96%），
  新增 `configs/campaigns/reference_1-1_1-2.json`。`play_campaign --strict`
  实测 4623 帧（1-1 2088 + 1-2 2535）、生命 2→2、stale/skipped=0、两关都
  `clear=true`。证据 `campaign_reference_1-1_1-2.log`。
- `configs/games_reference.toml` 新增 1-3 的 `prefix=reference_1-2.json`、
  `start_marker=3`、`target_level=4`。1-3 普通路线/学生仍在搜索与验证。
  TAS 1-3 链路与 nes-py 普通路线链路分开验收，不能互相冒充。
- 默认 `configs/games.toml` 仍是旧 ROM；新参考 ROM 通过
  `FCA_GAMES=configs/games_reference.toml` 显式加载。这是保留旧路线兼容性的
  有意选择，不是“已迁移完成”。

## 6. 仍存在的阻塞

1. 1-2 正常路线已完成：旧的 600 秒 archive 搜索仍停在 wx≈2024，但
   `scripts/guided_search.py` 用同 ROM 的 TAS 状态轨迹作为软目标后，从 1-2
   起点搜出 2535 帧零死亡清关路线（marker 3，end_x=3266）。`reference_1-2.json`
   已提升为该清关路线；旧的 wx=1730 部分路线保留为
   `reference_1-2_partial_1730.json`。关键修正是把 B(0x02)/A(0x01)/A+B(0x03)
   加入动作集，并保留 30% 进度分支与平台相位多样性；纯 pmax 会追右侧边缘
   掉坑，纯 guide 会收敛在平台上不动。
2. 1-3 的 `level`/`prefix` 已加入 `configs/games_reference.toml`，并构造了
   `reference_1-3_entry.json`（前缀=1-1+1-2+等待到 marker=3/x=40/y=176）。
   普通路线 guided search 能沿 TAS 1-3 轨迹到 wx≈893，但在移动升降平台的
   相位切换处停滞（相位感知引导同样停在 893）；尚未清关，不能算完成。FCEUX TAS 1-3 链路已经通过
   （512/256 学生），但它不是 nes-py 普通路线，不能互相冒充。
3. 支撑检测的像素回退仍依赖 SMB 调色板；`$001D` 是 SMB 专用地址，其他游戏
   需要显式配置或走各自的接地判据。
4. 已为对齐模型和 `reference_1-1_normal.npz` 写入 `rom_md5/backend/
   frame_semantics`；bridge 会拒绝声明了不同 ROM 的模型。未声明元数据的老
   模型仍返回 `unverified`（兼容），换 ROM 时仍需人工确认这些权重。

## 7. 复现与验收清单

```bash
# 1) 教师对齐（幂等）
.venv314/bin/python scripts/fix_tas_teacher_alignment.py \
  --data data/local_policy/smb_world_tas_teacher.npz \
  --out data/local_policy/smb_world_tas_teacher_aligned.npz \
  --range 1-1:200:1944 --range 1-2:2443:4488 --range 1-3:4488:6228 \
  --audit-out data/eval/diagnosis-new-rom-2026-11-10/teacher_realign.json

# 2) 支撑/回放单测
.venv/bin/python -m pytest -q tests/test_platform_phase.py tests/test_route_replay.py

# 3) FCEUX 学生闭环（bridge 会先校验模型声明的 ROM md5）
PYTHONPATH=src .venv314/bin/python scripts/fceux_policy_bridge.py \
  --model models/smb_world_1-1_tas_aligned.npz --start-frame 200 --max-frames 2400 --target-level 1
PYTHONPATH=src .venv314/bin/python scripts/fceux_policy_bridge.py \
  --model models/smb_world_1-2_tas_aligned.npz --start-frame 2443 --max-frames 2400 --target-level 3
PYTHONPATH=src .venv314/bin/python scripts/fceux_policy_bridge.py \
  --model models/smb_world_1-3_tas_aligned_big.npz --start-frame 4488 --max-frames 2600 --target-level 4

# 4) 清关产物必须独立回放
FCA_GAMES=configs/games_reference.toml PYTHONPATH=src \
  .venv314/bin/python -m fca.replay --game supermario_reference \
  --route data/routes/reference_1-2.json
```

## 8. 结论

- 教师错位是根因，已在数据和模型两层修正；1-1、1-2、1-3 的 TAS 学生现在
  都能在 FCEUX 上零死亡清关（1-3 需要 512/256 容量）。
- “99.95% 训练准确率”不是闭环正确性的证据；清关必须由独立回放的 marker
  变化决定。
- 支撑检测已从“脚底附近有颜色”改为“模拟器接地 + 脚下方平台顶面/实体/
  连续性”，假落脚和长宏 support 计数缺陷都已修复并有回归测试。
- 1-2 正常路线已完成（2535 帧清关）；1-3 普通链路正在用 TAS 1-3 轨迹引导
  搜索。搜索已从“单纯 pmax/加大 beam”改为“TAS 状态软目标 + 进度/相位
  多样性”，这是 1-2 能清关的关键。
