# FC 自动玩家：当前成果与遗留问题

> **2026-11-10 视觉主线（最新）**：FCEUX 同核心视觉示范检索已从开机实时连续通过
> **32/32 关**，67828 帧 / 1130.468 秒 / 60 FPS，处理 p99 9.179 ms，未加载电影、
> 未读 RAM、未回档。32 个关卡介绍与完整结局均从画面验收，当前代码测试 **313 passed**。
> 有 3 次调度超时，满足平均 60 Hz / 处理 p99 一帧以内的软实时口径，未达到硬实时零超时。
> 方法、限制与复现命令见
> [画面控制与连续通关](visual-reference-32-2026-11-10.md)。下方“1-4 卡点”描述的是
> nes-py 的跨模拟器路线迁移，不等于当前 FCEUX 视觉路线的进度。

- 日期：2026-10-25
- 代码基线：`a45e9a8 feat: add multi-class perception and reusable level runner`
- 文档基线：`69b0c89 docs: add current status and remaining blockers`
- 当前工作区：P0 修复（候选过滤、OAM 一致、清关证据、动作过期）尚未提交
- 目标机器：ThinkBook X G2，Ultra 9 285H，16 核，无独显，Deepin 25
- 验证：`pytest -q` → **286 passed**

> **2026-11-10 TAS 跟踪路线法（本轮，当前）**：确认对齐后的 TAS 输入可以在
> nes-py 上**逐帧复现**（`y[j]` 把状态从 `j-1` 推到 `j`；从 1-1 起点 j=195
> 回放 1744 帧，`(x,y,scroll)` 全程一致）。据此新增
> `scripts/tas_chain.py`：每关“按 0 等到与 TAS 起点状态对齐 → 逐帧执行 TAS
> 输入 → 漂移时局部重同步 → 区域切换帧跳过判定 → 清关后独立回放验收”，
> 并把整轮前缀/关卡号/marker 写进 `data/routes/reference_chain.json`。
> 已用该法重建 **1-1：1754 帧零死亡清关**（独立回放验证）；1-3 用 TAS 回放生成 1588 帧零死亡清关路线，学生
> `models/reference_1-3_normal.npz`（512/256，训练 100%）在
> `scripts/eval_level_model.py` 闭环 1588 帧零死亡、marker=4。
> 新增 `scripts/build_reference_model.sh`：一行命令完成单关“采集→训练→闭环”。
> 1-2 的 TAS 回放在 wx≈2656 的侧管口因半像素差异被判进侧管（scroll 归零），
> 需要靠进度搜索换路径；1-4 尾段（Bowser 桥）实测 TAS 不可复现：教师是
> **火力马里奥**（`$0756=2`，1-3 变大 + 1-4 内吃火力花），小马里奥必死在
> Bowser 前。对齐口径已把 `$0756` 纳入状态距离（位置相同但形态不同会被劣后）。
> 三关（1-1/1-2/1-3）在 60 Hz 内核上连跑 `play_campaign --strict` 实测
> **5877 帧、生命 2→2、stale=0、skipped=0**，每关 clear，证据
> `data/eval/campaign-2026-11-10/reference_1-1_1-3_strict.json`。
> 1-4 的 Bowser 尾段仍是卡点：教师是火力马里奥（1-3 吃蘑菇变大、1-4 内吃
> 火力花），且升降台相位在亚像素差异下会被放大成 40px，TAS 输入不可复现。
> 细节与失败模式见 `docs/tas-route-chain-2026-11-10.md`。

> **2026-11-10 教师对齐修正（当前）**：TAS 教师 `(X[i], y[i])` 的状态与动作
> 错位一帧；按 `X_new[j]=X_old[j+1]`、`y_new[j]=y_old[j]` 重建后，1-1/1-2/1-3
> 学生对同一 FCEUX 环境零死亡清关（1-1 1744 帧、1-2 2045 帧、1-3 1740 帧，
> 最远 wx 3266/3267）。1-3 需要 512/256 容量；256/128 会在 wx≈2035 失步。
> `foot_support` 改用 `$001D` 接地状态为主判据并只检查脚下方；旧 ROM
> 1-3/1611 假锚点已被新闸门拒绝（entry not certified by hold）。
> `reference_1-2.json` 的假 `level_clear=true` 已改为 false，回放自报/实测
> 不一致会显式报错。
> 1-2 普通路线已用 TAS 状态引导搜索完成：2535 帧零死亡清关、marker=3、
> end_x=3266，`reference_1-2.json` 已提升为该清关路线。关键修正是加入
> B(0x02)/A(0x01)/A+B(0x03) 动作、保留进度分支和平台相位多样性。
> 1-2 普通学生 `reference_1-2_normal.npz` 训练 99.96%；
> `play_campaign --strict` 实测 4623 帧连续清 1-1+1-2、生命 2→2、
> stale/skipped=0。1-3 普通链路已加入配置/前缀并用 TAS 1-3 轨迹引导搜索，
> 能到 wx≈893，但移动升降平台的相位切换处仍停滞，尚未 marker=4。
> 模型已写入 ROM/后端/帧语义 provenance，bridge 启动前拒绝 ROM 不匹配的
> 权重。新增 `configs/campaigns/reference_1-1.json`，`play_campaign --strict`
> 实测 2088 帧清关、stale/skipped=0。
> 证据：`docs/new-rom-blockers-fixes-2026-11-10.md`、
> `data/eval/diagnosis-new-rom-2026-11-10/`。

> **2026-11-08 更新**：本地 MLP 策略（`scripts/play_local.py`）已在 60 Hz 内核上
> 闭环一命通关 1-1：专家轨迹模型 2046 帧、0 掉命；扰动增广模型 2067 帧、0 掉命，
> 24 个单帧扰动回归中 17 个仍清关。推理 p50 0.7~1.0 ms / p99 1.9~3.3 ms。
> `scripts/play_campaign.py` 已支持同内核跨关切换（1-1 单关 campaign 验证通过）；
> 1-2 的 `search_level(goal_x=-1, target_level=3)` 卡在 x≈2321~2331 的坑/移动平台，
> 需要更强的教师，暂未生成 1-2 模型。训练链路见 README 的“本地模型实时操作”。
> 下文“1-1 未完成”是 2026-10-25 的历史结论。

> **2026-11-08 P0/P1 修正（当前）**：动作契约已修正并回归：Down=`0x20`、
> Down+Right=`0xA0`（`0x04` 是 Select）；`scripts/replay_fm2.py` 不再把
> `Button` 位序号直接 OR 成掩码。全量测试（不含硬件加速）245 passed。
>
> **1-2 的出口不是“站在短管顶上按 Down”。** 目标 ROM 实测：短管在 y≈128
> 有一个朝左的侧向开口；从短管顶跳下到 y≈128 的台阶，按住 Right 走进开口，
> 会进入旗杆所在的 above-ground 区域。该区域约需 518 帧完成降旗/走向城堡，
> marker 才从 2 变 3。旧结论“x≈2674 的高平台/旗杆顶触发不了”实际是搜索停
> 在**侧管入口上方**，随后又跳进了 warp zone（marker 仍为 2）。
>
> 新的 1-2 教师路线已落盘并自回放验证：
> `data/routes/supermario_1-2.json`，`fca.replay` 输出
> `{"level_clear":true,"life_lost":false,"frames":2890,"end_x":3266}`。
> 路线包含 1-1 前置、侧管入口和 518 帧过场；`configs/games.toml` 的
> 1-2 actions 保留 Down/Down+Right 供蹲滑/下管机制使用。
>
> 启动阶段已可全部由模型产生按键：`models/fc_smb_boot_policy.npz`（二分类
> MLP，`LocalPolicy` 已支持 sklearn 单 logit 输出）在 reset 后第 32/33 帧
> 输出 Start；`scripts/verify_boot_route.py` 验证 1-1→1-2 过场 576 帧全部输出 0
> 并到达 marker=2 起点。内核实时入口改为原子 boot plan：Start 模型给出后把
> `[Start,2]+[0,178]` 绑定观察帧并 `pause_at_end`，精确停在 Start+180，
> `play_local --strict` 实测 2044 帧清关、stale/skipped=0。多偏移 bootrobust
> 模型（0..8 帧混合）实测闭环失败，不作为部署权重。60 Hz 内核 campaign
> `configs/campaigns/supermario_w1.json` 严格实测：
> `{"campaign_clear":true,...,"frames":4852,"stale":0,"skipped":0,
> "levels":[1-1 2044 帧, 1-2 2808 帧]}`，生命 2→2；证据
> `data/eval/campaign-2026-11-08/supermario_1-1_1-2_strict.json`。
>
> 32 关 marker 表已抽象到 `src/fca/games/smb.py`（8×4）；1-1=0/1、1-2=2/3
> 经真实轨迹验证；1-3 实测起点 marker=3（HUD 已是 1-3，castle 在左，与
> 1-3 地图一致），说明简单 `(world<<4)|(level*2)` 不是全局规律，表已加逐关
> 覆盖。1-3 的 beam 搜索在 x≈1150~1200 的移动平台/升降区全灭；已试
> beam 32/64/128/256、step 1/2、dynamic 指纹、backoff 60、Down、左跳/下左
> 组合、局部时序网格与随机快照 rollout，均未越过 lift 的 scroll≈1040~1089。新增
> `--resume-backoff` 从 frontier 末帧前 N 帧续搜，避免在必死末帧浪费预算。
>
> 参考 TAS（HappyLee/Mars608 warpless FM2）已下载并做逐帧原子回放：在目标
> ROM 上 1-1 即 desync（frame≈1140 掉命，offset 0..10 同结论）；该 TAS 的
> 1-3 还使用 Koopa ground clip，不能作为本 ROM 的示范。1-3 的下一步必须是
> 完整快照档案/Go-Explore 或人工示范，不能继续加 beam 宣称完成。其余关卡的
> 起点/清关仍必须逐关复核；模型/路线缺失时 campaign 会明确失败，不会把
> 模板当通关证据。
>
> **1-3 根因（本轮新增）**：`scripts/lift_task.py` 固化了进入升降段前 5 个
> 安全落点（400/420/440/460/470 帧）的完整 RAM/OAM/截图/动作前缀。固定
> `right+B` 探针显示：搜索的 `_death_reason` 在 y 到 248/回绕 0 时判 `fell`，
> 但实际生命一直是 2——升降平台会把 y 带过 240 再回卷，旧的 y 阈值判死把
> 真实存活状态误杀。已加 `--death-mode lives`（只以生命减少判死）和回归
> 测试 `tests/test_search_level.py::test_death_mode_lives_ignores_platform_y_wrap`；
> 证据在 `data/eval/lift-task/task.json`（5/5 入口 predicted death 而 actual
> 掉命为 -1）。1-3 已用该模式重搜，从旧 x≈1200 死锁推进到 **x≈1342**
> （升降段对岸前），未再出现 y 误杀；剩余卡点是离开升降平台的时机/落点。
> 已补 `src/fca/platform_phase.py`（OAM+屏幕块相位）和 `scripts/archive_search.py`
> （最小状态档案，按新相位分配预算），用于保住旧 beam 丢掉的平台相位。
>
> **1-3 升降段部分复现（本轮新增）**：从进入升降段前的安全落点 `wx=1160`
> 出发，档案找到 121 帧可回放分支到达 `wx=1339`（稳定，
> `data/routes/supermario_1-3_lift_1160.json` / `..._1339.json`）；再用
> `[0:1, right+B:4, right+jump:20, 0:40, right+jump:20, 0:120]` 205 帧
> 到达 `wx=1796`、`x=210/y=184/scroll=1586`，但末态在空中，不是稳定落脚。
> 完整前缀 `data/routes/supermario_1-3_lift_crossed.json`（889 帧）可回放。
> 高柱平台顶约 `wx≈1665~1785 / y≈177`；玩家 y 是碰撞盒顶部，脚底=y+32，
> 站在平台上时玩家 y≈145。精确时序网格 J=23 只到 `wx=1660`，是距左边界
> 的缺口，不是 7 px 容差；已改用画面绿色平台顶的脚底接触判定。1-3 仍未
> 清关，不能宣称完成。
>
> **2026-11-08 契约修复（本轮）**：全量测试 **264 passed**。
> - OAM 改为 NES 真实布局 `(y,tile,attr,x)`；旧测试把 x 写进第二字节，
>   已用独立真实布局覆盖横移/纵移/tile/隐藏；横移 40 px 现在会改变相位键。
> - 死亡配置贯通：`death_mode` 从关卡配置读取（1-3=`lives`），教师搜索/
>   回放、恢复查询、vision recovery 共用；回放逐帧锁存生命下降，区分
>   terminated（死亡）与 truncated（未完成）；搜索也锁存 2→3→2 的加命后掉命。
> - 特征编码统一：RAM/255、历史位保持 0/1；训练/推理共用
>   `normalize_batch`/`encode_observation`。动作历史训练要求显式
>   `prev_action`（旧数据需 `--allow-derived-history`），评测/恢复传入真实
>   上一步按键；恢复缓存 tag 加 `cv2` 使旧缓存失效。
> - 档案 v2：节点携带 vx/vy/support_frames/last_bits；键用 world x、速度相位、
>   支撑帧；队列超限后进入 reservoir 重新采样，不再永久丢弃旧相位。
> 这些修复不等于 1-3 已通关；高柱落脚仍在搜索。
>
> **P1 重新认证（本轮）**：旧 1339 锚点按脚底像素支撑未通过。从 1160 重搜
> 得到 **1611 / x=239,y=161 / scroll=1372** 的完整前缀（824 帧）；
> 但“support=5”只是瞬态：12 帧 0 输入保持通过，**180 帧持续支撑失败**
> （1611 约 f=150 掉命，1160 平台移出脚底）。从 1611 用脚底像素支撑 +
> `--goal-support`（允许向左/向上）搜 240 s **未找到新支撑面**
> （best_support=-1）；橙色移动平台可见但当前档案/动作集接不上。
> 因此 1611 只能标记为短时落脚候选，不是可接续锚点；1-3 仍 partial。
>
> **通关材料分析（1-3，2026-11-09）**：TASVideos #3728M 的 1-3 视频仅约
> 20 s，使用 Koopa Troopa ground clip；其 FM2 的 1-3 输入段在目标 ROM 上
> 扫描偏移 4650~5200 全部失败（`max_wx` 约 444/1044，未到 marker=4）。
> 视频可确认升降平台后的正常平台序列，但不能导出目标 ROM 可执行按键。
> 结论：该 TAS 不能作为本 ROM 的 1-3 教师；仍需普通（非 glitch）目标 ROM
> 示范，或继续平台接触/动作机制搜索。完整时间线/平台序列/偏移扫描记录见
> `docs/level-1-3-material-analysis-2026-11-09.md`。


> **参考 ROM / TAS 教师（2026-11-09）**：找到并校验匹配 TAS 头的 ROM
> `data/roms_reference/smb_world.nes`（payload MD5
> `8e3630186e35d477231bf8fd50e54cdd`）。在 FCEUX 2.6.5 上完整 TAS 67117 帧
> 到达终点，生命 2→5 只增不减，零死亡。教师数据已导出
> `data/local_policy/smb_world_tas_teacher.npz`；1-1 学生模型训练准确率
> 99.94%，但 FCEUX↔Python 闭环在第 661 帧、wx≈157 掉命。改用参考 ROM/nes-py
> 的普通 1-1 教师（`data/routes/reference_1-1.json`，2088 帧）后，学生
> `models/reference_1-1_normal.npz` 训练 100%，`play_local --strict` 2088 帧
> 清关、生命 2→2、stale/skipped=0。说明同环境普通教师可行；TAS 速通路线
> 不适合直接行为克隆。参考 ROM 1-2 以 1-1 为前缀搜索，`death_mode=lives`
> 后推进到 x≈1318；marker 档案 best_wx≈2020，仍未 marker=3；参考 ROM
> 学生覆盖目前只有 1-1。详见
> `docs/reference-tas-32-level-validation-2026-11-09.md`。

> **2026-11-08 协议/教师层更新**：`send_bits` 默认不再在 `expect_frame_id`
> 失败后偷偷发送旧动作，stale 必须重观察/重推理；`play_local.py` 新增
> `--strict`、`ack_p50/p99_ms`、`stale_sent`。MPC 探测后的暂停改用
> `KernelClient.last_probe_frame` 解除，实测 600 帧从 220 帧停滞恢复为
> `processed=600, mpc_resumes=12`。评测新增固定 seed 的独立扰动集与 Wilson
> 区间；`scripts/audit_policy_labels.py` 实测旧增广标签在 7 个失败 case
> 只有 3/7 仍能清关（随机 24 例 16/24）。`scripts/relabel_recovery.py` 改为
> 教师从学生偏离态求解并回放验证后才写标签；1-1 第 50 帧偏离态 `beam=64`
> 388 s 找到清关解，`beam=32` 在 x≈2007 全灭，`--fingerprint dynamic` 同预算
> 未改变该结论。
>
> 首轮教师重标注 7 例：5 例回放验证通过（378~497 s/例），2 例搜索自称清关
> 但回放卡在旗杆前，按难例保存。单条恢复轨迹重训后实时基线仍 2046 帧清关，
> 修好第 50 帧 `0x80`，但新增第 1000 帧 `0x40` 失败；legacy 17/24、
> seed11 44/64，说明单条轨迹不足以在独立扰动集上净提升。
>
> 聚合 5 条完整轨迹（99.83%）与 6 条截断轨迹（99.94%）都没通过闭环验收：
> 前者卡在 x≈434，后者基线清关但 legacy 14/24；512→256 容量版本 99.71%
> 在 x=839 掉命。恢复轨迹必须覆盖到重新进入可靠走廊，且训练误差要压到
> 闭环可接受的水平。
>
> 专家 + 2 条完整轨迹（5086 样本）训练准确率 99.98%（仅 1 个训练错误）
> 仍卡在 x≈434。关键帧错误比全局准确率更致命；下一步应按闭环失败状态
> 做难例挖掘/加权，而不是只增加数据或容量。
>
> 验收问题修复：动态指纹的 `dy` 改为节点独立保存（旧实现 `y_prev` 已更新，
> 升降相位恒 0，旧 dynamic 结论作废；修复后 dynamic beam=32 教师回放验证
> 通过（197.7 s、1995 帧、end_x=3266、生命 2→2），legacy 同 beam 在 ~225 s
> 到 x≈2007 全灭）；教师先判掉命再判清关，同帧
> 清关+掉命返回失败；重标注缓存绑定学生 SHA256/ROM/关卡/搜索配置，并在
> worker 内比对查询态 RAM 哈希；campaign 接入 stale/strict 契约（1-1 严格
> 实测 2067 帧、stale=0）；`solve_level --level 1-2` 不再拒绝缺 goal_x，
> 改走 marker-only；起点契约已贯通：1-2 先回放 1-1 路线并等待 marker=2
> （实测 prefix_frames=2622、root marker=2），route/replay 支持
> `prefix_segments`；正确起点下 beam 64/step 2 在 10 min 到 **x≈2675~2677**，
> 旧 2321/2331 是错误起点记录；仍未清关。25 min、beam 128、step 1、
> down 动作、等待宏与 frontier resume 都在 x≈2674、y≈30~74 的高平台/旗杆顶
> 停住；截图确认已到末端出口，但触发不了清关。失败时会写
> `*_frontier.json`（本次 1550 帧/end_x=2677），`--resume-frontier` 可继续。
> 1-2 末尾需要 down/down+right；level.actions 已加 `0x04/0x84`，
> relabel 教师也读取同一 actions。末段 local probe：x=2674、y=55/92，
> A-only 跳到 y=30、screen x 最大 115；右/down/jump/running 均不触发 marker=3。
>
> 资源效率修复：`--max-minutes` 改为命令绝对预算（含起点准备），宏候选/
> 宏段内部检查 deadline；入口默认 BLAS 1 线程；`compare_eval` 缓存单模型
> 结果；训练候选使用 baseline 覆盖 + dynamic 数据的固定预算对照。
>
> 纯视觉原型：60×64 帧堆叠 MLP 训练 99.27%、闭环卡 x≈722；120×128 训练
> 98.34%、在 x≈898 掉命；RAM 教师从 x=722 恢复 2193 帧/end_x=3267，合并
> 训练准确率 88.89%、仍在 x≈898 掉命。纯视觉首版未通关，需帧差/更高容量/
> 加权 DAgger。
>
> 视觉数据契约 v2：单轨迹堆帧、真实 pre_frames/pre_actions、block-mean、
> 动作历史、sample_weight 与逐类 recall。v2 专家 98.48%，闭环 x≈306 掉命；
> 旧 v1 预处理不同不可直接比较。死亡观察器改为生命减少（2→3 不再判死）；
> 普通 beam 扩展也逐帧检查 deadline；评测缓存加入共享代码/模拟器版本。
>
> v2 恢复查询：backoff=30 教师 25.5 s search_failed；backoff=120 在 600 s
> deadline 到 end_x=3267 但未验证通过；1200 s 更长搜索中止，加权 DAgger
> 尚无有效 v2 轨迹。v2 + class-weight 0.5 稀有 recall 提升，但闭环仍 x≈306
> 掉命。
>
> 恢复数据补充 `query` 首帧标记；训练去重会保留查询点身份。新增
> `scripts/compare_eval.py` 做同一 suite 的成对修复/回归，新封存留出集
> `data/eval/smb_1-1_sealed_seed20261109.json`。
>
> 新恢复数据候选未晋级：`dynamic`（专家 + dynamic 轨迹）默认起点 2046 帧
> 严格清关，但 legacy 17/24（+1/−1）、sealed **40/64**（+0/−8）；
> `recovery`（专家 + legacy 轨迹）默认 2046 帧清关，sealed **45/64**
> （+1/−4）；`dynamic+1000` 默认 2046 帧清关，但 legacy 14/24（+0/−3）、
> sealed **37/64**（+0/−11）；保留基线 24000/100 iter 预算再加入 dynamic 的
> `aug_dynamic` 为 legacy 16/24、sealed 46/64（训练准确率 99.57%）；aug 基线
> sealed **48/64**。教师单查询有效，学生仍未稳定吸收。

> **2026-11-09 视觉推理契约修复（本轮）**：`LocalPolicy` 之前只接受
> 2048/2056 维 RAM，`play_vision.py`/`collect_vision_recovery.py` 构造的
> 15360/15365 维画面特征全部被拒，纯视觉入口实际不可运行。现在由模型元数据
> 决定输入契约（`frame_hw`/`stack`，可选动作 one-hot 段），并新增 `arch=cnn`
> 的 numpy 卷积前向。5 个现有视觉权重全部可加载：旧 15360 模型按
> `uses_action_history=False` 构造特征，`v2(_cw)` 按 15365 构造，未再出现
> “不支持的模型输入维度”。`tests/test_local_policy.py` 20 passed。
>
> 60 Hz 内核实测（1-1，`play_vision.py`，stale/skipped=0）：v1/v1.20/v2/v2_cw
> 分别在 x≈314/314/306/306 掉命；dagger 在 x≈434 永久卡住（画面不动但持续
> 输出 right+B）。推理 p99 2.4~7.4 ms，ack p99 ≈16.2 ms。用同一份示范训练的
> 小型 CNN（numpy 前向 3.3 ms）也在 x≈434 卡住；冻结历史增广 314 掉命、
> 混入恢复轨迹 316 掉命，均不如基线。说明瓶颈是示范状态覆盖，不是模型容量
> 或推理预算。
>
> 新增 `scripts/eval_vision_policy.py`（并行离线闭环，训练期快速迭代）、
> `scripts/train_vision_cnn.py`（torch 训练、numpy npz 部署，含
> `--stack-freeze-p` 冻结历史增广）、`scripts/ingest_fm2_demo.py`
> （FCEUX FM2 人工示范 → F/y 纯视觉数据）。FM2 导入用 1-1 路线合成回放验证：
> 2046 帧 `F`/`y` 与 `smb_1-1_vision_v2.npz` 逐元素一致。
>
> 视觉卡死诊断：卡住时帧间差≈0、背景水平位移=0；按“位移为 0 且按住右键”
> 触发跳跃技能能把最远 x 从 434 推到 680，但后续坑位仍缺示范。结论与
> `docs/fc-visual-edge-strategy-2026-11-09.md` 一致：先补“等待/解卡/落点”
> 的现场示范与纠错数据，再谈 1-3 平台与 32 关扩展。

---

## 1. 结论

系统已经打通“内核 → 感知 → 状态 → 决策 → 按键 → 关卡判定”的完整链路，
实时窗口稳定 30 FPS，YOLO 从 4 类扩到 10 类，Laya 的 action 已经能被执行，
多关卡 `LevelSpec` / `LevelRunner` 已落地。

**但一命通关 1-1 没有完成。** 求解器卡在 world x≈1556 的水管
（世界坐标约 1548–1563）。probe/plan 绑定后的真实运行结果为：

```text
start_level=0, max_world_x=1556, life_lost=False, one_life=True,
planning_failed=True, goal_reached=False,
failure="no progress at wx=1556: best=1556"
```

即：不再误选掉命候选，动作类别不再压过进度，plan 也绑定到 probe 快照帧；
当前 48 个候选在 1556 没有安全进展。这仍需要分支搜索/教师轨迹。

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
  - 1-1：`goal_x=2900`，但 2900 只表示进入终点区域，清关需 `level_addr` 切换
  - 1-2：`goal_x` 缺失（None），runner 明确拒绝运行，不再回退 1-1 的 2900

### 2.5 求解器、地图、TAS 分析

- `OneLifeSolver` 用内核 `probe` 在快照上尝试候选动作，选择不掉命且 x 最大的计划。
- 新增逐帧 `frame_hook`，可用于建地图/记录状态。
- `scripts/map_level.py` 已能由 solver 驱动建世界 tile 地图：
  - 文件：`data/level_maps/supermario_1-1.json`
  - 关键结果：`pipe_spans` 包含 `[1548, 1563]`
  - 修复后求解器最终 `max_world_x=1560`
- 公开 TAS 分析：
  - Rus_Lupus 版 1-1 FM2（4504 帧）回放 desync：`max=435, lives0=0`
  - 原始 SMB 1-1 FM3 头部：`length=1428`、`binary=1`、`romFilename Super Mario Bros.`
  - TAS 的 ROM MD5：`8e3630186e35d477231bf8fd50e54cdd`
  - 本机汉化 ROM MD5（去 iNES 头）：`9c1f8d9b87bcc769b252639bbe4c171a`
  - **不匹配**，公开 TAS 不能直接回放
  - fm3 二进制体下载不完整（1.8 MB / 3.0 MB），也未实现二进制解析器

### 2.6 本轮 P0 修复

| 问题 | 修复 | 回归测试 |
|---|---|---|
| 求解器误选失败候选 | 先用 `_safe()` 过滤掉命/越界，再在可行集合比较进度；`_choose()` 返回 `None` 表示全部失败 | `tests/test_solver_safety.py` |
| 候选类别压过进度 | 排序改为 `(max_world_x, world_x, 动作偏好)`；进度优先，类别只做平局 | 同上 |
| 失败原因混在一起 | 分开 `life_lost` / `planning_failed` / `goal_reached` / `level_clear`；真实运行 1555 报 `no progress` | 同上 |
| OAM 敌人类型与规则不一致 | `_cluster_kind()` 返回 `enemy_walker`，规则可直接踩敌/闪避 | `tests/test_oam_fixes.py` |
| 落地判断不可靠 | `support_at()` 先查边界再查脚底像素；`estimate()` 复用同一语义；坑/屏幕外不再 on_ground | 同上 |
| 清关提前成功 | 进入终点区后锁存；必须看到 `level_addr` 等于配置的 `target_level`；坐标重置不影响锁存；启动校验实际关卡 | `tests/test_solver_safety.py` |
| 1-2 回退 1-1 的 goal | `goal_x` 改为 `int | None`；1-2 缺失时 runner 明确拒绝运行 | `tests/test_level_runner_safety.py` |
| 整份策略过期 | 规则入口 `_policy_for()` 统一判断有效期；过期时 target/jump_plan/risk/action 全部回默认 | `test_rules.py` |
| 过期/故障 Laya 动作残留 | ActionLoop 异常恢复默认策略；窗口掉命时 `store.clear()` | `tests/test_action_failures.py` |
| 队列旧状态复活 | revision 在 submit 时绑定；`set_if_revision()` 在同一把锁内校验并提交；in-flight 与已排队旧状态都不能改写策略 | `tests/test_action_revision.py` |
| probe/plan 时序 | probe 暂停内核并返回快照帧号；plan 带 `expect_frame_id`，帧不匹配拒绝；成功才执行并回 ack | `tests/test_kernel.py` |
| MPC done 候选 | 先过滤 `done`，再比较进度 | 代码路径 |
| 测试 | **69 passed** | `pytest -q` |

修复后真实求解结果：

```text
start_level=0, max_world_x=1556, life_lost=False, one_life=True,
planning_failed=True, goal_reached=False,
failure="no progress at wx=1556: best=1556"
```

这证明候选选择不再误选掉命项，也不能证明 1-1 通关。

---

## 3. 遗留问题

### P0：一命 1-1 未完成

- 卡点：world x≈1556，`pipe_spans=[1548,1563]`
- 当前 48 个候选（基础跑跳、助跑距离、长按跳、pipe-specific）在 1556 无安全进展
- 修复后失败分类：`planning_failed=True`、`life_lost=False`、`failure=no progress`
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
- 1-2 `goal_x` 缺失，需要路线/地图；缺失时 runner 按设计拒绝运行
- `LevelRunner` 仍每关新建 `OneLifeSolver`，会重新启动内核/启动序列；
  同会话状态机（开始→游玩→结算→过渡→下一关）尚未实现
- `level_addr/expected_level` 已用于清关证据，但尚未用于驱动下一关
- `LevelRunner` 目前只接 solver，尚未把 Laya 提案接入并验证守卫

### P1：probe/plan 时序

- 已修复：probe 暂停内核并返回快照帧号；plan 带 `expect_frame_id`，
  帧不匹配拒绝并回 ack，成功才执行
- 尚未做：预测轨迹前缀与实际执行的 RAM/画面哈希逐帧对比
- 尚未做：同一快照的深度分支搜索与原子提交事务

### P1：YOLO 验证与伪标

- 现有 300 张按相邻帧每 5 张切分，验证集与训练集高度相似，指标偏乐观
- 应按完整局/关卡区域划分，并建立人工抽检的独立测试集
- `goal` 伪标仍用 `goal_x`，不是真实旗杆位置；需要真实旗杆检测/标注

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
