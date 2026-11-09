# 修改后效果验收

日期：2026-11-08。对象：本轮工作区代码与当前本地权重。此次只检查、运行验证并新增验收记录，没有修改实现、训练数据或模型权重。

## 结论

**部分满足。** 教师标签验证、可复现评测和单关时序处理有实质进展；但恢复训练尚未提高本轮两组测试的总体通过数，聚合模型出现严重回归。多关卡与跨游戏目标仍未达标。

建议继续保留 `fc_smb_local_policy_aug.npz` 为当前可用基线；恢复模型在独立闭环验收通过前，不宜替换默认策略。

## 本轮实际验证

测试命令：`.venv/bin/python -m pytest -q --ignore=tests/test_accel.py`，结果 **206 passed in 45.44s**。本轮未覆盖 OpenVINO/设备探测的 accel 项，也未重新训练 YOLO/Laya。`git diff --check` 通过。

使用现有 legacy 24 例及本轮新生成的 `seed=20261108, count=64` 扰动集，完成七组、共 288 个 case。新集合在本轮评测前固定，没有用于本轮训练或调参；它仍只覆盖 SMB 1-1 的指定扰动分布，不能代表任意状态或陌生关卡。

| 当前权重 | 训练元数据准确率 | legacy 24 例 | 新 64 例 |
|---|---:|---:|---:|
| `fc_smb_local_policy_aug.npz` | 99.9917% | **17/24** | **47/64** |
| `fc_smb_local_policy_recovery.npz` | 99.9250% | **17/24** | **47/64** |
| `fc_smb_local_policy_recovery_all.npz` | 99.8324% | **0/24** | **0/64** |
| `fc_smb_local_policy_recovery_heads.npz` | 99.9426% | **14/24** | 未运行 |

在 legacy 集上，单轨迹恢复模型修好 `(frame=50, bits=0x80, frames=1)`，却新增 `(1000,0x40,1)` 失败；新集合上，修好 `(1064,0x40,2)`，却新增 `(1059,0x82,12)` 失败。两组总数持平说明当前没有观察到净提升，不等于已经证明两模型在所有状态下等效。

旧增广模型与单轨迹恢复模型在新集合的通过数均为 early 7/19、mid 23/28、late 17/17。弱点仍主要集中在前段。

实时命令在 `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` 下运行：

```bash
PYTHONPATH=src .venv/bin/python scripts/play_local.py \
  --game supermario --model models/fc_smb_local_policy_aug.npz \
  --max-frames 2200 --strict --quiet
```

| 实时严格模式 | 结果 | 帧数 | 生命 | stale / skipped |
|---|---|---:|---|---|
| 旧增广模型 | 清关，退出码 0 | 2067 | 2→2 | 0 / 0 |
| 聚合恢复模型 | 未清关、掉命，退出码 1 | 365 | 2→1 | 0 / 0 |

聚合模型当前运行的最大 world x 为 300；该结果是本轮权重与运行环境下的记录，不能沿用 README 中旧实验的 x≈434 描述。此次没有协议违约，因而这次失败不能归因于 stale 或跳帧。

旧增广模型推理 p99 为 0.675 ms，`ack_p99_ms=15.927`。后者统计从客户端读到观察后至 plan ACK 的时间，尚未包含共享内存发布至读取的等待，也不等于动作实际执行完成时间。

另行验证：

- 已保存的五条成功教师轨迹都从对应学生偏离态重新回放成功，逐帧 RAM 与保存样本一致，未掉命。
- 实际内核上连续三次执行 MPC probe/resume，均在暂停帧之后继续推进，`mpc_calls=3, mpc_resumes=3`。
- 完整 campaign 示例在运行前报缺少 `models/fc_smb_local_policy_1-2.npz`，退出码 2。
- 常规 `solve_level.py --level 1-2` 仍报“没配置 goal_x，不能搜索”，退出码 1。

原始结果、固定扰动集合、ROM 指纹与模型 SHA256 保存在 [验收数据目录](/home/toberyan/workspace/fc-autoplayer/data/eval/review-2026-11-08)。

## 已确认的问题

### 1. 动态指纹没有正确区分垂直升降

[方向计算](/home/toberyan/workspace/fc-autoplayer/src/fca/search.py:516) 使用 `n.y - n.y_prev`，但 [节点扩展](/home/toberyan/workspace/fc-autoplayer/src/fca/search.py:685) 在正常返回前已经执行 `y_prev = y`，将两个值一起写入节点。

本轮用正在上升和正在下降的 FakeEnv 轨迹调用真实 `_expand_level`：实际 dy 分别为 -4、+4，返回节点的 `_dy_sign` 均为 0。正常未终止的候选因此丢失垂直方向维度；水平位移维度仍存在。

影响：当前 dynamic 对照不能支持“加升降相位也无效”的结论。应单独保存真实 dy/vy 或相位；增加通过真实扩展路径后，位置相近而上升/下降节点仍可区分的回归测试。

### 2. 恢复缓存未绑定学生、ROM、完整状态或教师配置

[缓存读取](/home/toberyan/workspace/fc-autoplayer/scripts/relabel_recovery.py:316) 只按 frame/bits/frames 找 `_parts` 文件，命中即合并。文件不包含学生模型哈希、ROM 指纹或搜索配置。

本轮切换为 `recovery_all`，使用 `(300,0x80,1)`：新学生查询态与旧缓存首帧有 **329 个 RAM 字节不同**。指定已有 parts 目录后，程序仍输出 `pending=0, cached=1` 并接受旧轨迹；即使改成 beam=1、极短预算，也不会重查状态。

影响：用相同输出目录进行下一轮学生迭代，或提高搜索预算重试旧失败，都可能跳过实际查询。这并不证明现有模型已经因此训练错误，但实现确实不能保证续跑结果属于本次配置。

建议缓存记录运行指纹，并校验实际快照/状态身份。预算和搜索方法改变后，旧失败应允许重试；成功缓存是否复用也必须有明确规则。

### 3. campaign 没有接入新的 stale 处理契约

[跨关主循环](/home/toberyan/workspace/fc-autoplayer/scripts/play_campaign.py:154) 调用 `send_bits` 后忽略返回值，直接增加控制帧数并读取下一帧。

新 `send_bits` 在 stale 时默认不发动作，而单关入口会重新观察/推理或在 strict 模式判违约。campaign 尚未做对应处理，也没有 stale/skipped/strict 验收字段。因此单关严格模式的验证结果不能直接转移为跨关协议保证。

### 4. marker-only 搜索尚未贯通常规入口

核心 `search_level(goal_x=-1)` 已支持仅通过关卡标记判定；但 [CLI 预检查](/home/toberyan/workspace/fc-autoplayer/scripts/solve_level.py:73) 仍拒绝缺少 goal_x 的 1-2，实际命令已复现。

这不否认通过其他脚本调用核心搜索的能力，但意味着公开常规入口仍无法使用该能力。即使修复此入口，仍需要实际解出 1-2、训练权重并完成同会话跨关验收。

### 5. 教师一命验收存在清关同帧掉命的边界漏洞

[教师回放](/home/toberyan/workspace/fc-autoplayer/src/fca/teacher.py:133) 在检查生命损失之前检查清关并 break，随后没有最终生命约束校验。

本轮构造“同一帧 marker 命中目标、生命 2→1”的 FakeEnv，返回 `ok=True, reason=clear`。这是边界契约的可复现错误，不是此次五条已验证轨迹掉命的证据。应把真实生命损失校验与避免清关后坐标重置误报分开处理。

## 训练效果判断

教师轨迹有效与学生能够稳定执行是两个验收项。当前简单拼接轨迹并优化逐帧分类准确率，还不能避免基础路线退化。

在专家数据上的批量预测检查中，聚合模型有七个动作标签不一致，最早在第 74 帧；截断恢复模型在同一专家数据上无标签不一致，却仍只通过 14/24 扰动测试。标签不同未必都是游戏错误，但这些结果明确说明：只看专家帧拟合或总体 accuracy，均不足以验收闭环恢复能力。

[训练脚本](/home/toberyan/workspace/fc-autoplayer/scripts/train_local_policy.py:103) 仍只输出训练集 accuracy，没有轨迹留出评估、候选权重晋级门槛，也没有利用 query 字段对真实偏离查询点单独统计。

下一步优先顺序：

1. 修正升降相位、缓存身份、campaign 协议及教师生命约束，避免用不完整实现解释算法效果。
2. 保留当前成功基线，每轮训练后先验收默认起点，再比较固定开发集；最终候选在新留出集上评测。
3. 从学生真正闭环失败位置收集状态并请求教师；平衡专家与恢复轨迹采样，分别报告查询点、恢复过程与基础路线表现。对多个有效动作可考虑容许动作集合，避免把教师任意选择的一种动作视为唯一正确答案。
4. 对比结构化状态/短历史表示，定位近似状态是否可区分，再决定网络容量与训练预算；不预设把训练准确率压到 100% 就能解决问题。
5. 取得并验证 1-2 教师路线与模型后，再验收完整 1-1→1-2 campaign。最后才推进多游戏策略与视觉迁移。

本轮结论的边界：没有重新运行数分钟级教师搜索，没有验证 1-2 当前搜索的最远进度，没有评测其他 ROM，也没有把 64 例扰动集的比例外推为所有状态的成功率。
