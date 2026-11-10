# 2026-11-10 复现命令（参考 ROM，1-1..1-3）

```bash
export FCA_GAMES=configs/games_reference.toml PYTHONPATH=src

# 1) 三关 route 独立回放（fca.replay 实测 marker 判定）
.venv314/bin/python -m fca.replay --game supermario_reference --route data/routes/reference_1-1.json
.venv314/bin/python -m fca.replay --game supermario_reference --route data/routes/reference_1-2.json
.venv314/bin/python -m fca.replay --game supermario_reference --route data/routes/reference_1-3.json

# 2) 三关学生模型闭环
.venv314/bin/python scripts/eval_level_model.py --model models/reference_1-1_normal.npz --route data/routes/reference_1-1.json
.venv314/bin/python scripts/eval_level_model.py --model models/reference_1-2_normal.npz --route data/routes/reference_1-2.json
.venv314/bin/python scripts/eval_level_model.py --model models/reference_1-3_normal.npz --route data/routes/reference_1-3.json

# 3) 60 Hz 内核 campaign（严格时序）
.venv314/bin/python scripts/play_campaign.py --manifest configs/campaigns/reference_32.json --strict
```

实测输出（本次）：

```text
1-1 {"level_clear":true,"life_lost":false,"frames":1754,"end_x":3266,"max_x":3267}
1-2 {"level_clear":true,"life_lost":false,"frames":2535,"end_x":3266,"max_x":3267}
1-3 {"level_clear":true,"life_lost":false,"frames":1588,"end_x":107,"max_x":2425}
campaign {"campaign_clear":true,... ,"frames":5877,"stale":0,"skipped":0,"lives_start":2,"lives_final":2}
```
