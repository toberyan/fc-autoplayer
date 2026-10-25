"""fc-autoplayer：FC（NES）自动玩家。

分层（见 docs/system-design.md §3）：
  kernel/    L0  nes-py 子进程封装（60 Hz，绝不阻塞）
  perceive/  L1  YOLO11n 视觉感知
  encode/    L2  感知结果 → 文本状态
  decide/    L3  Laya 慢环决策 + L4 规则快环
  act/       按键映射与动作宏
  loop.py    L5  三线程调度
"""

__version__ = "0.1.0"
