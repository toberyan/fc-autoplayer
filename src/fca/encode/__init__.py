"""L2 状态编码：把 YOLO 的检测结果压成 Laya 能吃的短文本。"""

from .state import (
    CHAR_BUDGET,
    TOKEN_BUDGET,
    Entity,
    PlayerState,
    WorldState,
    encode,
    encode_checked,
)

__all__ = [
    "CHAR_BUDGET",
    "TOKEN_BUDGET",
    "Entity",
    "PlayerState",
    "WorldState",
    "encode",
    "encode_checked",
]
