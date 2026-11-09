"""route 数据契约：读写、校验、ROM 指纹、关卡号判定（**唯一**口径）。

route 是一条“能逐帧回放的动作序列”：

    {"game": "supermario", "level": "1-1", "rom_md5": "...", "boot_frames": 273,
     "segments": [[bits, frames], ...], "total_frames": 1200, "end_x": 2984,
     "level_clear": true, "lives_start": 2, "lives_final": 2, "created_at": "..."}

搜索（``fca.search.search_level``）与回放（``fca.replay``）都只通过本模块
判定“是否清关”，因此两边的口径不可能分叉。

关卡号编码（设计 A1）：``marker = ($075F << 4) | ($0760 & 0x0F)``；
1-1 启动实测 ``$075F=0、$0760=0 → marker=0``，清关后 ``$0760`` 变 1 → marker 命中
``target_level``（``configs/games.toml`` 的 ``1-1.target_level = 1``）。
"""
from __future__ import annotations

import hashlib
import json
import os
import tomllib
from pathlib import Path

ROUTE_KEYS = (
    "game", "level", "rom_md5", "boot_frames", "segments", "total_frames",
    "end_x", "level_clear", "lives_start", "lives_final", "created_at",
)

# 可选字段：跨关路线前面的前置 route（例如 1-2 路线先回放 1-1）。
# 不放进 ROUTE_KEYS，保持已有 11 键契约与旧 route 兼容。
ROUTE_OPTIONAL_KEYS = (
    "prefix_segments", "prefix_frames", "start_marker", "start_x", "start_y",
)

# iNES 头固定 16 字节；header[7] 的 bit2 = 有 trainer（再跳 512 字节）
INES_HEADER_BYTES = 16
INES_TRAINER_BYTES = 512
INES_FLAGS7_TRAINER = 0x04

_REPO = Path(__file__).resolve().parents[2]
_DEFAULT_CONFIG = _REPO / "configs/games.toml"


class RouteError(ValueError):
    """route 文件缺失 / 格式错 / 内容不符合契约。"""


def rom_md5(rom_path: str) -> str:
    """返回去掉 iNES 头之后的 ROM 内容 md5（16 B header，可选 512 B trainer）。"""
    p = Path(os.path.expanduser(str(rom_path)))
    with open(p, "rb") as f:
        data = f.read()
    skip = INES_HEADER_BYTES
    if len(data) > 7 and (data[7] & INES_FLAGS7_TRAINER):
        skip += INES_TRAINER_BYTES
    return hashlib.md5(data[skip:]).hexdigest()


def segments_frames(segments) -> int:
    """segments 的总帧数 = sum(int(s[1]))。"""
    return sum(int(s[1]) for s in segments)


def trim_segments(segments, max_frames: int) -> list[list[int]]:
    """保留前 ``max_frames`` 帧（按段截断），用于从死亡前沿回退到可恢复状态。"""
    left = max(0, int(max_frames))
    out: list[list[int]] = []
    for bits, count in segments:
        if left <= 0:
            break
        take = min(int(count), left)
        if take > 0:
            out.append([int(bits), take])
            left -= take
    return out


def level_marker_matches(marker: int, target: int, start: int) -> bool:
    """关卡号是否命中 target（**唯一**清关判定口径）。

    marker = ``(ram[0x075F] << 4) | (ram[0x0760] & 0x0F)``。同时接受两种 RAM 编码：

    * ``marker == target``：``$0760`` 存关内序号（1-1=0、1-2=1），世界号在 ``$075F``；
    * ``marker == target << 4``：换关时世界字节也自增的另一种编码。

    两者都不接受“启动时的原值”，因此篡改 route 一定判不清关。
    """
    target = int(target)
    if target < 0:
        return False
    marker = int(marker)
    if marker == int(start):
        return False
    return marker == target or marker == (target << 4)


def validate_route(d: dict) -> dict:
    """逐条校验 route 字典（契约见设计 §5.1），通过则原样返回。"""
    if not isinstance(d, dict):
        raise RouteError(f"route 必须是 JSON 对象，得到 {type(d).__name__}")
    keys = set(d)
    missing = [k for k in ROUTE_KEYS if k not in keys]
    extra = sorted(keys - set(ROUTE_KEYS) - set(ROUTE_OPTIONAL_KEYS))
    if missing or extra:
        raise RouteError(f"route 键不符：缺 {missing}，多 {extra}")
    for key in ("game", "level", "rom_md5", "created_at"):
        if not isinstance(d[key], str) or not d[key]:
            raise RouteError(f"{key} 必须是非空字符串，得到 {d[key]!r}")
    for key in ("boot_frames", "total_frames", "end_x", "lives_start", "lives_final"):
        if not isinstance(d[key], int) or isinstance(d[key], bool):
            raise RouteError(f"{key} 必须是整数，得到 {d[key]!r}")
    if d["boot_frames"] < 0:
        raise RouteError(f"boot_frames 必须 >= 0，得到 {d['boot_frames']}")
    if not isinstance(d["level_clear"], bool):
        raise RouteError(f"level_clear 必须是布尔值，得到 {d['level_clear']!r}")
    segs = d["segments"]
    if not isinstance(segs, list) or not segs:
        raise RouteError("segments 必须是非空列表")
    for i, seg in enumerate(segs):
        if not isinstance(seg, (list, tuple)) or len(seg) != 2:
            raise RouteError(f"segments[{i}] 必须是 [bits, frames]，得到 {seg!r}")
        bits, frames = seg
        for v in (bits, frames):
            if not isinstance(v, int) or isinstance(v, bool):
                raise RouteError(f"segments[{i}] 必须是整数对，得到 {seg!r}")
        if not 0 <= bits <= 0xFF:
            raise RouteError(f"segments[{i}] 的 bits 必须在 0..255，得到 {bits}")
        if frames < 1:
            raise RouteError(f"segments[{i}] 的 frames 必须 >= 1，得到 {frames}")
    total = segments_frames(segs)
    if total != d["total_frames"]:
        raise RouteError(
            f"segments 总帧数 {total} != total_frames {d['total_frames']}"
        )
    prefix = d.get("prefix_segments")
    if prefix is not None:
        if not isinstance(prefix, list):
            raise RouteError("prefix_segments 必须是列表")
        for i, seg in enumerate(prefix):
            if not isinstance(seg, (list, tuple)) or len(seg) != 2:
                raise RouteError(f"prefix_segments[{i}] 必须是 [bits, frames]")
            bits, frames = seg
            for v in (bits, frames):
                if not isinstance(v, int) or isinstance(v, bool):
                    raise RouteError(f"prefix_segments[{i}] 必须是整数对")
            if not 0 <= bits <= 0xFF or frames < 1:
                raise RouteError(f"prefix_segments[{i}] 越界：{seg!r}")
        if "prefix_frames" in d:
            ptotal = segments_frames(prefix)
            if ptotal != int(d["prefix_frames"]):
                raise RouteError(
                    f"prefix_segments 总帧数 {ptotal} != prefix_frames "
                    f"{d['prefix_frames']}"
                )
    for key in ("start_marker", "start_x", "start_y", "prefix_frames"):
        if key in d:
            v = d[key]
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise RouteError(f"{key} 必须是非负整数，得到 {v!r}")
    return d


def load_route(path: str | os.PathLike) -> dict:
    """读 + 校验 route；任何问题一律 RouteError（调用方据此 exit 2）。"""
    p = Path(os.path.expanduser(str(path)))
    if not p.is_file():
        raise RouteError(f"route 文件不存在：{p}")
    try:
        with open(p, "r", encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, json.JSONDecodeError) as exc:
        raise RouteError(f"route 文件无法解析：{p}：{exc}") from exc
    out = validate_route(d)
    out["segments"] = [[int(b), int(n)] for b, n in out["segments"]]
    if "prefix_segments" in out:
        out["prefix_segments"] = [[int(b), int(n)] for b, n in out["prefix_segments"]]
    return out


def save_route(path: str | os.PathLike, route: dict) -> dict:
    """按 ROUTE_KEYS 的固定顺序写 route（父目录自动建），返回写入的内容。"""
    d = {k: route[k] for k in ROUTE_KEYS}
    d["segments"] = [[int(b), int(n)] for b, n in d["segments"]]
    for key in ROUTE_OPTIONAL_KEYS:
        if key in route:
            d[key] = route[key]
    if "prefix_segments" in d:
        d["prefix_segments"] = [[int(b), int(n)] for b, n in d["prefix_segments"]]
    validate_route(d)
    p = Path(os.path.expanduser(str(path)))
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, separators=(",", ":"))
        f.write("\n")
    os.replace(tmp, p)
    return d


def load_level_entry(
    game: str, level_id: str, path: str | os.PathLike | None = None
) -> dict:
    """从 ``configs/games.toml`` 取这一关的判定参数（纯 tomllib，不 import cv2）。

    返回 ``{"id", "level", "goal_x", "level_addr", "expected_level", "target_level"}``；
    ``goal_x`` 未配置时为 ``None``，``target_level`` 缺失时为 -1。

    为什么不复用 ``fca.levels.load_levels()``：它经 ``fca.solver`` 拉进
    ``fca.perceive.oam`` → ``cv2``，而搜索/回放跑在 ``.venv314``（没有 cv2）。
    本函数与 ``fca.levels`` 读同一份 toml、字段语义一致，是 route 侧唯一的配置入口。
    """
    p = Path(os.path.expanduser(str(path or os.environ.get("FCA_GAMES", _DEFAULT_CONFIG))))
    try:
        with open(p, "rb") as f:
            data = tomllib.load(f)
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise RouteError(f"games 配置无法读取：{p}：{exc}") from exc
    raw = data.get(game)
    if not isinstance(raw, dict):
        raise RouteError(f"games 配置里没有 {game!r}")
    levels = raw.get("levels") or []
    for item in levels:
        if not isinstance(item, dict):
            continue
        lid = str(item.get("id", item.get("level", "")))
        if lid != str(level_id):
            continue
        expected = int(item.get("expected_level", -1))
        return {
            "id": lid,
            "level": str(item.get("level", lid)),
            "goal_x": int(item["goal_x"]) if item.get("goal_x") is not None else None,
            "level_addr": int(item.get("level_addr", raw.get("level_addr", -1))),
            "expected_level": expected,
            "target_level": int(item.get("target_level", raw.get("target_level", -1))),
            "prefix": item.get("prefix"),
            "start_marker": int(item.get("start_marker", expected)),
            "start_x": (None if item.get("start_x") is None
                        else int(item["start_x"])),
            "start_y": (None if item.get("start_y") is None
                        else int(item["start_y"])),
            "actions": item.get("actions"),
            "death_mode": str(item.get("death_mode", raw.get("death_mode", "y"))),
        }
    raise RouteError(f"{game} 没有关卡 id={level_id!r}；可用："
                     f"{[str(i.get('id', i.get('level', ''))) for i in levels if isinstance(i, dict)]}")


def resolve_target_level(
    game: str, level_id: str, path: str | os.PathLike | None = None
) -> int:
    """从 ``configs/games.toml`` 取这一关的 ``target_level``（清关后应命中的关卡号）。

    route 的键集合是固定的 11 个（任务书 C1），不带 ``target_level``，因此回放侧
    一律按 ``(game, level_id)`` 回查配置——这是 route 与配置唯一的耦合点。
    找不到配置时抛 ``RouteError``（调用方据此 exit 2）。
    """
    return int(load_level_entry(game, level_id, path)["target_level"])

