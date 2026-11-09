#!/usr/bin/env python3
"""真实恢复轨迹：学生跑到偏离态 → 教师在该快照上求解 → 回放验证 → 落盘。

与 ``augment_policy_data.py`` 的区别：这里不假设“原路线同一时间的动作”能恢复。
教师必须从学生实际到达的快照搜出一条能清关且不掉命的动作序列，回放验证通过
才写入训练集；教师失败的状态另存难例（不伪造标签）。

    # 1) 先用 eval 的固定扰动集找出失败 case，写成 suite JSON
    PYTHONPATH=src .venv314/bin/python scripts/eval_local_policy.py \\
        --model models/fc_smb_local_policy_aug.npz --seed 7 --count 64 \\
        --write-suite data/eval/smb_1-1_seed7.json

    # 2) 对失败 case（或全部 case）做教师重标注
    PYTHONPATH=src .venv314/bin/python scripts/relabel_recovery.py \\
        --model models/fc_smb_local_policy_aug.npz \\
        --suite data/eval/smb_1-1_seed7.json \\
        --out data/local_policy/smb_1-1_recovery.npz \\
        --hard-out data/local_policy/smb_1-1_hard.npz --workers 8

输出字段：X (N,2048) uint8、y (N,) uint8、diag (N,7) int16、query (N,) uint8
（1 = 学生实际访问的查询点，0 = 教师轨迹的后续帧）。难例文件保存 X/diag/
case/reason/stuck_x，供下一轮分析，不进入 BC 训练。

退出码：0 = 至少一条恢复轨迹；1 = 全部教师失败；2 = 参数/环境错误。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import deque
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.config import load_profile                      # noqa: E402
from fca.decide.local_model import LocalPolicy, LocalPolicyError  # noqa: E402
from fca.replay import apply_boot                        # noqa: E402
from fca.route import (                                   # noqa: E402
    RouteError, level_marker_matches, load_level_entry, load_route, rom_md5,
)
from fca.search import DEFAULT_ACTIONS                      # noqa: E402
from fca.teacher import DIAG_ADDRS, recover_from_snapshot  # noqa: E402

PROFILE: Any = None
POLICY: Any = None
ARGS: Any = None
RUN_TAG = "unknown"
EXPERT_ACTIONS: list[int] = []


def _parse(argv):
    ap = argparse.ArgumentParser(prog="relabel_recovery.py")
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--level", default="1-1")
    ap.add_argument("--model", required=True, help="产生偏离态的学生策略")
    ap.add_argument("--suite", required=True,
                    help='case 清单 JSON：[{"frame":..,"bits":"0x80","frames":1}, ...]')
    ap.add_argument("--out", default="data/local_policy/recovery.npz")
    ap.add_argument("--hard-out", default=None,
                    help="教师失败难例输出；默认 <out 去后缀>_hard.npz")
    ap.add_argument("--parts-dir", default=None,
                    help="逐 case 增量结果目录（默认 <out 去后缀>_parts）；中断可续跑")
    ap.add_argument("--cache-tag", default=None,
                    help="缓存运行指纹；默认由模型/ROM/搜索配置计算")
    ap.add_argument("--retry-failures", action="store_true",
                    help="忽略已缓存的失败结果，重新请求教师")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--step", type=int, default=2)
    ap.add_argument("--max-frames", type=int, default=4000)
    ap.add_argument("--max-seconds", type=float, default=300.0,
                    help="每个状态一个教师的墙钟预算")
    ap.add_argument("--stride", type=int, default=1,
                    help="教师轨迹每 stride 帧取一个样本（首帧总是保留）")
    ap.add_argument("--fingerprint", choices=("legacy", "dynamic"),
                    default="legacy", help="教师搜索的状态去重指纹")
    ap.add_argument("--death-mode", choices=("y", "lives"), default=None,
                    help="教师搜索/回放的死亡判据；默认取关卡配置")
    ap.add_argument("--query", choices=("deviation", "failure", "divergence"),
                    default="deviation",
                    help="deviation=扰动后；failure=失败前 backoff 帧；"
                         "divergence=首次与专家动作不同")
    ap.add_argument("--expert-route", default=None,
                    help="divergence 模式的专家 route；默认 data/routes/<game>_<level>.json")
    ap.add_argument("--actions", nargs="+", default=None,
                    help="教师动作集合；默认取关卡配置 actions 或七动作")
    ap.add_argument("--backoff", type=int, default=30,
                    help="failure 模式下从失败点回退的帧数")
    ap.add_argument("--rollout-frames", type=int, default=4000,
                    help="failure 模式最多回放多少帧")
    ap.add_argument("--goal-x", type=int, default=None,
                    help="默认从 games.toml 的 level 条目取；缺省则 -1")
    ap.add_argument("--prefix", default=None, help="先回放的前置 route（1-1 → 1-2）")
    ap.add_argument("--start-marker", type=int, default=-1)
    ap.add_argument("--start-x", type=int, default=None)
    ap.add_argument("--start-y", type=int, default=None)
    ap.add_argument("--max-wait", type=int, default=1800)
    ap.add_argument("--rom", default=None)
    return ap.parse_args(argv)


def _load_cases(path: str) -> list[dict]:
    data = json.loads(Path(path).expanduser().read_text())
    if not isinstance(data, list) or not data:
        raise ValueError("suite 必须是非空数组")
    out = []
    for item in data:
        if isinstance(item, dict):
            frame = int(item["frame"])
            k = int(item["frames"])
            bits = item["bits"]
        else:
            frame, k, bits = item
        bits = int(bits, 0) if isinstance(bits, str) else int(bits)
        out.append({"frame": frame, "frames": max(1, k), "bits": int(bits) & 0xFF})
    return out


def _full_ram(env) -> np.ndarray:
    return np.asarray(env.ram_values(range(0x0800)), dtype=np.uint8)


def _diag(env) -> list[int]:
    return [int(v) for v in env.ram_values(DIAG_ADDRS)]


def _prepare_env(env) -> int | None:
    """reset → boot → 前置 route → 等待目标起点；返回起始生命，超时返回 None。"""
    env.reset()
    apply_boot(env, PROFILE.boot)
    if ARGS.prefix:
        prefix = load_route(ARGS.prefix)
        for bits, count in prefix["segments"]:
            for _ in range(int(count)):
                env.step(int(bits) & 0xFF)
    if ARGS.start_marker >= 0:
        for _ in range(max(1, int(ARGS.max_wait))):
            rv = [int(v) for v in env.ram_values(DIAG_ADDRS)]
            marker = ((rv[5] & 0xFF) << 4) | (rv[6] & 0x0F)
            if (marker == ARGS.start_marker
                    and (ARGS.start_x is None or rv[0] == ARGS.start_x)
                    and (ARGS.start_y is None or rv[1] == ARGS.start_y)):
                break
            env.step(0)
        else:
            return None
    lives_addr = PROFILE.lives_addr
    return int(env.ram_values([lives_addr])[0]) if lives_addr >= 0 else -1


def _rollout_deviation(env, case: dict) -> tuple[Any, np.ndarray, list[int], str]:
    """从 boot 按学生策略走到 frame，注入扰动，返回 (snap, RAM, diag, reason)。"""
    lives0 = _prepare_env(env)
    if lives0 is None:
        return None, np.zeros(0x0800, np.uint8), [0] * 7, "start_marker_timeout"
    lives_addr = PROFILE.lives_addr
    prev_bits = 0
    for t in range(int(case["frame"])):
        ram = _full_ram(env)
        act = int(POLICY.predict(ram, prev_bits))
        env.step(act)
        prev_bits = act
        if lives_addr >= 0 and int(env.ram_values([lives_addr])[0]) < lives0:
            return None, np.zeros(0x0800, np.uint8), [0] * 7, \
                f"policy_died_before_frame_{t}"
    for _ in range(int(case["frames"])):
        env.step(int(case["bits"]))
        if lives_addr >= 0 and int(env.ram_values([lives_addr])[0]) < lives0:
            return None, np.zeros(0x0800, np.uint8), [0] * 7, "perturbation_died"
    return env.dump_state(), _full_ram(env), _diag(env), ""


def _flat_actions(path: str) -> list[int]:
    route = load_route(path)
    return [int(b) & 0xFF for b, n in route["segments"] for _ in range(int(n))]


def _rollout_divergence(env, case: dict) -> tuple[Any, np.ndarray, list[int], str]:
    """在第一次“学生动作 != 专家动作”的状态查询教师。

    这是比固定 backoff 更接近 DAgger 语义的查询点：它找的是学生开始走偏的
    状态。专家 route 只作参照；教师仍必须在快照上重新求解并回放验证。
    """
    lives0 = _prepare_env(env)
    if lives0 is None:
        return None, np.zeros(0x0800, np.uint8), [0] * 7, "start_marker_timeout"
    lives_addr = PROFILE.lives_addr
    pf, k = int(case["frame"]), int(case["frames"])
    last = None
    prev_bits = 0
    for frame in range(max(1, int(ARGS.rollout_frames))):
        ram = _full_ram(env)
        snap = env.dump_state()
        diag = _diag(env)
        last = (snap, ram, diag, frame)
        act = int(POLICY.predict(ram, prev_bits))
        if (frame >= pf + k and frame < len(EXPERT_ACTIONS)
                and int(EXPERT_ACTIONS[frame]) != int(act)):
            return snap, ram, diag, f"divergence_frame_{frame}"
        if pf <= frame < pf + k:
            act = int(case["bits"])
        env.step(act)
        prev_bits = int(act) & 0xFF
        if lives_addr >= 0 and int(env.ram_values([lives_addr])[0]) < lives0:
            snap, ram0, diag0, at = last
            return snap, ram0, diag0, f"death_before_divergence_frame_{frame + 1}"
        marker = ((int(env.ram_values([PROFILE.level_addr])[0]) & 0xFF) << 4) | (
            int(env.ram_values([PROFILE.level_addr + 1])[0]) & 0x0F)
        if level_marker_matches(marker, int(ARGS.target_level), -1):
            return None, np.zeros(0x0800, np.uint8), [0] * 7, \
                f"cleared_no_divergence_frame_{frame + 1}"
    snap, ram0, diag0, at = last if last is not None else (None, np.zeros(0x0800, np.uint8), [0] * 7, 0)
    return snap, ram0, diag0, f"timeout_before_divergence_query_{at}"


def _rollout_failure(env, case: dict) -> tuple[Any, np.ndarray, list[int], str]:
    """运行学生闭环；失败时返回失败前 backoff 帧的完整快照。

    这是 DAgger 的查询点：学生实际访问到、并且即将失败的状态，而不是
    扰动注入点。清关或未失败时返回 reason，不请求教师。
    """
    lives0 = _prepare_env(env)
    if lives0 is None:
        return None, np.zeros(0x0800, np.uint8), [0] * 7, "start_marker_timeout"
    lives_addr = PROFILE.lives_addr
    depth = max(0, int(ARGS.backoff))
    hist: deque = deque(maxlen=depth + 1)
    pf, k = int(case["frame"]), int(case["frames"])
    prev_bits = 0
    for frame in range(max(1, int(ARGS.rollout_frames))):
        ram = _full_ram(env)
        hist.append((env.dump_state(), ram, _diag(env), frame))
        act = (int(case["bits"]) if pf <= frame < pf + k
               else int(POLICY.predict(ram, prev_bits)))
        env.step(act)
        prev_bits = int(act) & 0xFF
        if lives_addr >= 0 and int(env.ram_values([lives_addr])[0]) < lives0:
            snap, ram0, diag0, at = hist[0]
            return snap, ram0, diag0, f"failure_death_frame_{frame + 1}_query_{at}"
        marker = ((int(env.ram_values([PROFILE.level_addr])[0]) & 0xFF) << 4) | (
            int(env.ram_values([PROFILE.level_addr + 1])[0]) & 0x0F)
        if level_marker_matches(marker, int(ARGS.target_level), -1):
            return None, np.zeros(0x0800, np.uint8), [0] * 7, \
                f"cleared_no_failure_frame_{frame + 1}"
    snap, ram0, diag0, at = hist[0]
    return snap, ram0, diag0, f"timeout_query_{at}"


def _run_case(case: dict) -> dict:
    from nes_py.nes_env import NESEnv

    env = NESEnv(os.path.expanduser(PROFILE.rom), render_mode="rgb_array")
    try:
        if ARGS.query == "failure":
            snap, ram0, diag0, reason = _rollout_failure(env, case)
        elif ARGS.query == "divergence":
            snap, ram0, diag0, reason = _rollout_divergence(env, case)
        else:
            snap, ram0, diag0, reason = _rollout_deviation(env, case)
        if snap is None:
            rec = _normalize({"ok": False, "reason": reason, "ram0": ram0,
                              "diag0": diag0, "case": case, "teacher": None,
                              "query_reason": ""})
            rec.update({"run_tag": RUN_TAG, "query_sha": _ram_sha(ram0),
                        "max_seconds": float(ARGS.max_seconds)})
            return {"cached": False, "rec": rec}
        query_sha = _ram_sha(ram0)
        part = _part_path(case)
        if part.is_file():
            try:
                old = _load_part(part)
                same_query = (old.get("run_tag") == RUN_TAG
                              and old.get("query_sha") == query_sha)
                same_budget = (float(old.get("max_seconds", -1.0))
                               == float(ARGS.max_seconds))
                if same_query and (old["ok"] or
                                   (not ARGS.retry_failures and same_budget)):
                    old["cached"] = True
                    return {"cached": True, "rec": old}
            except (OSError, ValueError, KeyError):
                pass
        rollout = recover_from_snapshot(
            env, snap,
            actions=ARGS.actions,
            target_level=int(ARGS.target_level),
            goal_x=int(ARGS.goal_x),
            beam=int(ARGS.beam), step=int(ARGS.step),
            max_frames=int(ARGS.max_frames),
            deadline=time.monotonic() + float(ARGS.max_seconds),
            stride=int(ARGS.stride), fingerprint=str(ARGS.fingerprint),
            death_mode=str(ARGS.death_mode),
            x_addr=int(PROFILE.player_x_addr), y_addr=int(PROFILE.player_y_addr),
            scroll_x_addr=int(PROFILE.scroll_x_addr),
            scroll_page_addr=int(PROFILE.scroll_page_addr),
            lives_addr=int(PROFILE.lives_addr),
            level_addr=int(PROFILE.level_addr),
        )
        rec = _normalize({"ok": bool(rollout.ok), "reason": rollout.reason,
                          "ram0": ram0, "diag0": diag0, "case": case,
                          "teacher": rollout, "query_reason": reason})
        rec.update({"run_tag": RUN_TAG, "query_sha": query_sha,
                    "max_seconds": float(ARGS.max_seconds)})
        return {"cached": False, "rec": rec}
    finally:
        env.close()


def _file_sha(path: str, n: int = 16) -> str:
    h = hashlib.sha256()
    with open(os.path.expanduser(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def _ram_sha(ram: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(ram, dtype=np.uint8).tobytes()).hexdigest()[:16]


def _parse_actions(spec: dict, override) -> tuple[int, ...]:
    raw = override if override is not None else spec.get("actions")
    if raw is None:
        return tuple(DEFAULT_ACTIONS)
    if isinstance(raw, str):
        raw = [raw]
    return tuple(int(str(a), 0) & 0xFF for a in raw)


def _run_tag(args, rom: str) -> str:
    """缓存身份：学生模型 + ROM + 关卡/起点 + 搜索配置。

    只按 frame/bits/frames 命中的旧缓存会在换学生模型后复用错误的查询态；
    这里把模型哈希、ROM 指纹和搜索配置都写进 tag，切换后必然重跑。
    """
    model_sha = _file_sha(args.model)
    rom_sha = rom_md5(rom)[:16]
    prefix_sha = _file_sha(args.prefix, 12) if args.prefix else "-"
    parts = [
        f"m{model_sha}", f"r{rom_sha}", f"g{args.game}", f"l{args.level}",
        f"p{prefix_sha}", f"sm{args.start_marker}",
        f"sx{args.start_x}", f"sy{args.start_y}",
        f"gx{args.goal_x}", f"tl{args.target_level}",
        f"beam{args.beam}", f"step{args.step}", f"mf{args.max_frames}",
        f"stride{args.stride}", f"fp{args.fingerprint}", f"dm{getattr(args, 'death_mode', 'y')}",
        f"q{args.query}", f"bo{args.backoff}", f"rf{args.rollout_frames}",
        f"er{_file_sha(args.expert_route, 12) if args.expert_route else '-'}",
        f"act{'-'.join(f'{int(a):02x}' for a in (args.actions or ()))}",
        "cv2",  # 2026-11-08 契约：OAM 布局/逐帧生命锁存/特征编码/死亡配置
    ]
    return "-".join(parts)


def _case_tag(case: dict) -> str:
    return (f"{RUN_TAG}_f{int(case['frame']):05d}_b{int(case['bits']):02x}"
            f"_k{int(case['frames']):02d}")


def _part_path(case: dict) -> Path:
    return Path(ARGS.parts_dir) / f"{_case_tag(case)}.npz"


def _normalize(r: dict) -> dict:
    """worker 结果 → 可落盘/可合并的规范记录。"""
    case = r["case"]
    if r["ok"]:
        rollout = r["teacher"]
        ds = rollout.dataset()
        n = int(ds["X"].shape[0])
        q = np.zeros(n, dtype=np.uint8)
        q[0] = 1
        return {"ok": True, "case": case, "X": ds["X"], "y": ds["y"],
                "diag": ds["diag"], "query": q,
                "frames": int(rollout.frames), "end_x": int(rollout.end_x),
                "search_s": float(rollout.search_elapsed_s),
                "query_reason": str(r.get("query_reason", ""))}
    teacher = r["teacher"]
    segs = getattr(teacher, "segments", None) if teacher is not None else None
    return {"ok": False, "case": case,
            "X0": np.asarray(r["ram0"], dtype=np.uint8).reshape(1, -1),
            "diag0": np.asarray(r["diag0"], dtype=np.int16).reshape(1, -1),
            "reason": str(r["reason"]),
            "stuck_x": int(getattr(teacher, "stuck_x", 0)),
            "search_s": float(getattr(teacher, "search_elapsed_s", 0.0)),
            "query_reason": str(r.get("query_reason", "")),
            "segments": (np.asarray(segs, dtype=np.int32).reshape(-1, 2)
                         if segs else np.zeros((0, 2), dtype=np.int32))}


def _save_part(path: Path, rec: dict) -> None:
    payload: dict[str, Any] = {
        "ok": np.asarray([1 if rec["ok"] else 0], dtype=np.uint8),
        "case": np.asarray([[int(rec["case"]["frame"]),
                             int(rec["case"]["frames"]),
                             int(rec["case"]["bits"])]], dtype=np.int32),
    }
    for key in ("X", "y", "diag", "query", "X0", "diag0", "segments"):
        if key in rec:
            payload[key] = rec[key]
    for key in ("frames", "end_x", "stuck_x"):
        if key in rec:
            payload[key] = np.asarray([int(rec[key])], dtype=np.int32)
    if "search_s" in rec:
        payload["search_s"] = np.asarray([float(rec["search_s"])], dtype=np.float32)
    if "reason" in rec:
        payload["reason"] = np.asarray([rec["reason"]], dtype=str)
    if "query_reason" in rec:
        payload["query_reason"] = np.asarray([rec["query_reason"]], dtype=str)
    payload["run_tag"] = np.asarray([str(rec.get("run_tag", ""))], dtype=str)
    payload["query_sha"] = np.asarray([str(rec.get("query_sha", ""))], dtype=str)
    payload["max_seconds"] = np.asarray([float(rec.get("max_seconds", 0.0))],
                                        dtype=np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)


def _load_part(path: Path) -> dict:
    d = np.load(path, allow_pickle=False)
    ok = bool(int(d["ok"][0]))
    case = {"frame": int(d["case"][0, 0]), "frames": int(d["case"][0, 1]),
            "bits": int(d["case"][0, 2])}
    rec: dict[str, Any] = {"ok": ok, "case": case}
    for key in ("X", "y", "diag", "query", "X0", "diag0", "segments"):
        if key in d:
            rec[key] = np.asarray(d[key])
    for key in ("frames", "end_x", "stuck_x"):
        if key in d:
            rec[key] = int(d[key][0])
    if "search_s" in d:
        rec["search_s"] = float(d["search_s"][0])
    if "reason" in d:
        rec["reason"] = str(d["reason"][0])
    if "query_reason" in d:
        rec["query_reason"] = str(d["query_reason"][0])
    for key in ("run_tag", "query_sha"):
        if key in d:
            rec[key] = str(d[key][0])
    if "max_seconds" in d:
        rec["max_seconds"] = float(d["max_seconds"][0])
    return rec


def main(argv=None) -> int:
    global PROFILE, POLICY, ARGS, RUN_TAG, EXPERT_ACTIONS
    args = _parse(argv)
    ARGS = args
    try:
        PROFILE = load_profile(args.game)
        spec = load_level_entry(args.game, args.level)
        policy = LocalPolicy(os.path.expanduser(args.model))
        cases = _load_cases(args.suite)
    except (KeyError, OSError, RouteError, LocalPolicyError, ValueError) as exc:
        print(f"relabel: {exc}", file=sys.stderr)
        return 2
    POLICY = policy
    args.target_level = int(spec["target_level"])
    if args.target_level < 0:
        print("relabel: level 没配置 target_level", file=sys.stderr)
        return 2
    if args.goal_x is None:
        args.goal_x = -1 if spec["goal_x"] is None else int(spec["goal_x"])
    if args.prefix is None:
        args.prefix = spec.get("prefix")
    if args.start_marker < 0:
        args.start_marker = int(spec.get("start_marker", -1))
    if args.start_x is None:
        args.start_x = spec.get("start_x")
    if args.start_y is None:
        args.start_y = spec.get("start_y")
    args.actions = _parse_actions(spec, args.actions)
    if args.death_mode is None:
        args.death_mode = str(spec.get("death_mode", "y"))
    if args.query == "divergence" and args.expert_route is None:
        args.expert_route = f"data/routes/{args.game}_{args.level}.json"
    if args.query == "divergence":
        if not Path(args.expert_route).is_file():
            print(f"relabel: 专家 route 不存在：{args.expert_route}", file=sys.stderr)
            return 2
        EXPERT_ACTIONS = _flat_actions(args.expert_route)
    if not Path(os.path.expanduser(args.rom or PROFILE.rom)).is_file():
        print(f"relabel: ROM 不存在：{args.rom or PROFILE.rom}", file=sys.stderr)
        return 2
    if args.rom:
        PROFILE.rom = args.rom
    if args.prefix and not Path(args.prefix).is_file():
        print(f"relabel: prefix 不存在：{args.prefix}", file=sys.stderr)
        return 2

    out = Path(args.out).expanduser()
    hard_path = Path(args.hard_out or (
        str(out.with_suffix("")) + "_hard.npz")).expanduser()
    parts_dir = Path(args.parts_dir or (
        str(out.with_suffix("")) + "_parts")).expanduser()
    ARGS.parts_dir = str(parts_dir)
    RUN_TAG = args.cache_tag or _run_tag(args, args.rom or PROFILE.rom)

    xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    ds: list[np.ndarray] = []
    qs: list[np.ndarray] = []
    hard_x: list[np.ndarray] = []
    hard_d: list[np.ndarray] = []
    hard_case: list[list[int]] = []
    hard_reason: list[str] = []
    hard_stuck: list[int] = []
    n_ok = 0

    def _ingest(rec: dict) -> None:
        nonlocal n_ok
        case = rec["case"]
        if not rec["ok"]:
            hard_x.append(np.asarray(rec["X0"], dtype=np.uint8))
            hard_d.append(np.asarray(rec["diag0"], dtype=np.int16))
            hard_case.append([int(case["frame"]), int(case["frames"]),
                              int(case["bits"])])
            hard_reason.append(str(rec.get("reason", "")))
            hard_stuck.append(int(rec.get("stuck_x", 0)))
            print(f"HARD frame={case['frame']} bits={hex(case['bits'])} "
                  f"k={case['frames']} reason={rec.get('reason', '')} "
                  f"query={rec.get('query_reason', '')} "
                  f"stuck={rec.get('stuck_x', 0)}", flush=True)
            return
        n = int(rec["X"].shape[0])
        xs.append(np.asarray(rec["X"], dtype=np.uint8))
        ys.append(np.asarray(rec["y"], dtype=np.uint8))
        ds.append(np.asarray(rec["diag"], dtype=np.int16))
        qs.append(np.asarray(rec["query"], dtype=np.uint8))
        n_ok += 1
        print(f"OK frame={case['frame']} bits={hex(case['bits'])} "
              f"k={case['frames']} samples={n} frames={rec.get('frames', n)} "
              f"end_x={rec.get('end_x', '?')} "
              f"search_s={float(rec.get('search_s', 0.0)):.1f}", flush=True)

    # 不能只看文件是否存在：换学生模型/搜索配置后，旧缓存必须失效；
    # 即使同一模型，也要在 worker 里回放学生到偏离态并比对 RAM 哈希。
    pending = list(cases)
    cached = 0

    print(f"relabel: model={POLICY.path} cases={len(cases)} pending={len(pending)} "
          f"cached={cached} workers={args.workers} goal_x={args.goal_x} "
          f"target_level={args.target_level} cache_tag={RUN_TAG}",
          file=sys.stderr)
    t0 = time.perf_counter()

    if pending:
        with get_context("fork").Pool(min(int(args.workers), len(pending))) as pool:
            for r in pool.imap_unordered(_run_case, pending):
                rec = r["rec"]
                if r.get("cached"):
                    cached += 1
                else:
                    _save_part(_part_path(rec["case"]), rec)
                _ingest(rec)

    if hard_x:
        hard_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            hard_path,
            X=np.concatenate(hard_x, axis=0),
            diag=np.concatenate(hard_d, axis=0),
            case=np.asarray(hard_case, dtype=np.int32),
            reason=np.asarray(hard_reason, dtype=str),
            stuck_x=np.asarray(hard_stuck, dtype=np.int32),
        )
        print(f"saved hard examples {hard_path} n={len(hard_x)}", file=sys.stderr)

    if not xs:
        print(f"relabel: no recovery trajectories ({n_ok}/{len(cases)}); "
              f"elapsed={time.perf_counter() - t0:.1f}s", file=sys.stderr)
        return 1
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        X=np.concatenate(xs, axis=0),
        y=np.concatenate(ys, axis=0).astype(np.uint8),
        diag=np.concatenate(ds, axis=0),
        query=np.concatenate(qs, axis=0),
    )
    total = sum(int(x.shape[0]) for x in xs)
    print(f"saved {out} X=({total},2048) trajectories={n_ok}/{len(cases)} "
          f"hard={len(hard_x)} cached={cached} "
          f"elapsed={time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
