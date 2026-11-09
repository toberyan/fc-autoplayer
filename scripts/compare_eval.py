#!/usr/bin/env python3
"""成对扰动回归：同一 suite 上比较基线模型与候选模型。

    PYTHONPATH=src .venv314/bin/python scripts/compare_eval.py \\
        --baseline models/fc_smb_local_policy_aug.npz \\
        --candidate models/fc_smb_local_policy_dynamic.npz \\
        --suite data/eval/smb_1-1_sealed_seed20261109.json

逐 case 输出 fixed / regressed / both_fail，并写 JSON。退出码：
0 = 无回归；1 = 有回归；2 = 参数/运行错误。
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
_EVAL = _REPO / "scripts" / "eval_local_policy.py"
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def _parse(argv):
    ap = argparse.ArgumentParser(prog="compare_eval.py")
    ap.add_argument("--baseline", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--suite", required=True)
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count() or 1))
    ap.add_argument("--out", default=None)
    ap.add_argument("--cache-dir", default="runs/eval_cache",
                    help="单模型评测结果缓存目录")
    ap.add_argument("--no-cache", action="store_true", help="禁用缓存，强制重跑")
    return ap.parse_args(argv)


_CODE_FILES = (
    _REPO / "src" / "fca" / "live.py",
    _REPO / "src" / "fca" / "replay.py",
    _REPO / "src" / "fca" / "route.py",
    _REPO / "src" / "fca" / "config.py",
    _REPO / "src" / "fca" / "decide" / "local_model.py",
    _REPO / "configs" / "games.toml",
)


def _code_sha() -> str:
    h = hashlib.sha256()
    for f in _CODE_FILES:
        h.update(str(f).encode())
        h.update(_file_sha(f).encode())
    return h.hexdigest()[:20]


def _emu_sha() -> str:
    try:
        import importlib.metadata as md
        return f"nespy={md.version('nes-py')};numpy={md.version('numpy')}"
    except Exception:  # noqa: BLE001
        return "unknown"


def _rom_sha(game: str) -> str:
    from fca.config import load_profile
    from fca.route import rom_md5
    return rom_md5(load_profile(game).rom)


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(model: str, suite: str, workers: int, args):
    model_p = Path(model).expanduser()
    suite_p = Path(suite).expanduser()
    model_sha = _file_sha(model_p)
    suite_sha = _file_sha(suite_p)
    eval_sha = _file_sha(_EVAL)
    rom_sha = _rom_sha(args.game)
    code_sha = _code_sha()
    emu_sha = _emu_sha()
    key = hashlib.sha256(
        f"{model_sha}:{suite_sha}:{eval_sha}:{rom_sha}:{code_sha}:{emu_sha}"
        .encode()).hexdigest()[:20]
    cache_dir = Path(args.cache_dir).expanduser()
    cache_path = cache_dir / f"{key}.json"
    if not args.no_cache and cache_path.is_file():
        try:
            d = json.loads(cache_path.read_text())
            if (d.get("model_sha") == model_sha
                    and d.get("suite_sha") == suite_sha
                    and d.get("eval_sha") == eval_sha
                    and d.get("rom_sha") == rom_sha
                    and d.get("code_sha") == code_sha
                    and d.get("emu_sha") == emu_sha):
                cases = {tuple(int(v) for v in k.split(",")): bool(x)
                         for k, x in d["cases"].items()}
                return cases, str(d["summary"]), True
        except (OSError, ValueError, KeyError, TypeError):
            pass

    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO / "src") + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [sys.executable, str(_EVAL), "--model", str(model_p),
           "--suite", str(suite_p), "--workers", str(workers),
           "--game", str(args.game)]
    p = subprocess.run(cmd, capture_output=True, text=True, env=env)
    if p.returncode not in (0, 1):
        raise RuntimeError(f"eval 失败 rc={p.returncode}: {p.stderr[-800:]}")
    cases: dict[tuple[int, int, int], bool] = {}
    summary = ""
    for line in p.stdout.splitlines():
        line = line.strip()
        if line.startswith("("):
            try:
                pf, bits, k, clear, _death, _max_wx, _end = ast.literal_eval(line)
            except (ValueError, SyntaxError):
                continue
            cases[(int(pf), int(bits, 0), int(k))] = int(clear) > 0
        elif line.startswith("SUMMARY"):
            summary = line
    if not args.no_cache:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({
            "model": str(model_p), "suite": str(suite_p),
            "model_sha": model_sha, "suite_sha": suite_sha,
            "eval_sha": eval_sha, "rom_sha": rom_sha,
            "code_sha": code_sha, "emu_sha": emu_sha, "summary": summary,
            "cases": {",".join(str(x) for x in k): v
                      for k, v in cases.items()},
        }, separators=(",", ":")) + "\n")
    return cases, summary, False


def main(argv=None) -> int:
    args = _parse(argv)
    try:
        base, base_sum, base_cached = _run(
            args.baseline, args.suite, args.workers, args)
        cand, cand_sum, cand_cached = _run(
            args.candidate, args.suite, args.workers, args)
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"compare: {exc}", file=sys.stderr)
        return 2
    if set(base) != set(cand):
        print("compare: 两个模型的 case 集合不一致", file=sys.stderr)
        return 2
    keys = sorted(base)
    fixed = [k for k in keys if not base[k] and cand[k]]
    regressed = [k for k in keys if base[k] and not cand[k]]
    both_fail = [k for k in keys if not base[k] and not cand[k]]
    print(f"BASELINE{' (cached)' if base_cached else ''} {base_sum}")
    print(f"CANDIDATE{' (cached)' if cand_cached else ''} {cand_sum}")
    print(f"PAIRED base_pass={sum(base.values())}/{len(keys)} "
          f"cand_pass={sum(cand.values())}/{len(keys)} "
          f"fixed={len(fixed)} regressed={len(regressed)} "
          f"both_fail={len(both_fail)}")
    for label, items in (("FIXED", fixed), ("REGRESSED", regressed),
                         ("BOTH_FAIL", both_fail)):
        for k in items:
            print(f"{label} frame={k[0]} bits={hex(k[1])} k={k[2]}")
    payload = {
        "baseline": str(args.baseline),
        "candidate": str(args.candidate),
        "suite": str(args.suite),
        "baseline_summary": base_sum,
        "candidate_summary": cand_sum,
        "paired": {
            "base_pass": sum(base.values()), "cand_pass": sum(cand.values()),
            "total": len(keys), "fixed": [list(k) for k in fixed],
            "regressed": [list(k) for k in regressed],
            "both_fail": [list(k) for k in both_fail],
        },
    }
    if args.out:
        p = Path(args.out).expanduser()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2) + "\n")
    return 0 if not regressed else 1


if __name__ == "__main__":
    raise SystemExit(main())
