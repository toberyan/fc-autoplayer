"""M1 验收：ROM 普查（mapper / 可运行性）。

每个 ROM 独立子进程 + 超时，因为 nes-py 在部分恶意 ROM 上会段错误（实测 8.2.1 SIGSEGV），
一个坏 ROM 不能拖垮整个普查。

用法：
    python scripts/survey_roms.py [rom_root] [--json out.json]
"""
import argparse, glob, json, os, signal, sys
from collections import Counter
from multiprocessing import Process, Queue


def parse_ines(path):
    """直接从 iNES 头解析，不依赖模拟器，保证构造失败也能报出 mapper。"""
    with open(path, "rb") as f:
        h = f.read(16)
    if len(h) < 16 or h[:4] != b"NES\x1a":
        return None
    return {
        "mapper": (h[7] & 0xF0) | (h[6] >> 4),
        "prg_kb": 16 * h[4],
        "chr_kb": 8 * h[5],
        "header_pad_zero": h[11:16] == b"\x00" * 5,
    }


def _child(path, q):
    try:
        import warnings
        warnings.filterwarnings("ignore")
        import numpy as np
        from nes_py.nes_env import NESEnv
        env = NESEnv(path)
        env.reset()
        for _ in range(5):
            # 9.x 的动作空间是 Discrete(9)，8.x 是 MultiBinary(8)；
            # 用 action_space.sample() 自适配，别硬编码数组（9.x 会 TypeError）
            env.step(env.action_space.sample())
        env.close()
        q.put(("runnable", ""))
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        # 只留最后三行调用栈，够定位又不淹没输出
        tail = " | ".join(line.strip() for line in tb.strip().splitlines()[-3:])
        q.put(("error", f"{type(e).__name__}: {str(e)[:120]} @ {tail[:300]}"))


def probe(path, timeout=20):
    q = Queue()
    p = Process(target=_child, args=(path, q))
    p.start()
    p.join(timeout)
    if p.is_alive() and p.pid:
        os.kill(p.pid, signal.SIGKILL)
        p.join()
        return "timeout", ""
    if p.exitcode and p.exitcode < 0:
        return "crash", f"signal {-p.exitcode}"
    if q.empty():
        return "crash", f"exit {p.exitcode}"
    return q.get()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", nargs="?", default=os.path.expanduser("~/Documents/FC游戏/roms"))
    ap.add_argument("--json", default="data/rom_survey.json")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    roms = sorted(glob.glob(os.path.join(args.root, "**", "*.nes"), recursive=True))
    if args.limit:
        roms = roms[: args.limit]
    print(f"TOTAL {len(roms)}", flush=True)

    rows = []
    for i, path in enumerate(roms, 1):
        head = parse_ines(path) or {}
        status, detail = probe(path)
        rows.append({
            "path": os.path.relpath(path, args.root),
            "size": os.path.getsize(path),
            "status": status,
            "detail": detail,
            **head,
        })
        if i % 25 == 0 or status != "runnable":
            print(f"  [{i}/{len(roms)}] {status:9s} {rows[-1]['path'][:60]}", flush=True)

    runnable = [r for r in rows if r["status"] == "runnable"]
    print(f"\nRUNNABLE {len(runnable)}/{len(rows)}")
    print("BY_STATUS", dict(Counter(r["status"] for r in rows)))
    print("MAPPERS_ALL", dict(sorted(Counter(r.get("mapper") for r in rows).items(), key=lambda kv: -kv[1])))
    print("MAPPERS_RUNNABLE", dict(sorted(Counter(r.get("mapper") for r in runnable).items(), key=lambda kv: -kv[1])))
    print("BY_DETAIL", dict(Counter(r["detail"].split(":")[0][:50] for r in rows if r["status"] != "runnable").most_common(8)))

    os.makedirs(os.path.dirname(args.json) or ".", exist_ok=True)
    with open(args.json, "w", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)
    print("WROTE", args.json)


if __name__ == "__main__":
    main()
