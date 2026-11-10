#!/usr/bin/env python3
"""训练本地策略（行为克隆）并导出 numpy ``.npz``。

    PYTHONPATH=src .venv/bin/python scripts/train_local_policy.py \\
        --data data/local_policy/smb_1-1_expert.npz \\
        --out models/fc_smb_local_policy.npz

训练只依赖 scikit-learn（``.venv``）；导出后推理只依赖 numpy，内核侧
``.venv314`` 可直接加载。输入是 2048 字节 NES RAM，输出是 8 bit 按键。
"""
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))

from fca.decide.local_model import normalize_batch  # noqa: E402


def _parse(argv):
    ap = argparse.ArgumentParser(prog="train_local_policy.py")
    ap.add_argument("--data", action="append", required=True,
                    help="采集脚本输出的 .npz；可重复给多个（专家 + 恢复轨迹）")
    ap.add_argument("--out", default="models/fc_smb_local_policy.npz")
    ap.add_argument("--hidden", nargs="+", type=int, default=[256, 128])
    ap.add_argument("--max-iter", type=int, default=800)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--alpha", type=float, default=1e-5)
    ap.add_argument("--n-iter-no-change", type=int, default=50)
    ap.add_argument("--dedupe", action="store_true", help="按 RAM 内容去重（保留首个标签）")
    ap.add_argument("--max-samples", type=int, default=0, help="0=全部；否则随机抽样")
    ap.add_argument("--balance", action="store_true",
                    help="按类别复制到同样本数（启动/菜单等极小类必需）")
    ap.add_argument("--action-history", action="store_true",
                    help="输入追加上一帧实际按键的 8 bit（2056 维）")
    ap.add_argument("--allow-derived-history", action="store_true",
                    help="旧数据缺 prev_action 时允许按上一行标签推导（会丢轨迹边界）")
    ap.add_argument("--rom-md5", default="",
                    help="可选：训练数据对应的 ROM payload md5（写入模型 provenance）")
    ap.add_argument("--backend", default="",
                    help="可选：模拟器/后端标识（如 FCEUX 2.6.5 / nes-py）")
    ap.add_argument("--frame-semantics", default="",
                    help="可选：帧语义（如 state frame f + action applied on f）")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    xs = []
    ys = []
    qs = []
    for path in args.data:
        p = Path(path).expanduser()
        if not p.is_file():
            print(f"train: 数据不存在：{p}", file=sys.stderr)
            return 2
        d = np.load(p, allow_pickle=False)
        if "X" not in d or "y" not in d:
            print(f"train: {p} 缺 X/y", file=sys.stderr)
            return 2
        xf = np.asarray(d["X"], dtype=np.uint8)
        yf = np.asarray(d["y"], dtype=np.uint8)
        if args.action_history:
            if "prev_action" in d:
                prev = np.asarray(d["prev_action"], dtype=np.uint8).reshape(-1)
                if len(prev) != len(yf):
                    print(f"train: {p} prev_action 长度不符", file=sys.stderr)
                    return 2
            elif args.allow_derived_history:
                prev = np.zeros(len(yf), dtype=np.uint8)
                if len(yf) > 1:
                    prev[1:] = yf[:-1]
            else:
                print(f"train: {p} 缺 prev_action；动作历史训练拒绝静默推导"
                      "（旧数据可加 --allow-derived-history）", file=sys.stderr)
                return 2
            bits = ((prev[:, None] >> np.arange(8, dtype=np.uint8)) & 1)
            xf = np.concatenate([xf, bits.astype(np.uint8)], axis=1)
        xs.append(xf)
        ys.append(yf)
        if "query" in d:
            q = np.asarray(d["query"], dtype=np.uint8).reshape(-1)
            if len(q) != len(d["y"]):
                print(f"train: {p} query 长度不符", file=sys.stderr)
                return 2
        else:
            q = np.zeros(len(d["y"]), dtype=np.uint8)
        qs.append(q)
    x = np.concatenate(xs, axis=0)
    y = np.concatenate(ys, axis=0).astype(np.int64)
    query = np.concatenate(qs).astype(bool)
    expect_dim = 0x0800 + (8 if args.action_history else 0)
    if x.ndim != 2 or x.shape[1] != expect_dim:
        print(f"train: X 形状必须是 (N, {expect_dim})，得到 {x.shape}",
              file=sys.stderr)
        return 2

    if args.dedupe:
        seen: dict[bytes, int] = {}
        keep: list[int] = []
        conflicts = 0
        for i, row in enumerate(x):
            h = hashlib.blake2b(row.tobytes(), digest_size=8).digest()
            j = seen.get(h)
            if j is None:
                seen[h] = i
                keep.append(i)
            else:
                # 去重保留首行标签，但不能丢掉“这是查询点”的身份。
                query[j] = bool(query[j]) or bool(query[i])
                if int(y[j]) != int(y[i]):
                    conflicts += 1
        x, y, query = x[keep], y[keep], query[keep]
        print(f"train: dedupe {len(keep)} unique (conflicts={conflicts})")

    if args.max_samples and 0 < int(args.max_samples) < len(y):
        rng = np.random.default_rng(int(args.seed))
        idx = rng.choice(len(y), size=int(args.max_samples), replace=False)
        idx.sort()
        x, y, query = x[idx], y[idx], query[idx]
        print(f"train: subsample {len(y)}")

    if args.balance:
        rng = np.random.default_rng(int(args.seed))
        uniq, counts = np.unique(y, return_counts=True)
        target = int(counts.max())
        picks = [np.arange(len(y))]
        for cls, n in zip(uniq, counts):
            if int(n) < target:
                pool = np.flatnonzero(y == cls)
                picks.append(rng.choice(pool, size=target - int(n), replace=True))
        if len(picks) > 1:
            idx = np.concatenate(picks)
            x, y, query = x[idx], y[idx], query[idx]
            print(f"train: balance -> {dict(zip(*[c.tolist() for c in np.unique(y, return_counts=True)]))}")

    try:
        from sklearn.neural_network import MLPClassifier
    except ImportError as exc:
        print(f"train: 需要 scikit-learn（用 .venv/bin/python）：{exc}", file=sys.stderr)
        return 2

    uniq, counts = np.unique(y, return_counts=True)
    print(f"train: samples={len(y)} classes={dict(zip(uniq.tolist(), counts.tolist()))}")
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(int(v) for v in args.hidden),
        activation="relu",
        solver="adam",
        alpha=float(args.alpha),
        batch_size=128,
        learning_rate_init=1e-3,
        max_iter=int(args.max_iter),
        shuffle=True,
        random_state=int(args.seed),
        verbose=bool(args.verbose),
        n_iter_no_change=int(args.n_iter_no_change),
    )
    x_train = normalize_batch(x, with_history=bool(args.action_history))
    clf.fit(x_train, y)
    acc = float(clf.score(x_train, y))
    n_query = int(query.sum())
    if n_query:
        qacc = float(clf.score(x_train[query], y[query]))
        print(f"train: accuracy={acc:.4f} query_accuracy={qacc:.4f} "
              f"query_n={n_query} iters={clf.n_iter_}")
    else:
        print(f"train: accuracy={acc:.4f} iters={clf.n_iter_}")

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": clf.classes_.astype(np.int64),
        "input_dim": np.asarray([x.shape[1]], dtype=np.int64),
        "train_accuracy": np.asarray([acc], dtype=np.float32),
        "n_samples": np.asarray([len(y)], dtype=np.int64),
        "n_query": np.asarray([n_query], dtype=np.int64),
    }
    if args.rom_md5:
        payload["rom_md5"] = np.asarray(str(args.rom_md5).strip().lower())
    if args.backend:
        payload["backend"] = np.asarray(str(args.backend))
    if args.frame_semantics:
        payload["frame_semantics"] = np.asarray(str(args.frame_semantics))
    for i, (w, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        payload[f"w{i}"] = np.asarray(w, dtype=np.float32)
        payload[f"b{i}"] = np.asarray(b, dtype=np.float32)
    np.savez_compressed(out, **payload)
    print(f"saved {out} layers={[int(w.shape[0]) for w in clf.coefs_]} "
          f"out={len(clf.classes_)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
