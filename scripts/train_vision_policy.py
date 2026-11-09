#!/usr/bin/env python3
"""训练纯视觉策略：最近 stack 帧灰度画面 → 按键。

    PYTHONPATH=src .venv/bin/python scripts/train_vision_policy.py \\
        --data data/local_policy/smb_1-1_vision.npz \\
        --out models/fc_smb_vision_policy.npz --stack 4

导出与 ``LocalPolicy`` 兼容的 npz（input_dim = stack*H*W）。
推理只看画面；RAM 不在输入里。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from fca.vision import PREPROCESS_VERSION, build_feature

_REPO = Path(__file__).resolve().parents[1]


def _parse(argv):
    ap = argparse.ArgumentParser(prog="train_vision_policy.py")
    ap.add_argument("--data", action="append", required=True)
    ap.add_argument("--out", default="models/fc_smb_vision_policy.npz")
    ap.add_argument("--stack", type=int, default=4)
    ap.add_argument("--hidden", nargs="+", type=int, default=[256, 128])
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--n-iter-no-change", type=int, default=30)
    ap.add_argument("--alpha", type=float, default=1e-5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--query-weight", type=float, default=3.0)
    ap.add_argument("--suffix-weight", type=float, default=0.5)
    ap.add_argument("--expert-weight", type=float, default=1.0)
    ap.add_argument("--no-weight", action="store_true")
    ap.add_argument("--class-weight-power", type=float, default=0.0,
                    help="温和反频率类权重指数（0=关；0.5 推荐基线）")
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = _parse(argv)
    trajs = []
    for path in args.data:
        p = Path(path).expanduser()
        if not p.is_file():
            print(f"vision-train: 数据不存在：{p}", file=sys.stderr)
            return 2
        d = np.load(p, allow_pickle=False)
        if "F" not in d or "y" not in d:
            print(f"vision-train: {p} 缺 F/y", file=sys.stderr)
            return 2
        pre = str(d["preprocess"]) if "preprocess" in d else "legacy"
        if pre != PREPROCESS_VERSION:
            print(f"vision-train: {p} preprocess={pre} != {PREPROCESS_VERSION}；"
                  f"请重新采集", file=sys.stderr)
            return 2
        trajs.append({k: d[k] for k in d.files})

    all_y = np.concatenate([np.asarray(t["y"], dtype=np.int64).reshape(-1)
                            for t in trajs])
    classes = np.unique(all_y)
    stack = max(1, int(args.stack))
    f0 = np.asarray(trajs[0]["F"])
    if f0.ndim != 3:
        print(f"vision-train: F 形状不符 {f0.shape}", file=sys.stderr)
        return 2
    fh, fw = f0.shape[1:]
    feats = []
    labels = []
    weights = []
    for t in trajs:
        f = np.asarray(t["F"], dtype=np.uint8)
        y = np.asarray(t["y"], dtype=np.int64).reshape(-1)
        if f.shape[1:] != (fh, fw) or len(f) != len(y):
            print(f"vision-train: 轨迹形状不一致 {f.shape}/{y.shape}", file=sys.stderr)
            return 2
        q = (np.asarray(t["query"], dtype=bool).reshape(-1)
             if "query" in t else np.zeros(len(y), dtype=bool))
        pre_frames = (np.asarray(t["pre_frames"], dtype=np.uint8)
                      if "pre_frames" in t else None)
        pre_actions = (np.asarray(t["pre_actions"], dtype=np.int64).reshape(-1)
                       if "pre_actions" in t else None)
        is_recovery = bool(q.any())
        for i in range(len(y)):
            if q[i] and pre_frames is not None:
                frames = pre_frames
                last = int(pre_actions[-1]) if pre_actions is not None and len(pre_actions) else 0
            else:
                frames = f[max(0, i - stack + 1):i + 1]
                last = int(y[i - 1]) if i > 0 else 0
            feats.append(build_feature(frames, last, classes, stack))
            labels.append(int(y[i]))
            if args.no_weight:
                weights.append(1.0)
            elif q[i]:
                weights.append(float(args.query_weight))
            elif is_recovery:
                weights.append(float(args.suffix_weight))
            else:
                weights.append(float(args.expert_weight))
    feat = np.stack(feats)
    y = np.asarray(labels, dtype=np.int64)
    w = np.asarray(weights, dtype=np.float32)
    if args.class_weight_power > 0:
        cnt = {int(c): int((y == c).sum()) for c in classes}
        cw = {c: min(2.0, max(0.5, (len(y) / (len(classes) * n)) **
                            float(args.class_weight_power)))
              for c, n in cnt.items() if n > 0}
        w = w * np.asarray([cw[int(c)] for c in y], dtype=np.float32)
        print(f"vision-train: class_weights="
              f"{ {c: round(v, 3) for c, v in cw.items()} }")
    if args.max_samples and 0 < int(args.max_samples) < len(y):
        rng = np.random.default_rng(int(args.seed))
        idx = rng.choice(len(y), size=int(args.max_samples), replace=False)
        idx.sort()
        feat, y, w = feat[idx], y[idx], w[idx]
    try:
        from sklearn.neural_network import MLPClassifier
    except ImportError as exc:
        print(f"vision-train: 需要 scikit-learn（.venv）：{exc}", file=sys.stderr)
        return 2

    uniq, counts = np.unique(y, return_counts=True)
    print(f"vision-train: frames={len(y)} stack={stack} input={feat.shape[1]} "
          f"classes={dict(zip(uniq.tolist(), counts.tolist()))}")
    clf = MLPClassifier(
        hidden_layer_sizes=tuple(int(v) for v in args.hidden),
        activation="relu", solver="adam", alpha=float(args.alpha),
        batch_size=128, learning_rate_init=1e-3, max_iter=int(args.max_iter),
        shuffle=True, random_state=int(args.seed), verbose=bool(args.verbose),
        n_iter_no_change=int(args.n_iter_no_change),
    )
    xf = feat.astype(np.float32) / 255.0
    clf.fit(xf, y, sample_weight=w)
    pred = clf.predict(xf)
    acc = float((pred == y).mean())
    print(f"vision-train: accuracy={acc:.4f} iters={clf.n_iter_}")
    for c in clf.classes_:
        mask = y == c
        recall = float((pred[mask] == c).mean()) if mask.any() else 0.0
        print(f"vision-train: class={int(c)} support={int(mask.sum())} "
              f"recall={recall:.4f}")

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "classes": clf.classes_.astype(np.int64),
        "input_dim": np.asarray([feat.shape[1]], dtype=np.int64),
        "frame_hw": np.asarray([fh, fw], dtype=np.int32),
        "stack": np.asarray([stack], dtype=np.int32),
        "train_accuracy": np.asarray([acc], dtype=np.float32),
        "n_samples": np.asarray([len(y)], dtype=np.int64),
        "preprocess": np.asarray(PREPROCESS_VERSION),
    }
    for i, (wgt, b) in enumerate(zip(clf.coefs_, clf.intercepts_)):
        payload[f"w{i}"] = np.asarray(wgt, dtype=np.float32)
        payload[f"b{i}"] = np.asarray(b, dtype=np.float32)
    np.savez_compressed(out, **payload)
    print(f"saved {out} layers={[int(w.shape[0]) for w in clf.coefs_]} "
          f"out={len(clf.classes_)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
