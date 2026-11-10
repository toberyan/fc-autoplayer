"""本地小模型策略：numpy 前向，逐帧把 RAM 映射成按键位。

模型由 ``scripts/train_local_policy.py`` 用行为克隆训练并导出为 ``.npz``
（``w0/b0/...`` + ``classes``）。推理不依赖 torch/sklearn，内核侧
（``.venv314``）也能直接跑；单帧 2048→256→128 在 CPU 上约几十微秒。

术语：这是“本地模型”而不是“本地规则”——输入是完整的 2 KB NES RAM，
输出是 8 bit 按键；模型文件与训练数据都在本机，不联网。
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

# SMB 的 RAM 大小（$0000-$07FF）；训练和推理都按这个长度校验，避免静默错位。
NES_RAM_BYTES = 0x0800


class LocalPolicyError(ValueError):
    """模型文件缺失/字段不对/输入长度不对。"""


def _conv2d(x: np.ndarray, w: np.ndarray, b: np.ndarray, *,
            stride: int, pad: int) -> np.ndarray:
    """channel-first 2D 卷积（numpy im2col，部署侧不依赖 torch）。"""
    c, h, wd = x.shape
    kh, kw = w.shape[2], w.shape[3]
    if pad:
        x = np.pad(x, ((0, 0), (pad, pad), (pad, pad)))
    win = np.lib.stride_tricks.sliding_window_view(
        x, (kh, kw), axis=(1, 2))
    if stride > 1:
        win = win[:, ::stride, ::stride]
    oh, ow = win.shape[1], win.shape[2]
    patches = win.transpose(1, 2, 0, 3, 4).reshape(oh * ow, c * kh * kw)
    out = patches @ w.reshape(w.shape[0], -1).T + b
    return out.reshape(oh, ow, w.shape[0]).transpose(2, 0, 1)


def _maxpool2(x: np.ndarray) -> np.ndarray:
    c, h, w = x.shape
    h2, w2 = h // 2 * 2, w // 2 * 2
    x = x[:, :h2, :w2]
    return x.reshape(c, h2 // 2, 2, w2 // 2, 2).max(axis=(2, 4))


def encode_observation(ram, prev_bits: int = 0, *, with_history: bool = False):
    """统一特征编码：RAM/255；动作历史位保持 0/1（不能再除 255）。"""
    ram_arr = np.asarray(ram, dtype=np.float32)
    if ram_arr.shape != (NES_RAM_BYTES,):
        raise LocalPolicyError(
            f"RAM 输入形状必须是 ({NES_RAM_BYTES},)，得到 {ram_arr.shape}")
    x = ram_arr / 255.0
    if with_history:
        hist = np.zeros(8, dtype=np.float32)
        for i in range(8):
            hist[i] = float((int(prev_bits) >> i) & 1)
        x = np.concatenate([x, hist])
    return x


def normalize_batch(x, *, with_history: bool = False) -> np.ndarray:
    """训练批编码：与 ``encode_observation`` 逐元素一致。"""
    arr = np.asarray(x, dtype=np.float32).copy()
    if with_history:
        hist = arr[:, NES_RAM_BYTES:].copy()
        arr = arr / 255.0
        arr[:, NES_RAM_BYTES:] = hist
    else:
        arr = arr / 255.0
    return arr


class LocalPolicy:
    """一个已导出的 numpy 策略：RAM/视觉 MLP，或视觉 CNN。"""

    def __init__(self, path: str | Path) -> None:
        p = Path(path).expanduser()
        if not p.is_file():
            raise LocalPolicyError(f"本地策略模型不存在：{p}")
        try:
            data = np.load(p, allow_pickle=False)
        except (OSError, ValueError) as exc:
            raise LocalPolicyError(f"本地策略模型无法读取：{p}：{exc}") from exc

        if "classes" not in data:
            raise LocalPolicyError(f"本地策略模型缺 classes：{p}")
        self.input_dim = (int(np.asarray(data["input_dim"]).reshape(-1)[0])
                          if "input_dim" in data else NES_RAM_BYTES)
        self.frame_hw = (tuple(int(v) for v in np.asarray(data["frame_hw"]).reshape(-1))
                         if "frame_hw" in data else None)
        self.stack = (int(np.asarray(data["stack"]).reshape(-1)[0])
                      if "stack" in data else 1)
        self.classes = np.asarray(data["classes"], dtype=np.int64).reshape(-1)
        if self.classes.size < 1:
            raise LocalPolicyError(f"本地策略模型 classes 为空：{p}")
        self.arch = (str(np.asarray(data["arch"]).reshape(-1)[0])
                     if "arch" in data else "mlp")
        if self.arch not in ("mlp", "cnn"):
            raise LocalPolicyError(f"不支持的模型结构 arch={self.arch}")
        if self.arch == "cnn":
            self._load_cnn(data, p)
            self.binary = False
            self.n_layers = 0
        else:
            self._load_mlp(data, p)
        self.path = p
        # 可选 provenance：训练时写入 ROM payload md5 / 后端 / 帧语义。
        # 老模型没有这些字段，加载仍兼容，但 check_rom() 会返回 "unverified"。
        self.rom_md5 = (str(np.asarray(data["rom_md5"]).reshape(-1)[0]).strip().lower()
                        if "rom_md5" in data else "")
        self.backend = (str(np.asarray(data["backend"]).reshape(-1)[0])
                        if "backend" in data else "")
        self.frame_semantics = (
            str(np.asarray(data["frame_semantics"]).reshape(-1)[0])
            if "frame_semantics" in data else "")
        # 两种输入契约：RAM（2048/2056）与画面特征（frame_hw × stack [+ 动作 one-hot]）。
        self.visual = self.frame_hw is not None
        if self.visual:
            if len(self.frame_hw) != 2:
                raise LocalPolicyError(f"视觉模型 frame_hw 必须是 2 维：{self.frame_hw}")
            fh, fw = self.frame_hw
            if fh < 1 or fw < 1 or self.stack < 1:
                raise LocalPolicyError(
                    f"视觉模型 frame_hw/stack 非法：{self.frame_hw}/{self.stack}")
            base = fh * fw * self.stack
            extra = int(self.input_dim) - base
            if extra == 0:
                # 早期权重只吃画面；部署时必须按同一布局构造特征。
                self.uses_action_history = False
            elif extra == int(self.classes.size):
                self.uses_action_history = True
            else:
                raise LocalPolicyError(
                    f"视觉模型维度 {self.input_dim} != {fh}x{fw}x{self.stack}"
                    f"（{base}）+ 动作 one-hot（0 或 {self.classes.size}）")
        elif self.input_dim in (NES_RAM_BYTES, NES_RAM_BYTES + 8):
            self.uses_action_history = self.input_dim == NES_RAM_BYTES + 8
        else:
            raise LocalPolicyError(
                f"不支持的模型输入维度 {self.input_dim}"
                f"（RAM 期望 2048/2056，或视觉模型提供 frame_hw/stack）")
        if self.arch == "cnn":
            fh, fw = self.frame_hw
            extra = int(self.input_dim) - fh * fw * self.stack
            flat = self.conv_layers[2][0].shape[0] * (fh // 8) * (fw // 8)
            if self.fc_weights[0][0].shape[1] != flat + extra:
                raise LocalPolicyError(
                    f"CNN 全连接输入 {self.fc_weights[0][0].shape[1]} != "
                    f"{flat}+{extra}")

    def _load_mlp(self, data, p: Path) -> int:
        n_layers = 0
        while f"w{n_layers}" in data:
            n_layers += 1
        if n_layers < 1:
            raise LocalPolicyError(f"本地策略模型缺 w0：{p}")
        self.n_layers = n_layers
        self.weights: list[tuple[np.ndarray, np.ndarray]] = []
        for i in range(n_layers):
            w = np.asarray(data[f"w{i}"], dtype=np.float32)
            b = np.asarray(data[f"b{i}"], dtype=np.float32).reshape(-1)
            if w.ndim != 2 or b.shape[0] != w.shape[1]:
                raise LocalPolicyError(f"第 {i} 层形状不符：w{w.shape} b{b.shape}")
            self.weights.append((w, b))
        if self.weights[0][0].shape[0] != self.input_dim:
            raise LocalPolicyError(
                f"模型输入维度 {self.weights[0][0].shape[0]} != {self.input_dim}")
        out_dim = int(self.weights[-1][1].shape[0])
        if out_dim == 1 and self.classes.size == 2:
            # sklearn 二分类只输出 1 个 logit；用 sigmoid，而不是 argmax。
            self.binary = True
        elif out_dim == self.classes.size:
            self.binary = False
        else:
            raise LocalPolicyError(
                f"模型输出 {out_dim} != classes {self.classes.size}")
        return out_dim

    def _load_cnn(self, data, p: Path) -> None:
        if self.frame_hw is None or len(self.frame_hw) != 2 or self.stack < 1:
            raise LocalPolicyError(f"CNN 模型缺 frame_hw/stack：{p}")
        names = ("conv0_weight", "conv0_bias", "conv1_weight", "conv1_bias",
                 "conv2_weight", "conv2_bias", "fc0_weight", "fc0_bias",
                 "fc1_weight", "fc1_bias")
        missing = [n for n in names if f"p_{n}" not in data]
        if missing:
            raise LocalPolicyError(f"CNN 模型缺参数 {missing}：{p}")

        def get(name):
            return np.asarray(data[f"p_{name}"], dtype=np.float32)

        self.conv_layers: list[tuple[np.ndarray, np.ndarray]] = [
            (get(f"conv{i}_weight"), get(f"conv{i}_bias").reshape(-1))
            for i in range(3)
        ]
        if self.conv_layers[0][0].shape[1] != self.stack:
            raise LocalPolicyError(
                f"CNN 输入通道 {self.conv_layers[0][0].shape[1]} != stack {self.stack}")
        self.fc_weights: list[tuple[np.ndarray, np.ndarray]] = [
            (get("fc0_weight"), get("fc0_bias").reshape(-1)),
            (get("fc1_weight"), get("fc1_bias").reshape(-1)),
        ]
        if self.fc_weights[-1][1].shape[0] != self.classes.size:
            raise LocalPolicyError(
                f"CNN 输出 {self.fc_weights[-1][1].shape[0]} != classes "
                f"{self.classes.size}")

    def _cnn_logits(self, x: np.ndarray) -> np.ndarray:
        fh, fw = self.frame_hw
        base = fh * fw * self.stack
        h = x[:base].reshape(self.stack, fh, fw)
        extra = x[base:]
        for i, (w, b) in enumerate(self.conv_layers):
            pad = (2, 1, 1)[i]
            h = _conv2d(h, w, b, stride=1, pad=pad)
            np.maximum(h, 0.0, out=h)
            h = _maxpool2(h)
        v = h.reshape(-1)
        if extra.size:
            v = np.concatenate([v, extra])
        for i, (w, b) in enumerate(self.fc_weights):
            v = v @ w.T + b
            if i + 1 < len(self.fc_weights):
                v = np.maximum(v, 0.0)
        return v

    def _features(self, obs, prev_bits: int) -> np.ndarray:
        if self.visual:
            arr = np.asarray(obs)
            if arr.shape != (self.input_dim,):
                raise LocalPolicyError(
                    f"视觉特征维度必须是 ({self.input_dim},)，得到 {arr.shape}")
            x = arr.astype(np.float32, copy=False)
            # build_feature 输出 0..255；normalize_batch 输出 0..1。按数据本身判断，
            # 避免把已归一化的浮点特征再除一次。
            if np.issubdtype(arr.dtype, np.integer) or float(np.max(x, initial=0.0)) > 1.0:
                x = x / 255.0
            return np.ascontiguousarray(x)
        return encode_observation(
            obs, prev_bits, with_history=self.uses_action_history)

    def logits(self, obs, prev_bits: int = 0) -> np.ndarray:
        x = self._features(obs, prev_bits)
        if self.arch == "cnn":
            return self._cnn_logits(x)
        for i, (w, b) in enumerate(self.weights):
            x = x @ w + b
            if i + 1 < self.n_layers:
                x = np.maximum(x, 0.0)
        return x

    def predict(self, obs, prev_bits: int = 0) -> int:
        """返回 8 bit 按键（int）。

        ``obs`` 可以是 2048/2056 维 RAM，也可以是 ``frame_hw``/``stack``
        声明过的画面特征；``prev_bits`` 只对带动作历史的 RAM 模型生效。
        """
        logits = self.logits(obs, prev_bits)
        if self.binary:
            p1 = 1.0 / (1.0 + float(np.exp(-float(logits[0]))))
            return int(self.classes[1] if p1 >= 0.5 else self.classes[0])
        return int(self.classes[int(np.argmax(logits))])

    def check_rom(self, expected_md5: str) -> str:
        """校验模型声明的 ROM payload md5。

        返回 ``"match"`` 或 ``"unverified"``（模型未声明 ROM）；声明了但当前
        ROM 不同则抛 ``LocalPolicyError``，防止旧权重静默跑在新 ROM 上。
        """
        expected = str(expected_md5).strip().lower()
        if not expected:
            raise LocalPolicyError("当前 ROM md5 为空，无法校验模型 provenance")
        if not self.rom_md5:
            return "unverified"
        if self.rom_md5 != expected:
            raise LocalPolicyError(
                f"模型 ROM md5 {self.rom_md5} != 当前 ROM {expected}；"
                "拒绝把旧权重用在新 ROM 上"
            )
        return "match"

    def info(self) -> dict:
        if self.arch == "cnn":
            layers = ([int(w.shape[1]) for w, _ in self.conv_layers]
                      + [int(w.shape[0]) for w, _ in self.fc_weights])
        else:
            layers = ([int(w.shape[0]) for w, _ in self.weights]
                      + [int(self.classes.size)])
        return {"path": str(self.path), "layers": layers,
                "arch": self.arch,
                "input_dim": int(self.input_dim),
                "modality": "visual" if self.visual else "ram",
                "frame_hw": self.frame_hw, "stack": int(self.stack),
                "uses_action_history": bool(self.uses_action_history),
                "classes": [int(c) for c in self.classes],
                "rom_md5": self.rom_md5,
                "backend": self.backend,
                "frame_semantics": self.frame_semantics}
