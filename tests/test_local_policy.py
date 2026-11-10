"""本地 numpy 策略的加载/前向/错误路径单测（不依赖 sklearn/torch/nes-py）。"""
from __future__ import annotations

import numpy as np
import pytest

from fca.decide.local_model import LocalPolicy, LocalPolicyError


def _model(tmp_path, *, in_dim=0x0800, classes=(0, 0x82, 0x40)):
    w0 = np.zeros((in_dim, len(classes)), dtype=np.float32)
    for i in range(len(classes)):
        w0[i, i] = 1.0
    w1 = np.eye(len(classes), dtype=np.float32)
    b0 = np.zeros(len(classes), dtype=np.float32)
    b1 = np.zeros(len(classes), dtype=np.float32)
    p = tmp_path / "m.npz"
    np.savez(p, classes=np.asarray(classes, dtype=np.int64),
             w0=w0, b0=b0, w1=w1, b1=b1)
    return p


def test_predict_uses_ram_bytes(tmp_path):
    policy = LocalPolicy(_model(tmp_path))
    ram = np.zeros(0x0800, dtype=np.uint8)
    ram[1] = 255
    assert policy.predict(ram) == 0x82
    assert policy.logits(ram).shape == (3,)
    assert policy.info()["layers"] == [0x0800, 3, 3]


def test_predict_requires_full_ram(tmp_path):
    policy = LocalPolicy(_model(tmp_path))
    with pytest.raises(LocalPolicyError):
        policy.predict(np.zeros(0x07FF, dtype=np.uint8))


def test_missing_file(tmp_path):
    with pytest.raises(LocalPolicyError):
        LocalPolicy(tmp_path / "nope.npz")


def test_missing_classes(tmp_path):
    p = tmp_path / "m.npz"
    np.savez(p, w0=np.zeros((0x0800, 2), dtype=np.float32),
             b0=np.zeros(2, dtype=np.float32))
    with pytest.raises(LocalPolicyError):
        LocalPolicy(p)


def test_bad_input_dim(tmp_path):
    p = _model(tmp_path, in_dim=16)
    with pytest.raises(LocalPolicyError):
        LocalPolicy(p)


def test_binary_single_logit(tmp_path):
    """sklearn 二分类只导出一个输出；不能按 argmax 永远取 classes[0]。"""
    p = tmp_path / "bin.npz"
    w = np.zeros((0x0800, 1), dtype=np.float32)
    w[0x0770, 0] = 1.0
    np.savez(p, classes=np.asarray([0, 8], dtype=np.int64),
             w0=w, b0=np.asarray([-0.5], dtype=np.float32))
    policy = LocalPolicy(p)
    ram = np.zeros(0x0800, dtype=np.uint8)
    assert policy.predict(ram) == 0
    ram[0x0770] = 255
    assert policy.predict(ram) == 8


def test_action_history_changes_prediction(tmp_path):
    p = tmp_path / "hist.npz"
    w = np.zeros((0x0800 + 8, 1), dtype=np.float32)
    w[0x0800, 0] = 1.0          # history bit 0 = A
    np.savez(p, classes=np.asarray([0, 1], dtype=np.int64),
             input_dim=np.asarray([0x0800 + 8], dtype=np.int64),
             w0=w, b0=np.asarray([-0.5], dtype=np.float32))
    policy = LocalPolicy(p)
    ram = np.zeros(0x0800, dtype=np.uint8)
    assert policy.predict(ram, prev_bits=0) == 0
    assert policy.predict(ram, prev_bits=1) == 1
    assert policy.predict(ram, prev_bits=0x02) == 0


def test_model_rom_provenance(tmp_path):
    """模型声明 ROM 时必须拒绝换 ROM 混用；老模型保持 unverified 兼容。"""
    plain = _model(tmp_path)
    assert LocalPolicy(plain).check_rom("abc") == "unverified"

    z = np.load(plain, allow_pickle=False)
    payload = {k: z[k] for k in z.files}
    payload["rom_md5"] = np.asarray("8e3630186e35d477231bf8fd50e54cdd")
    payload["backend"] = np.asarray("FCEUX")
    tagged = tmp_path / "tagged.npz"
    np.savez(tagged, **payload)
    policy = LocalPolicy(tagged)
    assert policy.check_rom("8E3630186E35D477231BF8FD50E54CDD") == "match"
    assert policy.info()["rom_md5"] == "8e3630186e35d477231bf8fd50e54cdd"
    with pytest.raises(LocalPolicyError):
        policy.check_rom("0" * 32)


def test_bad_layer_shape(tmp_path):
    p = tmp_path / "m.npz"
    np.savez(p, classes=np.asarray([0, 1], dtype=np.int64),
             w0=np.zeros((0x0800, 2), dtype=np.float32),
             b0=np.zeros(3, dtype=np.float32))
    with pytest.raises(LocalPolicyError):
        LocalPolicy(p)


def test_train_and_inference_feature_encoding_agree():
    from fca.decide.local_model import encode_observation, normalize_batch
    x = np.zeros((1, 0x0800 + 8), dtype=np.uint8)
    x[0, 0] = 255
    x[0, 0x0800] = 1          # A
    batch = normalize_batch(x, with_history=True)[0]
    single = encode_observation(x[0, :0x0800], 1, with_history=True)
    assert np.allclose(batch, single)
    assert batch[0x0800] == 1.0


def _vision_model(tmp_path, *, fh=6, fw=8, stack=2, classes=(0, 0x82, 0x40),
                  with_action=True):
    """每类只响应一个像素：flat[i] 的灰度决定第 i 类 logit。"""
    base = fh * fw * stack
    in_dim = base + (len(classes) if with_action else 0)
    w0 = np.zeros((in_dim, len(classes)), dtype=np.float32)
    for i in range(len(classes)):
        w0[i, i] = 1.0
        if with_action:
            # 最后一段 one-hot 也必须能影响输出，否则测不出布局错位。
            w0[base + i, i] = 1.0
    p = tmp_path / "v.npz"
    np.savez(p, classes=np.asarray(classes, dtype=np.int64),
             input_dim=np.asarray([in_dim], dtype=np.int64),
             frame_hw=np.asarray([fh, fw], dtype=np.int32),
             stack=np.asarray([stack], dtype=np.int32),
             w0=w0, b0=np.zeros(len(classes), dtype=np.float32))
    return p


def _vision_feat(policy, *, pixel=0, value=255):
    from fca.vision import build_feature
    frames = [np.zeros(tuple(policy.frame_hw), dtype=np.uint8)
              for _ in range(policy.stack)]
    feat = build_feature(frames, 0, policy.classes, policy.stack,
                         with_action=policy.uses_action_history)
    feat[pixel] = value
    return feat


def test_visual_policy_without_action_history(tmp_path):
    policy = LocalPolicy(_vision_model(tmp_path, with_action=False))
    assert policy.info()["modality"] == "visual"
    assert policy.uses_action_history is False
    assert policy.predict(_vision_feat(policy, pixel=1)) == 0x82


def test_visual_policy_with_action_history(tmp_path):
    policy = LocalPolicy(_vision_model(tmp_path))
    assert policy.uses_action_history is True
    feat = _vision_feat(policy, value=0)
    # 清掉 last_action=0 的 one-hot，只留最后一类：输出必须由最后一段决定。
    feat[feat.size - policy.classes.size:] = 0
    feat[-1] = 255
    assert policy.predict(feat) == 0x40


def test_visual_policy_accepts_normalized_float(tmp_path):
    policy = LocalPolicy(_vision_model(tmp_path))
    feat = _vision_feat(policy, pixel=2)
    assert np.allclose(policy.logits(feat), policy.logits(feat.astype(np.float32) / 255.0))


def test_visual_policy_requires_declared_dim(tmp_path):
    policy = LocalPolicy(_vision_model(tmp_path))
    with pytest.raises(LocalPolicyError):
        policy.predict(np.zeros(policy.input_dim - 1, dtype=np.uint8))


def test_visual_metadata_must_match_layout(tmp_path):
    fh, fw, stack, n = 6, 8, 2, 3
    p = tmp_path / "bad.npz"
    np.savez(p, classes=np.arange(n, dtype=np.int64),
             input_dim=np.asarray([fh * fw * stack + 1], dtype=np.int64),
             frame_hw=np.asarray([fh, fw], dtype=np.int32),
             stack=np.asarray([stack], dtype=np.int32),
             w0=np.zeros((fh * fw * stack + 1, n), dtype=np.float32),
             b0=np.zeros(n, dtype=np.float32))
    with pytest.raises(LocalPolicyError):
        LocalPolicy(p)


def test_feature_dim_matches_build_feature():
    from fca.vision import build_feature, feature_dim
    frames = [np.zeros((6, 8), dtype=np.uint8)]
    for with_action in (True, False):
        feat = build_feature(frames, 0, [0, 1, 2], 2, with_action=with_action)
        assert len(feat) == feature_dim((6, 8), 2, 3, with_action=with_action)


def test_conv2d_matches_by_hand():
    from fca.decide.local_model import _conv2d
    x = np.arange(9, dtype=np.float32).reshape(1, 3, 3)
    w = np.asarray([[[[1.0, 0.0], [0.0, -1.0]]]], dtype=np.float32)
    b = np.zeros(1, dtype=np.float32)
    out = _conv2d(x, w, b, stride=1, pad=0)
    expect = np.asarray([[[0.0 - 4.0, 1.0 - 5.0],
                          [3.0 - 7.0, 4.0 - 8.0]]], dtype=np.float32)
    assert np.allclose(out, expect)


def test_conv2d_stride_padding():
    from fca.decide.local_model import _conv2d
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    w = np.ones((1, 1, 2, 2), dtype=np.float32)
    b = np.zeros(1, dtype=np.float32)
    out = _conv2d(x, w, b, stride=2, pad=1)
    # stride=2 取 padded 的行/列 0,2,4：3x3 输出。
    assert out.shape == (1, 3, 3)
    assert np.allclose(out[0, 0, 0], 0.0)
    assert np.allclose(out[0, 1, 1], 5 + 6 + 9 + 10)


def test_maxpool2():
    from fca.decide.local_model import _maxpool2
    x = np.arange(16, dtype=np.float32).reshape(1, 4, 4)
    assert np.array_equal(_maxpool2(x), np.asarray([[[5.0, 7.0], [13.0, 15.0]]]))


def _cnn_model(tmp_path, *, fh=6, fw=8, stack=2, classes=(0, 0x82, 0x40)):
    """零卷积 + 固定输出偏置：只验证 CNN 契约，不验证学到的特征。"""
    n_cls = len(classes)
    payload = {
        "arch": np.asarray("cnn"),
        "classes": np.asarray(classes, dtype=np.int64),
        "frame_hw": np.asarray([fh, fw], dtype=np.int32),
        "stack": np.asarray([stack], dtype=np.int32),
        "input_dim": np.asarray([fh * fw * stack + n_cls], dtype=np.int64),
        "p_conv0_weight": np.zeros((16, stack, 5, 5), dtype=np.float32),
        "p_conv0_bias": np.zeros(16, dtype=np.float32),
        "p_conv1_weight": np.zeros((32, 16, 3, 3), dtype=np.float32),
        "p_conv1_bias": np.zeros(32, dtype=np.float32),
        "p_conv2_weight": np.zeros((32, 32, 3, 3), dtype=np.float32),
        "p_conv2_bias": np.zeros(32, dtype=np.float32),
        "p_fc0_weight": np.zeros((128, 32 * (fh // 8) * (fw // 8) + n_cls),
                                  dtype=np.float32),
        "p_fc0_bias": np.zeros(128, dtype=np.float32),
        "p_fc1_weight": np.zeros((n_cls, 128), dtype=np.float32),
        "p_fc1_bias": np.eye(n_cls, dtype=np.float32)[2] * 5.0,
    }
    p = tmp_path / "cnn.npz"
    np.savez(p, **payload)
    return p


def test_cnn_policy_dispatches_and_shapes(tmp_path):
    from fca.vision import build_feature
    policy = LocalPolicy(_cnn_model(tmp_path))
    assert policy.arch == "cnn"
    assert policy.visual and policy.uses_action_history
    feats = [np.zeros((6, 8), dtype=np.uint8) for _ in range(2)]
    feat = build_feature(feats, 0, policy.classes, 2, with_action=True)
    assert policy.logits(feat).shape == (3,)
    assert policy.predict(feat) == 0x40
    assert np.allclose(policy.logits(feat), policy.logits(feat.astype(np.float32) / 255.0))
    assert policy.info()["layers"] == [2, 16, 32, 128, 3]


def test_cnn_stack_must_match(tmp_path):
    p = _cnn_model(tmp_path)
    d = dict(np.load(p, allow_pickle=False))
    d["stack"] = np.asarray([3], dtype=np.int32)
    np.savez(p, **d)
    with pytest.raises(LocalPolicyError):
        LocalPolicy(p)
