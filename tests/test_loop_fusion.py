"""C6：loop.py 两处一致性 —— lives 读 RAM、YOLO 实体改为合并。脱 ROM。"""
from types import SimpleNamespace

from fca.contracts import Box, Entity
from fca.loop import DualLoop, _ram_lives, merge_entities


class _Pkt:
    def __init__(self, lives: int) -> None:
        self.ram = [0] * 0x0800
        self.ram[0x075A] = int(lives) & 0xFF


class _Profile:
    lives = 3
    lives_addr = 0x075A


class _ProfileNoAddr:
    lives = 3
    lives_addr = -1


def _e(kind: str, x: float, y: float, w: float = 16, h: float = 16,
       conf: float = 1.0) -> Entity:
    return Entity(kind=kind, box=Box(x, y, w, h), conf=conf)


def test_ram_lives_reads_ram_and_falls_back():
    assert _ram_lives(_Pkt(2), _Profile()) == 2
    assert _ram_lives(_Pkt(0), _Profile()) == 0
    # 地址没配置才回退配置值
    assert _ram_lives(_Pkt(1), _ProfileNoAddr()) == 3


def test_merge_entities_overwrites_same_kind_by_iou():
    base = [_e("block", 10, 10), _e("pipe", 100, 100)]
    extra = [_e("block", 10, 10, conf=0.6)]
    merged = merge_entities(base, extra)
    assert len(merged) == 2
    assert merged[0] is extra[0]              # 同类且 IoU>0.5 ⇒ 被 YOLO 覆盖
    assert merged[1].kind == "pipe"           # OAM 独有的实体必须留下


def test_merge_entities_appends_and_keeps_non_overlapping():
    base = [_e("pit", 200, 200), _e("block", 10, 10)]
    extra = [_e("enemy", 60, 176), _e("block", 200, 200)]   # 不同类，不覆盖 pit
    merged = merge_entities(base, extra)
    assert [e.kind for e in merged] == ["pit", "block", "enemy", "block"]
    assert merged[0] is base[0]
    assert merged[2] is extra[0]


def test_merge_entities_does_not_mutate_inputs():
    base = [_e("block", 10, 10)]
    extra = [_e("block", 10, 10, conf=0.5), _e("enemy", 40, 176)]
    base_copy, extra_copy = list(base), list(extra)
    merged = merge_entities(base, extra)
    assert base == base_copy and extra == extra_copy
    assert len(merged) == 2 and merged is not base


def _mpc_profile():
    return SimpleNamespace(
        player_x_addr=0x03AD, player_y_addr=0x03B8,
        scroll_x_addr=0x071C, scroll_page_addr=0x071A,
        lives_addr=0x075A, advance_bits=0x82, wall_jump=False,
    )


class _FakeProbeKernel:
    def __init__(self, resume_error=None, probe_frame=-1):
        self.resumed: list[int] = []
        self.resume_error = resume_error
        self.last_probe_frame = probe_frame

    def probe(self, candidates, **kw):
        return []

    def resume(self, frame_id):
        self.resumed.append(int(frame_id))
        if self.resume_error is not None:
            raise self.resume_error


def _mpc_call(loop, kernel):
    pf = SimpleNamespace(player=SimpleNamespace(box=SimpleNamespace(x=10.0)),
                         scroll_x=0.0)
    loop._run_mpc(kernel, pf, SimpleNamespace(frame_id=42))
    return pf


def test_mpc_probe_resumes_paused_kernel():
    loop = DualLoop(_mpc_profile(), use_laya=False, quiet=True)
    kernel = _FakeProbeKernel()
    _mpc_call(loop, kernel)
    assert kernel.resumed == [42]
    assert loop.mpc_resumes == 1


def test_mpc_resume_failure_does_not_raise():
    loop = DualLoop(_mpc_profile(), use_laya=False, quiet=True)
    kernel = _FakeProbeKernel(resume_error=TimeoutError("already running"))
    _mpc_call(loop, kernel)
    assert kernel.resumed == [42]          # 尝试过恢复
    assert loop.mpc_resumes == 0           # 但帧已推进时不计成功


def test_mpc_resume_uses_actual_probe_frame():
    """内核 60 Hz、快环 30 Hz：探测帧通常比 pkt.frame_id 新 1~2 帧。"""
    loop = DualLoop(_mpc_profile(), use_laya=False, quiet=True)
    kernel = _FakeProbeKernel(probe_frame=45)
    _mpc_call(loop, kernel)
    assert kernel.resumed == [45]
    assert loop.mpc_resumes == 1
