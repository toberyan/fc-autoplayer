"""C6：loop.py 两处一致性 —— lives 读 RAM、YOLO 实体改为合并。脱 ROM。"""
from fca.contracts import Box, Entity
from fca.loop import _ram_lives, merge_entities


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
