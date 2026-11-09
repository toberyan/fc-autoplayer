"""窗口内确定性 beam search（纯逻辑：只依赖 fca.kernel.worker 的判死函数）。

从内核快照出发，每层消耗 ``step`` 帧、每层最多保留 ``beam`` 个节点、7 个动作分支，
逐帧用 ``fca.kernel.worker._death_reason`` 判死（复用，不复制），按
``(alive, world_x, gain, -y, x_commit, -dead_frame)`` 保留 beam。

语义（设计 §5.1 + D1 修订）：

* **展开到 ``horizon``**（D1 第 2 条，撤销 A1）：``x_commit`` 仍锁定第 ``commit`` 帧，
  但判死与路径质量看满 ``[0, horizon]``，这样“到 commit 就贴墙站住”的路径会被淘汰；
* ``MIN_TAIL_GAIN``：终层候选必须满足 ``x_at_horizon >= x_commit + 4`` 才算“没把自己
  送进死路”，否则不进 beam（全部不满足时退回最优存活节点，``alive`` 语义仍按
  “到 commit 帧为止无死亡”为准）；
* ``alive=True`` 时 ``segments`` 总帧数 == ``commit``（截断到 commit 后再执行）；
* ``alive=False`` 时 ``segments`` 是“走到死亡前”的最优路径（总帧数 < commit），
  ``dead_frame`` 是本次搜索里最早的死亡帧（0-based，与 worker 的 ``n - 1`` 同口径）。

搜索前后内核状态必须一致：``run()`` 的 ``finally`` 一定 ``load_state(snap)``。
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from fca.kernel.worker import FALL_Y, _death_reason
from fca.route import level_marker_matches

# 0x00=空 0x80=右 0x82=右+B 0x81=A+右 0x83=A+右+B 0x40=左 0x42=左+B
# （位序见 src/fca/act/buttons.py：right=7, left=6, A=0, B=1）
DEFAULT_ACTIONS = (0x00, 0x80, 0x82, 0x81, 0x83, 0x40, 0x42)

# __init__ 默认参数在 def 时绑定；这里留住 def 时的对象身份，
# 让 ``monkeypatch.setattr(fca.search, "DEFAULT_ACTIONS", (...))`` 在调用时生效。
_DEFAULT_ACTIONS_REF = DEFAULT_ACTIONS

# D1 第 2 条：commit 之后到 horizon 至少还要前进这么多像素，否则视为“把自己停进死路”。
MIN_TAIL_GAIN = 4

# 落地判据的 y 阈值直接复用 worker 的 FALL_Y（不许在本地重定义字面量）。


@dataclass
class SearchResult:
    """一次窗口搜索的结果。"""

    segments: list[list[int]]   # [[bits, frames], ...]；alive=True 时总帧数 == commit
    x_commit: int               # commit 帧处的 world x（x_addr + scroll_x + 256*scroll_page）
    alive: bool                 # 到 commit 帧为止无死亡
    dead_frame: int             # 最短死亡帧（0-based，与 worker 一致）；alive=True 时为 -1
    expanded: int               # 实际扩展的子节点数
    elapsed_s: float


@dataclass
class _Carry:
    """判死必需的跨层携带量（快照里读不到，只能沿路径累加）。"""

    y: int = 0
    y_prev: int | None = None
    fall_streak: int = 0
    max_x: int = 0
    lives: int = 0
    on_ground: bool = False
    gain: int = 0           # world_x 相对上一帧严格增加的帧数（D1 第 1 条）


@dataclass
class _Node:
    snap: object
    segs: tuple            # tuple[tuple[int, int], ...]
    depth: int
    world_x: int
    x_commit: int          # 第 commit 帧的 world x；未到 commit 时为 -1
    alive: bool
    dead_frame: int
    carry: _Carry


class WindowSearch:
    """确定性 beam search。一个实例可复用于多次 ``run()``。"""

    def __init__(
        self,
        env,
        *,
        horizon: int = 150,
        commit: int = 60,
        beam: int = 16,
        step: int = 2,
        actions=DEFAULT_ACTIONS,
        x_addr: int = 0x03AD,
        y_addr: int = 0x03B8,
        scroll_x_addr: int = 0x071C,
        scroll_page_addr: int = 0x071A,
        lives_addr: int = 0x075A,
    ) -> None:
        horizon = int(horizon)
        commit = int(commit)
        beam = int(beam)
        step = int(step)
        if horizon < 1:
            raise ValueError(f"horizon 必须 >= 1，得到 {horizon}")
        if not 1 <= commit <= horizon:
            raise ValueError(f"commit 必须满足 1 <= commit <= horizon({horizon})，得到 {commit}")
        if beam < 1:
            raise ValueError(f"beam 必须 >= 1，得到 {beam}")
        if step < 1:
            raise ValueError(f"step 必须 >= 1，得到 {step}")
        if actions is _DEFAULT_ACTIONS_REF:
            actions = DEFAULT_ACTIONS           # 未显式传 → 运行时再取一次模块全局
        raw_actions = tuple(int(a) for a in actions)
        if not raw_actions:
            raise ValueError("actions 不能为空")
        for a in raw_actions:
            if not 0 <= a <= 0xFF:
                raise ValueError(f"actions 元素必须在 0..255，得到 {a}")
        actions = tuple(a & 0xFF for a in raw_actions)

        self.env = env
        self.horizon = horizon
        self.commit = commit
        self.beam = beam
        self.step = step
        self.actions = actions
        self.x_addr = int(x_addr)
        self.y_addr = int(y_addr)
        self.scroll_x_addr = int(scroll_x_addr)
        self.scroll_page_addr = int(scroll_page_addr)
        self.lives_addr = int(lives_addr)

        self._use_scroll = self.scroll_x_addr >= 0 and self.scroll_page_addr >= 0
        self._use_lives = self.lives_addr >= 0
        addrs = [self.x_addr, self.y_addr]
        if self._use_scroll:
            addrs += [self.scroll_x_addr, self.scroll_page_addr]
        if self._use_lives:
            addrs.append(self.lives_addr)
        self._addrs = addrs
        self._idx_lives = len(addrs) - 1
        self._initial_lives = -1

    # ---------- 内部 ----------

    def _read(self) -> tuple[int, int, int, int]:
        """返回 (x, y, world_scroll, lives)。lives 未启用时为 -1。"""
        rv = self.env.ram_values(self._addrs)
        x = int(rv[0])
        y = int(rv[1])
        world_scroll = 0
        if self._use_scroll:
            world_scroll = int(rv[2]) + 256 * int(rv[3])
        lives = int(rv[self._idx_lives]) if self._use_lives else -1
        return x, y, world_scroll, lives

    def _root(self, snap) -> _Node:
        self.env.load_state(snap)
        x, y, world_scroll, lives = self._read()
        if self._use_lives:
            self._initial_lives = lives
        carry = _Carry(y=y, y_prev=None, fall_streak=0, max_x=x, lives=lives,
                       on_ground=False, gain=0)
        return _Node(snap=snap, segs=(), depth=0, world_x=x + world_scroll,
                     x_commit=-1, alive=True, dead_frame=-1, carry=carry)

    def _expand(self, node: _Node, bits: int, frames: int) -> _Node:
        """从父快照回放 frames 帧；逐帧判死（死亡在 step 中间也必须看见）。"""
        env = self.env
        env.load_state(node.snap)
        carry = node.carry
        y, y_prev = carry.y, carry.y_prev
        fall = carry.fall_streak
        max_x = carry.max_x
        lives = carry.lives
        world = node.world_x
        prev_world = node.world_x
        on_ground = carry.on_ground
        gain = carry.gain
        x_commit = node.x_commit
        use_scroll = self._use_scroll
        use_lives = self._use_lives
        addrs = self._addrs
        idx_lives = self._idx_lives
        initial_lives = self._initial_lives
        base = node.depth
        commit = self.commit
        for k in range(1, frames + 1):
            _, _reward, terminated, truncated, _info = env.step(bits)
            rv = env.ram_values(addrs)
            x = int(rv[0])
            y = int(rv[1])
            if use_scroll:
                world_scroll = int(rv[2]) + 256 * int(rv[3])
                world = x + world_scroll
            else:
                world_scroll = 0
                world = x
            if use_lives:
                lives = int(rv[idx_lives])
            if x > max_x:
                max_x = x
            if world > prev_world:
                gain += 1                       # D1 第 1 条：只数“真的变远了”的帧
            prev_world = world
            fall = fall + 1 if y >= FALL_Y else 0
            on_ground = y_prev is not None and y == y_prev and y < FALL_Y
            depth_now = base + k
            if x_commit < 0 and depth_now >= commit:
                x_commit = world
            dead_frame = base + k - 1
            reason = _death_reason(
                x=x, y=y, y_prev=y_prev, world_scroll=world_scroll,
                max_x=max_x, lives=lives, initial_lives=initial_lives,
                use_lives=use_lives, fall_streak=fall,
            )
            if reason or terminated or truncated:
                return _Node(
                    snap=None,
                    segs=node.segs + ((bits, k),),
                    depth=depth_now,
                    world_x=world,
                    x_commit=x_commit,
                    alive=False,
                    dead_frame=dead_frame,
                    carry=_Carry(y=y, y_prev=y_prev, fall_streak=fall, max_x=max_x,
                                 lives=lives, on_ground=on_ground, gain=gain),
                )
            y_prev = y
        new_depth = base + frames
        snap2 = env.dump_state() if new_depth < self.horizon else None
        return _Node(
            snap=snap2,
            segs=node.segs + ((bits, frames),),
            depth=new_depth,
            world_x=world,
            x_commit=x_commit,
            alive=True,
            dead_frame=-1,
            carry=_Carry(y=y, y_prev=y_prev, fall_streak=fall, max_x=max_x,
                         lives=lives, on_ground=on_ground, gain=gain),
        )

    @staticmethod
    def _score(node: _Node) -> tuple:
        """(alive, world_x, gain, -y, x_commit, -dead_frame)，稳定排序 ⇒ 确定性。

        为什么是 gain 而不是“按过右的帧数”（D1 第 1 条）：贴着水管按右时 x 一帧都不动，
        “按过右”的计数却接近满值，会把“一直按右”的分支顶到 beam 最前面，把起跳分支
        挤掉（实测 wx=594 卡死、A+右 单独跑反而到 639）。

        为什么还要 ``-y``：撞墙时“按右”和“A+右 起跳”在前几帧的 x、gain 都是 0/0，
        纯三元键全是平局，beam 会被稳定排序保留成“一直按右”的近亲；按 y 偏好更高的
        那个，等于“墙前优先起跳”，且一旦越过障碍 x 立刻反超，平局项自然失效。
        """
        return (node.alive, node.world_x, node.carry.gain, -node.carry.y,
                node.x_commit, -node.dead_frame)

    def _diverse(self, kids: list[_Node]) -> list[_Node]:
        """按状态指纹去重后保序返回（闸门：防 beam 坍缩成同一批近亲节点）。

        指纹 = (world_x // 4, y // 8, on_ground)。同一指纹只保留分数最高的一个，
        否则 7 个动作里按 A 的分支 x 都更小，第二层就被全挤出 beam，遇第一只
        敌人整层全灭（wx=696 的失败形态）。
        """
        seen: set[tuple] = set()
        out: list[_Node] = []
        for n in kids:
            fp = (n.world_x // 4, n.carry.y // 8, bool(n.carry.on_ground))
            if fp in seen:
                continue
            seen.add(fp)
            out.append(n)
        return out

    @staticmethod
    def _merge(segs: tuple) -> list[list[int]]:
        """相邻同 bits 的段合并；零帧段丢弃。"""
        out: list[list[int]] = []
        for bits, frames in segs:
            if int(frames) <= 0:
                continue
            if out and out[-1][0] == int(bits):
                out[-1][1] += int(frames)
            else:
                out.append([int(bits), int(frames)])
        return out

    def _cut(self, segs: tuple) -> list[list[int]]:
        """截断到 commit 帧（segments 只描述要执行的那一段）。"""
        out: list[list[int]] = []
        remaining = self.commit
        for bits, frames in self._merge(segs):
            if remaining <= 0:
                break
            take = min(int(frames), remaining)
            if take > 0:
                out.append([int(bits), take])
                remaining -= take
        return out

    def _result(self, best, best_dead, best_dead_node, expanded, t0) -> SearchResult:
        elapsed = time.perf_counter() - t0
        if best is not None:
            return SearchResult(
                segments=self._cut(best.segs),
                x_commit=int(best.x_commit if best.x_commit >= 0 else best.world_x),
                alive=True,
                dead_frame=-1,
                expanded=int(expanded),
                elapsed_s=elapsed,
            )
        node = best_dead_node
        if node is None:                       # 不可能：根节点本身总是活着
            return SearchResult(segments=[], x_commit=0, alive=False,
                                dead_frame=int(best_dead), expanded=int(expanded),
                                elapsed_s=elapsed)
        return SearchResult(
            segments=self._merge(node.segs),
            x_commit=int(node.x_commit if node.x_commit >= 0 else node.world_x),
            alive=False,
            dead_frame=int(best_dead),
            expanded=int(expanded),
            elapsed_s=elapsed,
        )

    # ---------- 公开 ----------

    def run(self, snap) -> SearchResult:
        t0 = time.perf_counter()
        expanded = 0
        best_dead = -1
        best_dead_node: _Node | None = None
        tail_best: _Node | None = None          # 终层最优存活节点（MIN_TAIL_GAIN 淘汰全灭时的兜底）
        try:
            root = self._root(snap)
            beams = [root]
            while beams and beams[0].depth < self.horizon:
                depth = beams[0].depth
                frames = min(self.step, self.horizon - depth)   # 末层补齐
                at_horizon = depth + frames >= self.horizon
                kids: list[_Node] = []
                for node in beams:
                    for bits in self.actions:
                        expanded += 1
                        kid = self._expand(node, bits, frames)
                        if kid.alive:
                            if at_horizon:
                                if tail_best is None or self._score(kid) > self._score(tail_best):
                                    tail_best = kid
                                # D1 第 2 条：尾巴必须还在前进，否则等于把自己停进死路
                                if kid.world_x < (kid.x_commit if kid.x_commit >= 0
                                                  else kid.world_x) + MIN_TAIL_GAIN:
                                    continue
                            kids.append(kid)
                        elif kid.dead_frame >= 0:
                            if best_dead < 0 or kid.dead_frame < best_dead:
                                best_dead = kid.dead_frame
                            if (best_dead_node is None
                                    or (kid.dead_frame, kid.world_x)
                                    > (best_dead_node.dead_frame, best_dead_node.world_x)):
                                best_dead_node = kid
                if not kids:
                    if at_horizon and tail_best is not None:
                        # 终层候选全被 MIN_TAIL_GAIN 淘汰：没有谁“死”，只是没有一条
                        # 尾巴还在前进的活路。按 alive 语义（到 commit 为止无死亡）报活，
                        # 用**终层**最优节点兜底（必须是 depth == horizon 的节点，
                        # 否则 segments 截断到 commit 会短于 commit，plan 会执行半截计划），
                        # 是否判 stuck 交给上层 solver 的 nonadv 计数。
                        beams = [tail_best]
                        break
                    beams = []
                    break
                kids.sort(key=self._score, reverse=True)   # 稳定排序 ⇒ 确定性
                beams = self._diverse(kids)[: self.beam]
                if len(beams) < self.beam:
                    # 补位：指纹去重会把“同一格子的 7 个动作”压成 1 个。平地起跑
                    # 阶段 x 还没拉开（2 帧内 0~4 px 落在同一 fingerprint 里），
                    # 只留最高分的那个会让 beam 饿死成“原地不动”。用分数次高的
                    # 节点补满 beam，保住动作多样性。
                    keep = {id(n) for n in beams}
                    for n in kids:
                        if len(beams) >= self.beam:
                            break
                        if id(n) in keep:
                            continue
                        keep.add(id(n))
                        beams.append(n)
            best = beams[0] if beams else None
            return self._result(best, best_dead, best_dead_node, expanded, t0)
        finally:
            self.env.load_state(snap)          # 搜索不得改变内核状态


# ======================================================================================
# 整关离线搜索（设计 §5.3；只追加，``WindowSearch`` 一字不改）
# ======================================================================================

class _Link:
    """动作序列的不可变链（D2）：每子节点 O(1)，只在成功时走一次链重建。

    共享前缀天然被复用，内存 O(层数) 而不是 O(子节点数 × 层数)。
    """

    __slots__ = ("parent", "bits", "frames")

    def __init__(self, parent: "_Link | None", bits: int, frames: int) -> None:
        self.parent = parent
        self.bits = int(bits)
        self.frames = int(frames)


def chain_segments(link: _Link | None) -> list[list[int]]:
    """父指针链 → ``[[bits, frames], ...]``，相邻同 bits 合并。"""
    raw: list[tuple[int, int]] = []
    node = link
    while node is not None:
        raw.append((node.bits, node.frames))
        node = node.parent
    raw.reverse()
    out: list[list[int]] = []
    for bits, frames in raw:
        if frames <= 0:
            continue
        if out and out[-1][0] == bits:
            out[-1][1] += frames
        else:
            out.append([bits, frames])
    return out


class _LevelNode:
    """整关 beam 的一个节点：只带自己的快照 + 判死/评分需要的跨帧携带量。"""

    __slots__ = ("snap", "link", "depth", "world", "pmax", "smax", "y", "y_prev",
                 "fall", "on_ground", "lives", "clear", "delta", "dy")

    def __init__(self, snap, link, depth, world, pmax, smax, y, y_prev, fall,
                 on_ground, lives, clear=False, delta=0, dy=0) -> None:
        self.snap = snap
        self.link = link
        self.depth = depth
        self.world = world
        self.pmax = pmax
        self.smax = smax
        self.y = y
        self.y_prev = y_prev
        self.fall = fall
        self.on_ground = on_ground
        self.lives = lives
        self.clear = clear
        self.delta = delta
        # 最后一帧的真实 y 差（y - y_prev）；y_prev 本身要留给下一层判死，
        # 不能在节点里同时承担“上一帧 y”和“上一帧的上一帧 y”两个语义。
        self.dy = int(dy)

    @property
    def alive(self) -> bool:
        return self.snap is not None


@dataclass
class LevelResult:
    """整关一次性搜索的结果（成功 / 失败都返回，失败带诊断）。"""

    segments: list[list[int]]
    total_frames: int
    end_x: int
    level_clear: bool
    lives_start: int
    lives_final: int
    layers: int
    expanded: int
    elapsed_s: float
    stuck_x: int
    last_best_x: list[int]
    top5: list[list]


def _level_addrs(x_addr, y_addr, scroll_x_addr, scroll_page_addr, lives_addr, level_addr):
    return [int(x_addr), int(y_addr), int(scroll_x_addr), int(scroll_page_addr),
            int(lives_addr), int(level_addr), int(level_addr) + 1]


def _marker_of(l0: int, l1: int) -> int:
    return ((int(l0) & 0xFF) << 4) | (int(l1) & 0x0F)


# 并列时的动作偏好：先“右+B”，再跳，再空，最后后退。纯粹是并列打破，
# 不改变“评分 = 路径最大 world x”这一条（设计 §5.3）。
_ACTION_ORDER = {0x82: 0, 0x83: 1, 0x80: 2, 0x81: 3, 0x00: 4, 0x42: 5, 0x40: 6}


def _act_rank(n: _LevelNode) -> int:
    return _ACTION_ORDER.get(n.link.bits if n.link else 0x00, 9)


def _fp_front(n: _LevelNode) -> tuple:
    """前沿池指纹：(``WindowSearch._diverse`` 的 world//4, y//8, on_ground) + 本层动作。

    为什么必须带上本层动作：1-1 开局前 ~18 帧 Mario 还站着不动，7 个动作的
    ``(world, y, on_ground)`` 完全一样。只用三维指纹时同一父节点的 7 个子节点会被
    压成 1 个，“一直按右+B”的谱系在第二层就被去重掉，beam 从此卡在 pmax≈73
    （实测：beam=8 纯三维指纹 120 帧只走到 73，而单动作 0x82 能走到 282）。
    加上本层 bits 后，评分仍是“路径最大 world x”，只是并列时不再把动作多样性丢掉。
    """
    return (n.world // 4, n.y // 8, bool(n.on_ground),
            n.link.bits if n.link else 0x00)


def _phase(n: _LevelNode) -> int:
    """这一层的运动方向：0=退 1=停 2=进。"""
    return 0 if n.delta < 0 else (1 if n.delta == 0 else 2)


def _fp_phase(n: _LevelNode) -> tuple:
    """相位池指纹：相位 × 退距（24 px 一格）× 高度（8 px 一格）。"""
    return (_phase(n), (n.pmax - n.world) // 24, n.y // 8)


def _dy_sign(n: _LevelNode) -> int:
    """最后一帧的垂直方向：+1 下落 / 0 平台 / -1 上升（y 向下为正）。"""
    dy = int(n.dy)
    return 0 if dy == 0 else (1 if dy > 0 else -1)


def _fp_front_dynamic(n: _LevelNode) -> tuple:
    """动态前沿指纹：在 legacy 三维上补水平速度与垂直相位。

    legacy 只按 ``world//4, y//8, on_ground`` 合并：同一格子里“全速助跑”和
    “刚被墙挡住”会互相覆盖，跳坑所需的动量状态可能在去重阶段就消失。
    这里把本层位移 ``delta``（速度代理）和上升/下降分开保留。
    """
    return (n.world // 4, n.y // 8, bool(n.on_ground), int(n.delta),
            _dy_sign(n), n.link.bits if n.link else 0x00)


def _fp_phase_dynamic(n: _LevelNode) -> tuple:
    """动态相位指纹：退距/高度之外再保留速度与垂直方向。"""
    return (_phase(n), (n.pmax - n.world) // 24, n.y // 8,
            int(n.delta), _dy_sign(n))


_FINGERPRINTS = {
    "legacy": (_fp_front, _fp_phase),
    "dynamic": (_fp_front_dynamic, _fp_phase_dynamic),
}


def _key_front(n: _LevelNode) -> tuple:
    """前沿池排序：路径最远 → 当前最靠前 → 本层跑得最快 → 位置更高 → 动作偏好。"""
    return (-n.pmax, -n.world, -n.delta, n.y, _act_rank(n))


def _key_phase(n: _LevelNode) -> tuple:
    return (-n.pmax, -(n.pmax - n.world), _phase(n), n.y, _act_rank(n))


def _dedupe(nodes: list[_LevelNode], fp) -> list[_LevelNode]:
    seen: set[tuple] = set()
    out: list[_LevelNode] = []
    for n in nodes:
        k = fp(n)
        if k in seen:
            continue
        seen.add(k)
        out.append(n)
    return out


def _select_level(kids: list[_LevelNode], beam: int, stall: int,
                  fp_front=_fp_front, fp_phase=_fp_phase) -> list[_LevelNode]:
    """双池选择（设计 §3 D3）：前沿池保推进 + 相位池保“退后助跑”谱系。

    * 池 A（``beam - k_run`` 槽）：按 ``(-pmax, -world, y, bits)``，指纹
      ``(world//4, y//8, on_ground)``；
    * 池 B（``k_run`` 槽，``stall >= 8`` 时升到 ``beam//2``）：从池 A 未选中里按
      ``(-pmax, -(pmax-world), phase, y, bits)``，指纹 ``(_phase, 退距//24, y//8)``；
    * 两池都取不满时按池 A 排序补位（防指纹去重把 beam 饿死）。

    纯“按当前 x”排序会让“贴墙节点”永远压掉“退后 20 px 再助跑”的谱系（原型 v1 在
    x=435 卡 150 层的实测反例），这是本函数存在的唯一理由。
    """
    ranked = sorted(kids, key=_key_front)
    uniq_a = _dedupe(ranked, fp_front)
    k_run = beam // 8
    if stall >= 8:
        k_run = beam // 2
    k_run = max(0, min(k_run, beam - 1))
    n_a = beam - k_run

    picked: list[_LevelNode] = uniq_a[:n_a]
    chosen = {id(n) for n in picked}

    if k_run > 0:
        rest = [n for n in ranked if id(n) not in chosen]
        uniq_b = _dedupe(rest, fp_phase)
        for n in sorted(uniq_b, key=_key_phase):
            if len(picked) >= beam:
                break
            picked.append(n)
            chosen.add(id(n))

    if len(picked) < beam:
        for n in ranked:
            if len(picked) >= beam:
                break
            if id(n) in chosen:
                continue
            picked.append(n)
            chosen.add(id(n))
    return picked


class _Ctx:
    """一次整关搜索的共享常量（避免把十几个参数一路传下去）。"""

    __slots__ = ("env", "addrs", "step", "goal_x", "target_level", "start_marker",
                 "tail_beam", "fp_front", "fp_phase", "deadline", "timed_out",
                 "death_mode")

    def __init__(self, env, addrs, step, goal_x, target_level, start_marker, tail_beam,
                 fp_front=_fp_front, fp_phase=_fp_phase, deadline=None,
                 death_mode="y"):
        self.env = env
        self.addrs = addrs
        self.step = step
        self.goal_x = goal_x
        self.target_level = target_level
        self.start_marker = start_marker
        self.tail_beam = tail_beam
        self.fp_front = fp_front
        self.fp_phase = fp_phase
        self.deadline = deadline
        self.timed_out = False
        self.death_mode = death_mode


def _expand_level(node: _LevelNode, bits: int, frames: int, ctx: _Ctx) -> _LevelNode:
    """从父快照回放 ``frames`` 帧 ``bits``，逐帧判死 + 查关卡号（口径见设计 §5.5）。

    每帧顺序固定，不许改序：step → 读 RAM/合成 world → **先查关卡号** → 判死。
    清关或死亡时提前结束本子节点（剩余帧不再执行）。
    """
    env = ctx.env
    addrs = ctx.addrs
    env.load_state(node.snap)
    pmax = node.pmax
    smax = node.smax
    y_prev = node.y_prev
    fall = node.fall
    lives = node.lives
    y = node.y
    world = node.world
    on_ground = node.on_ground
    goal_x = ctx.goal_x
    target = ctx.target_level
    start_marker = ctx.start_marker
    respawn_floor = goal_x - 20 if goal_x >= 0 else 10**9
    depth = node.depth
    clear = False
    death_seen = False
    lives_prev = node.lives
    last_dy = int(node.dy)
    for k in range(1, frames + 1):
        if ctx.deadline is not None and time.monotonic() > ctx.deadline:
            ctx.timed_out = True
            break
        _obs, _reward, terminated, truncated, _info = env.step(bits)
        rv = env.ram_values(addrs)
        x = int(rv[0])
        y = int(rv[1])
        scroll = int(rv[2]) + 256 * int(rv[3])
        lives = int(rv[4])
        # 逐帧锁存生命下降；2→3 不是死亡，3→2 是。任何短宏内加命再掉命
        # 都不能因为末帧生命等于父节点而被漏掉。
        if lives < lives_prev:
            death_seen = True
        lives_prev = lives
        world = x + scroll
        if world > pmax:
            pmax = world
        if x > smax:
            smax = x
        depth = node.depth + k
        # 真实逐帧 dy；节点里的 y_prev 要留给下一层判死，不能复用它算方向。
        cur_dy = 0 if y_prev is None else int(y) - int(y_prev)
        last_dy = cur_dy
        # 同一帧“清关标记变化 + 掉命”不能算成功：先要求生命没减少。
        if (not death_seen
                and level_marker_matches(_marker_of(rv[5], rv[6]), target,
                                         start_marker)):
            clear = True
            break
        fall = fall + 1 if y >= FALL_Y else 0
        on_ground = y_prev is not None and y == y_prev and y < FALL_Y
        if death_seen:
            reason = "life"
        elif ctx.death_mode == "lives":
            # 移动平台可把 y 带过 240 再回卷，y 阈值会误杀真实存活状态；
            # 该模式只以生命减少/环境终止判死。
            reason = ""
        else:
            reason = _death_reason(
                x=x, y=y, y_prev=y_prev, world_scroll=scroll, max_x=smax,
                lives=lives, initial_lives=node.lives, use_lives=True,
                fall_streak=fall,
            )
        if reason == "respawn" and pmax >= respawn_floor:
            reason = ""                     # A3：清关后坐标复位不是死亡
        if reason or terminated or truncated:
            return _LevelNode(
                snap=None, link=_Link(node.link, bits, k), depth=depth, world=world,
                pmax=pmax, smax=smax, y=y, y_prev=y_prev, fall=fall,
                on_ground=on_ground, lives=lives, clear=False,
                delta=world - node.world, dy=cur_dy,
            )
        y_prev = y
    if ctx.timed_out:
        return _LevelNode(
            snap=None, link=_Link(node.link, bits, max(0, depth - node.depth)),
            depth=depth, world=world, pmax=pmax, smax=smax, y=y, y_prev=y_prev,
            fall=fall, on_ground=on_ground, lives=lives, clear=False,
            delta=world - node.world, dy=last_dy,
        )
    snap = env.dump_state()
    done = depth - node.depth           # 清关提前 break 时 < frames
    return _LevelNode(
        snap=snap, link=_Link(node.link, bits, done), depth=depth, world=world,
        pmax=pmax, smax=smax, y=y, y_prev=y_prev, fall=fall, on_ground=on_ground,
        lives=lives, clear=clear, delta=world - node.world, dy=last_dy,
    )


def _play_macro(anchor: _LevelNode, macro, ctx: _Ctx) -> _LevelNode:
    """从锚点逐段执行一个助跑宏（每段都逐帧判死/查关卡号，与 beam 层同口径）。

    每段前检查绝对 deadline：宏网格最坏有 240 个候选，不能在截止后继续
    枚举整轮。
    """
    node = anchor
    for bits, frames in macro:
        if ctx.deadline is not None and time.monotonic() > ctx.deadline:
            break
        node = _expand_level(node, bits, frames, ctx)
        if node.clear or not node.alive:
            break
    return node


def _macro_grid(k_rewind, m_run, j_jump, w_wait=(0, 30, 60, 90)):
    """助跑宏网格：可选等待 -> 左退 -> 右+B 助跑 -> A+右+B 起跳 -> 松手 6 帧。

    ``w_wait`` 是 1-2 末段/移动平台需要的“等平台/等相位”分支；纯 pmax 排序
    容易把等待分支饿死，宏注入是让等待真正进入候选。
    """
    out = []
    for w in w_wait:
        for k in k_rewind:
            for m in m_run:
                for j in j_jump:
                    seq = []
                    if w:
                        seq.append((0x00, int(w)))
                    if k:
                        seq.append((0x40, int(k)))
                    seq.append((0x82, int(m)))
                    seq.append((0x83, int(j)))
                    seq.append((0x00, 6))
                    out.append(seq)
    return out


DEFAULT_K_REWIND = (0, 16, 32, 48, 64)
DEFAULT_M_RUN = (12, 20, 28)
DEFAULT_J_JUMP = (10, 14, 18, 22)
DEFAULT_W_WAIT = (0, 30, 60, 90)


def _top_nodes(nodes: list[_LevelNode], k: int = 5) -> list[list]:
    ranked = sorted(nodes, key=_key_front)[:k]
    return [[int(n.world), int(n.y), bool(n.on_ground)] for n in ranked]


def search_level(
    env,
    snap,
    *,
    goal_x: int = -1,
    target_level: int,
    beam: int = 64,
    step: int = 2,
    max_frames: int = 4000,
    deadline: float | None = None,
    macro_rewind: bool = True,
    stall_trigger: int = 20,
    rewind: int = 60,
    actions=DEFAULT_ACTIONS,
    x_addr: int = 0x03AD,
    y_addr: int = 0x03B8,
    scroll_x_addr: int = 0x071C,
    scroll_page_addr: int = 0x071A,
    lives_addr: int = 0x075A,
    level_addr: int = 0x075F,
    progress=None,
    on_event=None,
    tail_beam: int = 1,
    macro_max_per_x: int = 2,
    macro_grid: tuple = (DEFAULT_K_REWIND, DEFAULT_M_RUN, DEFAULT_J_JUMP,
                         DEFAULT_W_WAIT),
    fingerprint: str = "legacy",
    death_mode: str = "y",
) -> LevelResult:
    """整关一次性 beam search：从 gameplay 快照搜到关卡号变化（清关）。

    ``goal_x < 0`` 表示该关没有可信的终点 x：只以关卡号变化判成功，
    不做 ``pmax >= goal_x`` 门槛，也不在终点区切换贪心尾段。

    评分 = 路径上达到的最大 world x（``pmax``，不是末端 x）；并列按“末端更靠前 →
    更高 → 动作号”打破；``alive`` 覆盖全部已走帧（复用 ``_death_reason``）。

    内存：前沿只保留 ``beam`` 个快照（``env.dump_state()``），历史只留 ``_Link`` 父指针
    链；另外维持一个容量 ``rewind // step + 3`` 的“最近 best 快照”环形缓冲给助跑宏
    的锚点用（O(30) 个，不是每层都存）。

    * ``progress(layer, best_x, beam_n, elapsed)``：每 50 层一次（调用方写 stderr）；
    * ``on_event(kind, **fields)``：``kind`` 为 ``"macro"`` / ``"macro_none"``，
      由调用方决定打印格式（本函数自己不 print、不写文件）。

    失败也返回 ``LevelResult``（``level_clear=False``），诊断放在
    ``stuck_x / last_best_x / top5``。
    """
    beam = int(beam)
    step = int(step)
    max_frames = int(max_frames)
    goal_x = int(goal_x)
    target_level = int(target_level)
    level_addr = int(level_addr)
    tail_beam = max(1, int(tail_beam))
    if beam < 1:
        raise ValueError(f"beam 必须 >= 1，得到 {beam}")
    if step < 1:
        raise ValueError(f"step 必须 >= 1，得到 {step}")
    if max_frames < step:
        raise ValueError(f"max_frames({max_frames}) 必须 >= step({step})")
    if target_level < 0:
        raise ValueError(f"target_level 必须 >= 0，得到 {target_level}")
    if level_addr < 0:
        raise ValueError(f"level_addr 必须 >= 0，得到 {level_addr}")
    if fingerprint not in _FINGERPRINTS:
        raise ValueError(f"fingerprint 必须是 {sorted(_FINGERPRINTS)} 之一，"
                         f"得到 {fingerprint!r}")
    if death_mode not in ("y", "lives"):
        raise ValueError(f"death_mode 必须是 'y' 或 'lives'，得到 {death_mode!r}")
    fp_front, fp_phase = _FINGERPRINTS[fingerprint]
    raw_actions = tuple(int(a) & 0xFF for a in actions)
    if not raw_actions:
        raise ValueError("actions 不能为空")

    t0 = time.perf_counter()
    addrs = _level_addrs(x_addr, y_addr, scroll_x_addr, scroll_page_addr, lives_addr,
                         level_addr)
    env.load_state(snap)
    rv = env.ram_values(addrs)
    x0 = int(rv[0])
    y0 = int(rv[1])
    world0 = x0 + int(rv[2]) + 256 * int(rv[3])
    lives_start = int(rv[4])
    start_marker = _marker_of(rv[5], rv[6])
    ctx = _Ctx(env, addrs, step, goal_x, target_level, start_marker, tail_beam,
               fp_front, fp_phase, deadline, death_mode=death_mode)

    root = _LevelNode(snap=snap, link=None, depth=0, world=world0, pmax=world0,
                      smax=x0, y=y0, y_prev=None, fall=0, on_ground=False,
                      lives=lives_start, dy=0)
    nodes: list[_LevelNode] = [root]
    best = root
    stall = 0
    layers = 0
    expanded = 0
    hist_best: list[int] = [world0]
    macro_episodes: dict[int, int] = {}
    grid = _macro_grid(*macro_grid) if macro_rewind else []
    anchor_ring: list[_LevelNode] = [root]
    anchor_cap = max(3, int(rewind) // max(1, step) + 3)

    def _elapsed() -> float:
        return time.perf_counter() - t0

    def _fail(why: str, nodes_now: list[_LevelNode]) -> LevelResult:
        if on_event is not None:
            on_event("fail", reason=why, stuck_x=int(best.pmax),
                     elapsed=_elapsed(), layers=layers)
        return LevelResult(
            segments=chain_segments(best.link), total_frames=int(best.depth),
            end_x=int(best.pmax), level_clear=False, lives_start=lives_start,
            lives_final=int(best.lives), layers=layers, expanded=expanded,
            elapsed_s=_elapsed(), stuck_x=int(best.pmax),
            last_best_x=[int(v) for v in hist_best[-3:]],
            top5=_top_nodes(nodes_now),
        )

    def _ok(node: _LevelNode) -> LevelResult:
        if on_event is not None:
            on_event("success", end_x=int(node.pmax), frames=int(node.depth),
                     elapsed=_elapsed(), layers=layers)
        return LevelResult(
            segments=chain_segments(node.link), total_frames=int(node.depth),
            end_x=int(node.pmax), level_clear=True, lives_start=lives_start,
            lives_final=int(node.lives), layers=layers, expanded=expanded,
            elapsed_s=_elapsed(), stuck_x=int(node.pmax),
            last_best_x=[int(v) for v in hist_best[-3:]], top5=[],
        )

    def _try_macro(base_x: int, node_list: list[_LevelNode]) -> _LevelNode | None:
        """D3b 助跑宏注入：从回卷锚点逐个试宏网格，返回第一个真正推进的存活节点。

        只在“卡死”（连续 stall_trigger 层不刷新 best_x）或“整层全灭”时调用；同一个
        ``best_x`` 最多注入 ``macro_max_per_x`` 轮，防止空转烧预算。
        """
        nonlocal expanded
        if not grid:
            return None
        if macro_episodes.get(int(base_x), 0) >= int(macro_max_per_x):
            return None
        if deadline is not None and time.monotonic() > deadline:
            return None
        anchor = None
        for cand in anchor_ring:
            if cand.alive and cand.depth <= node_list[0].depth - int(rewind):
                anchor = cand
                break
        if anchor is None:
            for cand in anchor_ring:
                if cand.alive:
                    anchor = cand
                    break
        if anchor is None:
            for cand in node_list:
                if cand.alive:
                    anchor = cand
                    break
        if anchor is None:
            return None
        macro_episodes[int(base_x)] = macro_episodes.get(int(base_x), 0) + 1
        for macro in grid:
            if deadline is not None and time.monotonic() > deadline:
                return None
            expanded += len(macro)
            node = _play_macro(anchor, macro, ctx)
            if deadline is not None and time.monotonic() > deadline:
                return None
            if node.clear and (goal_x < 0 or node.pmax >= goal_x):
                return node
            if node.alive and node.pmax > base_x + 8:
                if on_event is not None:
                    k_left = next((f for b, f in macro if b == 0x40), 0)
                    w_wait = macro[0][1] if macro[0][0] == 0x00 else 0
                    on_event("macro", layer=layers, k=k_left, w=w_wait,
                             m=macro[-3][1], j=macro[-2][1],
                             gain=int(node.pmax - base_x))
                return node
        if on_event is not None:
            on_event("macro_none", layer=layers, tried=len(grid), stuck_x=int(base_x))
        return None

    while True:
        if deadline is not None and time.monotonic() > deadline:
            return _fail("deadline", nodes)
        if nodes[0].depth >= max_frames:
            return _fail("max_frames", nodes)

        reached_goal = goal_x >= 0 and best.pmax >= goal_x
        eff_beam = tail_beam if reached_goal else beam
        if reached_goal and len(nodes) > eff_beam:
            nodes = nodes[:eff_beam]           # D4：终点区之后切贪心尾段

        kids: list[_LevelNode] = []
        for node in nodes:
            for bits in raw_actions:
                expanded += 1
                kid = _expand_level(node, bits, step, ctx)
                if ctx.timed_out:
                    return _fail("deadline", nodes)
                if kid.clear:
                    if goal_x < 0 or kid.pmax >= goal_x:
                        return _ok(kid)
                    continue                    # 关卡号变了但没到终点区：不可信
                if kid.alive:
                    kids.append(kid)
        layers += 1
        if not kids:
            got = _try_macro(int(best.pmax), nodes)
            if got is not None:
                if got.clear:
                    return _ok(got) if (goal_x < 0 or got.pmax >= goal_x) else _fail("all_dead", nodes)
                nodes = [got]
                best = got
                hist_best.append(int(got.pmax))
                stall = 0
                anchor_ring = [got]
                continue
            return _fail("all_dead", nodes)

        nodes = _select_level(kids, min(eff_beam, len(kids)), stall,
                              ctx.fp_front, ctx.fp_phase)
        prev_best_x = best.pmax
        best = nodes[0]
        hist_best.append(int(best.pmax))
        if best.pmax > prev_best_x:
            stall = 0
        else:
            stall += 1

        anchor_ring.append(best)
        if len(anchor_ring) > anchor_cap:
            del anchor_ring[: len(anchor_ring) - anchor_cap]

        if progress is not None and layers % 50 == 0:
            progress(layers, int(best.pmax), len(nodes), _elapsed())

        # ---- D3b：卡死时注入助跑宏（rewind + 强制前缀）----
        if stall >= max(1, int(stall_trigger)):
            got = _try_macro(int(best.pmax), nodes)
            if got is not None:
                if got.clear:
                    return _ok(got)
                nodes = [got]
                best = got
                hist_best.append(int(got.pmax))
                stall = 0
                anchor_ring = [got]
                continue
            stall = 0
            anchor_ring = [best]

    # 不可达
    return _fail("unreachable", nodes)
