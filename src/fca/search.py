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
