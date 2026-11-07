"""规则快环：P100 安全 → P90 地形 → P80 脱困 → P50 推进。

它不是“智能”，但它是双环的兜底：Laya 不可用时系统仍然能躲坑、撞墙起跳。
所有条件只依赖 PerceptionFrame 的跨游戏字段，不依赖具体游戏 RAM。
"""
from __future__ import annotations

from dataclasses import dataclass

from fca.act.buttons import Button, pack
from fca.contracts import ActionCommand, PerceptionFrame, Policy

RIGHT = pack(Button.RIGHT)
LEFT = pack(Button.LEFT)
JUMP = pack(Button.A)

# policy.risk → 敌人躲避触发距离（像素）。2/3/5/7 tile。
RISK_PX = {"rush": 32, "normal": 48, "cautious": 80, "defensive": 112}


@dataclass
class RuleDecision:
    command: ActionCommand
    reason: str


class RuleController:
    def __init__(
        self,
        policy: Policy | None = None,
        *,
        jump_frames: int = 18,
        jump_cooldown: int = 36,
        stuck_frames: int = 45,
        back_frames: int = 18,
        use_wall_jump: bool = True,
        advance_bits: int | None = None,
    ) -> None:
        self.policy = policy or Policy()
        self.advance_bits = RIGHT if advance_bits is None else int(advance_bits)
        self.jump_bits = JUMP | self.advance_bits
        self.jump_frames = int(jump_frames)
        self.jump_cooldown = int(jump_cooldown)
        self.stuck_threshold = int(stuck_frames)
        self.back_frames = int(back_frames)
        self.use_wall_jump = bool(use_wall_jump)
        self._last_x: float | None = None
        self._stuck = 0
        self._jump_until = -1
        self._cooldown_until = -1
        self._back_until = -1

    @property
    def stuck(self) -> int:
        return self._stuck

    def reset_stuck(self) -> None:
        self._stuck = 0

    def _cmd(self, bits: int, ttl: int, reason: str) -> RuleDecision:
        return RuleDecision(ActionCommand(bits=bits, ttl=ttl, macro=reason), reason)

    def _policy_for(self, pf: PerceptionFrame) -> Policy:
        """整份策略要么有效，要么回规则默认，不能只清 action。"""
        p = self.policy
        if p.expires_frame and pf.frame_id > p.expires_frame:
            return Policy()
        return p

    def step(self, pf: PerceptionFrame) -> RuleDecision:
        frame = int(pf.frame_id)
        p = pf.player
        if p is None or p.box is None:
            return self._cmd(0, 4, "no_player")
        policy = self._policy_for(pf)

        # SMB 的屏幕 x 会被镜头锁在 ~112；必须加 scroll_x 才是真实进度。
        x = p.box.x + pf.scroll_x
        if self._last_x is not None:
            if abs(x - self._last_x) < 0.75:
                self._stuck += 1
            else:
                self._stuck = 0
        self._last_x = x

        # 后退助跑阶段：不要被 jump hold 提前打断；但身后出现坑就立即中止后退。
        if frame < self._back_until:
            if pf.pit_behind_t > 0:
                self._back_until = -1
                self._jump_until = frame + self.jump_frames
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(JUMP | RIGHT, 6, "backup_abort_jump")
            return self._cmd(LEFT, 6, "stuck_backup")

        # 跳跃保持：快环每 33ms 重发一次，内核按 ttl 连续按住 A
        if frame < self._jump_until:
            return self._cmd(self.jump_bits, 6, "jump_hold")

        # P100：坑/墙。预留 2 tile 助跑；Laya 的 jump_plan 可覆盖。
        def obstacle_action(distance: int, jump_reason: str) -> RuleDecision:
            plan = policy.jump_plan
            d = distance if distance > 0 else 1
            if plan == "back_up":
                return self._cmd(LEFT, 6, "back_up")
            if plan == "wait":
                return self._cmd(0, 6, "wait")
            if plan == "jump_now" or d <= 2:
                self._jump_until = frame + self.jump_frames
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, jump_reason)
            # auto / run_up_jump：先按 B 跑，接近到 2 tile 内再跳。
            return self._cmd(self.advance_bits, 6, "run_up")

        if pf.pit_ahead_t > 0 and p.on_ground:
            return obstacle_action(pf.pit_distance_t, "pit_jump")

        risk_px = RISK_PX.get(policy.risk, 48)

        # P97：近距离踩敌。比“跳过去”更短促，落点更容易踩中。
        for e in pf.entities:
            if e.kind not in ("enemy_walker", "enemy_koopa"):
                continue
            dx = e.box.cx - p.box.cx
            dy = e.box.cy - p.box.cy
            if 0 < dx <= 28 and abs(dy) <= 20 and p.on_ground and frame >= self._cooldown_until:
                self._jump_until = frame + 10
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "stomp")

        # P96：飞行敌人/子弹 → 跳跃闪避
        for e in pf.entities:
            if e.kind not in ("enemy_flyer", "projectile"):
                continue
            dx = e.box.cx - p.box.cx
            dy = e.box.cy - p.box.cy
            if -16 < dx <= risk_px and -40 <= dy <= 24 and frame >= self._cooldown_until:
                self._jump_until = frame + 12
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "dodge")

        # P93：问号箱/砖块在头顶前方 → 跳起撞它（出道具/金币）。
        for e in pf.entities:
            if e.kind != "block":
                continue
            dx = e.box.cx - p.box.cx
            dy = e.box.cy - p.box.cy
            if 0 < dx <= 40 and -52 <= dy <= -8 and p.on_ground and frame >= self._cooldown_until:
                self._jump_until = frame + 12
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "block_hit")

        # P94：道具。上方就跳，同层/前方就走过去；这是“吃道具”的显式动作。
        for e in pf.entities:
            if e.kind != "item":
                continue
            dx = e.box.cx - p.box.cx
            dy = e.box.cy - p.box.cy
            if abs(dx) <= 80 and -56 <= dy <= 40:
                if dy < -8 and p.on_ground and frame >= self._cooldown_until:
                    self._jump_until = frame + 12
                    self._cooldown_until = self._jump_until + self.jump_cooldown
                    return self._cmd(self.jump_bits, 6, "item_jump")
                if dx > 4:
                    return self._cmd(self.advance_bits, 6, "item_collect")
                if dx < -4:
                    return self._cmd(LEFT, 6, "item_collect")

        # P92：终点旗杆。靠近后只前进；关卡清理由 runner 按 goal_x/flag 判定。
        for e in pf.entities:
            if e.kind != "goal":
                continue
            dx = e.box.cx - p.box.cx
            if 0 < dx <= 120:
                return self._cmd(self.advance_bits, 6, "goal_advance")

        # P91：YOLO 水管实体。地面上的水管按墙处理，提前 2 tile 跳。
        for e in pf.entities:
            if e.kind != "pipe":
                continue
            dx = e.box.cx - p.box.cx
            if 0 < dx <= 48 and p.on_ground and frame >= self._cooldown_until:
                return obstacle_action(max(1, round(dx / 16)), "pipe_jump")

        # P89：金币。上方就跳，前方就走过去。
        for e in pf.entities:
            if e.kind != "coin":
                continue
            dx = e.box.cx - p.box.cx
            dy = e.box.cy - p.box.cy
            if abs(dx) <= 56 and -48 <= dy <= 24:
                if dy < -8 and p.on_ground and frame >= self._cooldown_until:
                    self._jump_until = frame + 10
                    self._cooldown_until = self._jump_until + self.jump_cooldown
                    return self._cmd(self.jump_bits, 6, "coin_jump")
                if dx > 4:
                    return self._cmd(self.advance_bits, 6, "coin_collect")

        # P95：稍远的敌人 → 按 policy.risk 决定提前量
        for e in pf.entities:
            if e.kind not in ("enemy_walker", "enemy_koopa", "enemy_flyer"):
                continue
            dx = e.box.cx - p.box.cx
            dy = e.box.cy - p.box.cy
            if 0 < dx <= risk_px and abs(dy) <= 24 and frame >= self._cooldown_until:
                self._jump_until = frame + self.jump_frames
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "enemy_jump")

        # P90：前方有墙/水管。贴墙且速度低时先退一步，避免原地撞墙跳。
        if self.use_wall_jump and pf.wall_ahead_t > 0 and p.on_ground and frame >= self._cooldown_until:
            if (pf.wall_distance_t <= 1 and abs(p.vx) < 1.0
                    and self._stuck >= 6):
                self._back_until = frame + self.back_frames
                return self._cmd(LEFT, 6, "wall_backup")
            return obstacle_action(pf.wall_distance_t, "wall_jump")

        # P88：Laya 单问动作，快环立即执行；低置信时 action 为空，走规则。
        if (policy.action
                and policy.action_conf >= 0.10
                and policy.action_p >= 0.30):
            a = policy.action
            if a == "back":
                return self._cmd(LEFT, 6, "laya_back")
            if a == "wait":
                return self._cmd(0, 6, "laya_wait")
            if a == "shoot":
                return self._cmd(pack(Button.B) | self.advance_bits, 6, "laya_shoot")
            if a in ("jump", "jump_now", "jump_right"):
                self._jump_until = frame + 10
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "laya_jump")
            if a == "run_right":
                return self._cmd(self.advance_bits, 6, "laya_run")
            if a == "duck":
                return self._cmd(pack(Button.DOWN), 6, "laya_duck")
            if a == "stomp":
                self._jump_until = frame + 10
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "laya_stomp")
            if a == "collect":
                return self._cmd(self.advance_bits, 6, "laya_collect")

        # P80：卡住 → 先退一点，再助跑跳。
        # 但身后就是坑时绝不能后退：直接原地/向前跳。
        if self._stuck >= self.stuck_threshold and frame >= self._cooldown_until:
            self._stuck = 0
            if pf.pit_behind_t > 0:
                self._jump_until = frame + self.jump_frames
                self._cooldown_until = self._jump_until + self.jump_cooldown
                return self._cmd(self.jump_bits, 6, "stuck_jump_no_backup")
            self._back_until = frame + self.back_frames
            self._jump_until = self._back_until + self.jump_frames
            self._cooldown_until = self._jump_until + self.jump_cooldown
            return self._cmd(LEFT, 6, "stuck_backup")

        # P50：按策略方向推进
        if policy.target in ("advance_right", "explore_vertical"):
            return self._cmd(self.advance_bits, 6, "advance_right")
        if policy.target == "advance_left":
            return self._cmd(LEFT, 6, "advance_left")
        if policy.target == "retreat":
            return self._cmd(LEFT, 6, "retreat")

        # P10：没有方向就站着
        return self._cmd(0, 6, "hold")
