"""完整双环：内核子进程 60 Hz + 快环 30 Hz + Laya 慢环 ~1.5 Hz。

    python -m fca.loop --game supermario --frames 600
    python -m fca.loop --game supermario --frames 600 --no-laya

快环从不等待慢环：PolicyStore 读的是副本；SlowLoop.submit 是 non-blocking，
慢环落后时丢旧 state 保最新。内核在独立 .venv314 进程里，崩了也不会拖垮主控。
"""
from __future__ import annotations

import argparse
import time
from collections import deque

from fca.act.buttons import Button, pack
from fca.config import load_profile
from fca.contracts import ActionCommand, GameProfile, Policy
from fca.decide.laya_client import LayaClient
from fca.decide.policy import PolicyStore
from fca.decide.rules import RuleController, RuleDecision
from fca.decide.slow_loop import SlowLoop
from fca.encode.state import encode_checked
from fca.kernel.client import KernelClient, KernelError, run_boot
from fca.perceive.oam import OamPerception
from fca.perceive.structured import to_world_state


def _ram_lives(pkt, profile) -> int:
    """生命值以 RAM 的 $075A 为准；地址未配置时回退配置常量。"""
    if profile.lives_addr < 0:
        return int(profile.lives)
    return int(pkt.ram[profile.lives_addr])


def merge_entities(base, extra, *, iou_threshold: float = 0.5) -> list:
    """OAM 实体与 YOLO 实体合并（返回新列表，不改入参）。

    规则：base 中与某条 extra 同类（kind 相同）且 IoU > 阈值的位置被 extra 覆盖，
    其余 extra 追加。刻意保留 OAM 的全部实体（含 enemy/pit），避免“整体替换”
    让 pit/wall 这类只由 OAM 给的判定凭空变少。
    """
    merged = list(base)
    for e in extra:
        hit = -1
        for i, b in enumerate(merged):
            if b.kind == e.kind and b.box.iou(e.box) > iou_threshold:
                hit = i
                break
        if hit >= 0:
            merged[hit] = e
        else:
            merged.append(e)
    return merged


class DualLoop:
    def __init__(
        self,
        profile: GameProfile,
        *,
        use_laya: bool = True,
        fps: int = 30,
        state_every: int = 12,
        quiet: bool = False,
        yolo_model: str | None = None,
        use_mpc: bool = False,
        mpc_cooldown: int = 90,
    ) -> None:
        self.profile = profile
        self.use_laya = use_laya
        self.fps = max(1, int(fps))
        self.state_every = max(1, int(state_every))
        self.quiet = quiet
        self.yolo_model = yolo_model
        self.use_mpc = use_mpc
        self.mpc_cooldown = int(mpc_cooldown)
        self._mpc_plan: deque[tuple[int, int]] = deque()
        self._mpc_until = -1
        self._mpc_bits = 0
        self._mpc_cooldown_until = -1
        self.mpc_calls = 0
        self.mpc_wins = 0
        self.mpc_resumes = 0

        self.store = PolicyStore(Policy(target="advance_right", risk="normal"))
        self.advance_bits = profile.advance_bits or pack(Button.RIGHT)
        self.controller = RuleController(
            use_wall_jump=profile.wall_jump, advance_bits=self.advance_bits
        )
        self.slow: SlowLoop | None = None
        self.policy_updates = 0
        self.last_policy_key: tuple | None = None
        self.fast_times: list[float] = []
        self.deaths = 0
        self._no_player = 0
        self._death_latched = False
        self._last_x: float | None = None
        self.max_x = 0.0
        self.final_x = 0.0
        self._last_max_x = 0.0
        self._last_progress_frame = -1
        self._actions: list[str] = []

    def _on_policy(self, policy: Policy, answer, _state: str) -> None:
        self.policy_updates += 1
        key = (policy.target, policy.risk, policy.source, policy.needs_review)
        if self.quiet or key == self.last_policy_key:
            return
        self.last_policy_key = key
        p = getattr(answer, "intent_p", None)
        c = getattr(answer, "intent_conf", None)
        extra = f"p={p:.3f} conf={c:.3f}" if p is not None and c is not None else str(answer)
        print(
            f"[slow] target={policy.target} risk={policy.risk} "
            f"src={policy.source} review={policy.needs_review} {extra}"
        )

    def _resume_after_probe(self, k: KernelClient, pkt) -> None:
        """probe/search 会把内核置为 paused；主循环随后只用 send 送键，
        内核不会自行恢复。这里用空 plan 绑定**探测时的实际帧号**解除暂停。

        不能用 ``pkt.frame_id``：内核 60 Hz、快环 30 Hz，从 ``latest_frame``
        到 ``probe`` 之间内核通常已经前进 1~2 帧；用旧帧号会 plan_ack 失败，
        内核继续暂停，主循环随后 ``latest_frame`` 超时——实测 600 帧只跑到 220。
        """
        probe_frame = int(getattr(k, "last_probe_frame", -1))
        if probe_frame < 0 and hasattr(k, "latest_frame"):
            try:
                # 内核已暂停时，最后发布的帧就是暂停帧；比旧 pkt 更可靠。
                probe_frame = int(k.latest_frame(timeout=0.2, new_only=False).frame_id)
            except Exception:      # noqa: BLE001 - 读不到就退回旧帧号
                probe_frame = -1
        frame_id = probe_frame if probe_frame >= 0 else int(pkt.frame_id)
        try:
            k.resume(frame_id)
            self.mpc_resumes += 1
        except (KernelError, TimeoutError) as exc:
            # 帧已推进说明内核本来就在跑（或探测前就失败），不需要恢复。
            if not self.quiet:
                print(f"[mpc] resume skipped frame={frame_id}: {exc}")

    def _run_mpc(self, k: KernelClient, pf, pkt) -> None:
        if pf.player is None or pf.player.box is None:
            return
        x0 = pf.player.box.x + pf.scroll_x
        a, left = pack(Button.A), pack(Button.LEFT)
        adv = self.advance_bits
        jump = a | adv
        candidates = [
            [[jump, 18], [adv, 12]],
            [[left, 12], [jump, 18], [adv, 12]],
            [[adv, 30]],
            [[a, 12], [adv, 18]],
        ]
        try:
            results = k.probe(
                candidates,
                x_addr=self.profile.player_x_addr,
                y_addr=self.profile.player_y_addr,
                scroll_x_addr=self.profile.scroll_x_addr,
                scroll_page_addr=self.profile.scroll_page_addr,
                horizon=30,
            )
        except Exception as exc:  # noqa: BLE001
            if not self.quiet:
                print(f"[mpc] probe failed: {exc}")
            self._mpc_cooldown_until = pkt.frame_id + 60
            return
        finally:
            self._resume_after_probe(k, pkt)

        self.mpc_calls += 1
        safe = [r for r in results if not r.get("done")]
        if not safe:
            self._mpc_cooldown_until = pkt.frame_id + 60
            if not self.quiet:
                print(f"[mpc] all candidates done x={x0:.0f}")
            return
        best = max(
            safe,
            key=lambda x: (x.get("max_world_x", -1), x.get("world_x", -1)),
        )
        if best.get("max_world_x", -1) > x0 + 2:
            self._mpc_plan = deque(
                (int(seg[0]), int(seg[1]))
                for seg in candidates[int(best["candidate"])]
            )
            self._mpc_until = -1
            self._mpc_cooldown_until = pkt.frame_id + self.mpc_cooldown
            self.controller.reset_stuck()
            self.mpc_wins += 1
            if not self.quiet:
                print(f"[mpc] x={x0:.0f} best={best} -> plan")
        else:
            self._mpc_cooldown_until = pkt.frame_id + 60
            if not self.quiet:
                print(f"[mpc] no progress x={x0:.0f} best={best}")

    def run(self, max_frames: int = 600, max_seconds: float = 0.0) -> dict:
        profile = self.profile
        ram_anchor = (
            (profile.player_x_addr, profile.player_y_addr)
            if profile.player_x_addr >= 0 and profile.player_y_addr >= 0 else None
        )
        scroll_anchor = (
            (profile.scroll_x_addr, profile.scroll_page_addr)
            if profile.scroll_x_addr >= 0 and profile.scroll_page_addr >= 0 else None
        )
        percep = OamPerception(
            ground_y=profile.ground_y,
            player_start=profile.player_start,
            player_min_height=profile.player_min_height,
            player_ram_addr=ram_anchor,
            player_size=(profile.player_w, profile.player_h),
            scroll_addr=scroll_anchor,
        )

        t0 = time.perf_counter()
        # 先连接内核但不要放行：加载 Laya/YOLO 期间不推进游戏时间。
        k = KernelClient(profile.rom, realtime=True, max_frames=0, autostart=False)
        try:
            if self.use_laya:
                client = LayaClient()
                # 先把 808 MB 权重和 ModernBERT 加载完，避免快环启动后和加载抢 CPU。
                try:
                    t_load = time.perf_counter()
                    client.load()
                    if not self.quiet:
                        print(f"laya loaded device={client.device} "
                              f"in {time.perf_counter() - t_load:.2f}s")
                    self.slow = SlowLoop(client, self.store, on_update=self._on_policy)
                    self.slow.start()
                except Exception as exc:  # noqa: BLE001 - 慢环不可用就退规则
                    if not self.quiet:
                        print(f"laya load failed ({exc}); rules only")
                    self.slow = None

            detector = None
            if self.yolo_model:
                from fca.perceive.yolo import YoloDetector

                detector = YoloDetector(self.yolo_model)
                detector.warmup()
                if not self.quiet:
                    print(f"yolo {detector.info()}")

            k.start()
            run_boot(k, profile)
            boot_frame = k.latest_frame().frame_id
            if not self.quiet:
                print(f"boot frame={boot_frame} in {time.perf_counter() - t0:.2f}s")

            processed = 0
            last_state_frame = -10**9
            next_tick = time.perf_counter()
            while processed < max_frames:
                if max_seconds and time.perf_counter() - t0 > max_seconds:
                    break
                t_tick = time.perf_counter()
                try:
                    pkt = k.latest_frame(timeout=0.5)
                except TimeoutError:
                    break

                pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
                if detector is not None:
                    yolo_entities = [
                        e for e in detector.predict(pkt.screen) if e.kind != "player"
                    ]
                    if yolo_entities:
                        # 合并而不是整体替换：OAM 的 block/pipe/pit 不能被 YOLO 抹掉
                        pf.entities = merge_entities(pf.entities, yolo_entities)
                        pf.meta["entities_source"] = "oam+yolo"
                    else:
                        pf.meta["entities_source"] = "oam"
                if pf.player is None:
                    self._no_player += 1
                    if self._no_player >= 12 and not self._death_latched:
                        self.deaths += 1
                        self._death_latched = True
                else:
                    self._no_player = 0
                    self._death_latched = False
                    if pf.player.box is not None:
                        x = pf.player.box.x
                        # SMB 掉坑/受伤后从左侧 x≈40 重生；后退最多十几像素。
                        wx = x + pf.scroll_x
                        if self._last_x is not None and self._last_x > 200 and wx < 150:
                            self.deaths += 1
                        self._last_x = wx
                        self.final_x = wx
                        if wx > self.max_x:
                            self.max_x = wx
                        if self.max_x > self._last_max_x + 2:
                            self._last_max_x = self.max_x
                            self._last_progress_frame = pkt.frame_id

                policy = self.store.get()
                if self._mpc_plan or pkt.frame_id < self._mpc_until:
                    if pkt.frame_id >= self._mpc_until:
                        self._mpc_bits, frames = self._mpc_plan.popleft()
                        self._mpc_until = pkt.frame_id + frames
                    decision = RuleDecision(
                        ActionCommand(self._mpc_bits, 6, "mpc"), "mpc"
                    )
                else:
                    self.controller.policy = policy
                    decision = self.controller.step(pf)
                    plateau = (
                        self._last_progress_frame >= 0
                        and pkt.frame_id - self._last_progress_frame >= 60
                    )
                    if (self.use_mpc and self.profile.player_x_addr >= 0
                            and (self.controller.stuck >= self.controller.stuck_threshold or plateau)
                            and pkt.frame_id >= self._mpc_cooldown_until):
                        self._run_mpc(k, pf, pkt)
                        if self._mpc_plan:
                            self._mpc_bits, frames = self._mpc_plan.popleft()
                            self._mpc_until = pkt.frame_id + frames
                            decision = RuleDecision(
                                ActionCommand(self._mpc_bits, 6, "mpc"), "mpc"
                            )
                k.send(decision.command.bits, ttl=decision.command.ttl,
                       macro=decision.reason)
                self._actions.append(decision.reason)
                self._actions = self._actions[-6:]

                if pkt.frame_id - last_state_frame >= self.state_every:
                    ws = to_world_state(
                        pf,
                        game=profile.name,
                        level=profile.level,
                        lives=_ram_lives(pkt, profile),
                        elapsed_s=pkt.frame_id // 60,
                        goal=profile.goal,
                        recent_actions=self._actions,
                        deaths=self.deaths,
                        form="small",
                        player_desc=profile.player_desc,
                    )
                    if ws is not None and self.slow is not None:
                        try:
                            text, _ = encode_checked(ws, style="laya", max_entities=2)
                            self.slow.submit(text, pkt.frame_id)
                        except ValueError as exc:
                            if not self.quiet:
                                print(f"[slow] state 压缩失败: {exc}")
                    last_state_frame = pkt.frame_id

                if not self.quiet and pkt.frame_id % 60 < 2:
                    p = pf.player
                    print(
                        f"frame={pkt.frame_id:4d} x={p.box.x if p and p.box else -1:5.1f} "
                        f"wx={self.final_x:5.1f} max={self.max_x:5.1f} "
                        f"pit={pf.pit_ahead_t} behind={pf.pit_behind_t} "
                        f"wall={pf.wall_ahead_t} act={decision.reason:20s} "
                        f"policy={policy.target}/{policy.risk}/{policy.source}"
                    )

                if processed >= 10:  # 去掉启动/Laya 首次加载的冷启动抖动
                    self.fast_times.append((time.perf_counter() - t_tick) * 1000)
                processed += 1
                next_tick += 1.0 / self.fps
                now = time.perf_counter()
                if next_tick > now:
                    time.sleep(next_tick - now)
                else:
                    next_tick = now

            times = sorted(self.fast_times)
            p50 = times[len(times) // 2] if times else 0.0
            p99 = times[min(len(times) - 1, int(len(times) * 0.99))] if times else 0.0
            return {
                "processed": processed,
                "boot_frame": boot_frame,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "deaths": self.deaths,
                "max_x": round(self.max_x, 1),
                "final_x": round(self.final_x, 1),
                "fast_p50_ms": round(p50, 2),
                "fast_p99_ms": round(p99, 2),
                "policy_updates": self.policy_updates,
                "mpc_calls": self.mpc_calls,
                "mpc_wins": self.mpc_wins,
                "mpc_resumes": self.mpc_resumes,
                "policy": self.store.get(),
                "slow_predictions": self.slow.predictions if self.slow else 0,
                "slow_errors": self.slow.errors if self.slow else 0,
            }
        finally:
            if self.slow is not None:
                self.slow.stop()
            k.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--frames", type=int, default=600, help="boot 后快环帧数")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-seconds", type=float, default=0.0)
    ap.add_argument("--no-laya", action="store_true")
    ap.add_argument("--yolo", action="store_true", help="启用 FC sprite YOLO 实体源")
    ap.add_argument("--yolo-model", default="models/fc_smb4_openvino_model")
    ap.add_argument("--mpc", action="store_true", help="启用 MPC probe（默认关闭，probe 帧 p99 会升高）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    loop = DualLoop(
        load_profile(args.game),
        use_laya=not args.no_laya,
        fps=args.fps,
        quiet=args.quiet,
        yolo_model=args.yolo_model if args.yolo else None,
        use_mpc=args.mpc,
    )
    stats = loop.run(max_frames=args.frames, max_seconds=args.max_seconds)
    print("stats", {k: v for k, v in stats.items() if k != "policy"})
    p = stats["policy"]
    print(f"final_policy target={p.target} risk={p.risk} src={p.source} "
          f"p={p.intent_p:.3f} conf={p.intent_conf:.3f} review={p.needs_review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
