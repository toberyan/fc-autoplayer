"""一命求解器：每轮用内核窗口搜索（beam search）算出一段动作，再原子执行。

不是规则控制器：每个决策点让内核在快照上做窗口内确定性搜索，只接受
“到 commit 帧为止不掉命且 world x 最大”的计划，然后按计划执行并在
计划结束时原子暂停（`plan(pause_at_end=True)`）。代价是搜索时内核暂停
（60 帧窗口约 4~5 s），不适合实时，但用于“自动一命通关”的离线/慢速运行。

    python -m fca.solver --game supermario --max-frames 2000 --block-frames 60
"""
from __future__ import annotations

import argparse
import sys
import time
from collections import deque

from fca.act.buttons import Button, pack
from fca.config import load_profile
from fca.kernel.client import KernelClient, KernelError, run_boot
from fca.perceive.oam import OamPerception

STUCK_PLANS = 5                  # 连续未前进的计划次数上限
ALIVE_CONFIRM_FRAMES = 200       # 存活确认帧数
ALIVE_MISS_FRAMES = 12           # 玩家框连续消失帧数
STOP_WORLD_X = 1100              # 默认停止点（0 或负 = 不启用）


def PauseTimeout(frames: int) -> float:
    """等 plan_done 的超时：60 帧 ≈ 1 s 实时，5 s 有 5 倍余量。"""
    return max(5.0, float(frames) / 15.0)


def search_failure(world_x: float, dead_frame: int) -> str:
    """dead 路径的失败文案：必须同时包含 'all candidates dead' 与 'dead'。"""
    return f"all candidates dead at wx={world_x:.0f} (dead_frame={dead_frame})"


def _ram_world_x(ram, profile) -> float | None:
    """RAM 世界的玩家 x：屏幕 x + 合成滚动量。地址未配置时返回 None。

    与 probe 的 x_commit 同源，避免拿 OAM 的 float 像素 x 去比 RAM 的整数 x
    （两者差 1~3 px 会让“原地不动”被判成“退步”）。
    """
    if profile.player_x_addr < 0:
        return None
    scroll = 0
    if profile.scroll_x_addr >= 0 and profile.scroll_page_addr >= 0:
        scroll = (int(ram[profile.scroll_x_addr])
                  + 256 * int(ram[profile.scroll_page_addr]))
    return float(int(ram[profile.player_x_addr]) + scroll)



class OneLifeSolver:
    def __init__(
        self,
        profile,
        *,
        max_frames: int = 3000,
        horizon: int = 150,
        block_frames: int = 45,
        stop_world_x: int = STOP_WORLD_X,
        quiet: bool = False,
    ) -> None:
        self.profile = profile
        self.max_frames = int(max_frames)
        self.horizon = int(horizon)
        self.block_frames = max(10, int(block_frames))
        self.stop_world_x = int(stop_world_x)
        self.quiet = quiet
        self.adv = profile.advance_bits or pack(Button.RIGHT)
        self.jump = pack(Button.A) | self.adv
        self.left = pack(Button.LEFT)
        self.probes = 0
        self.max_world_x = 0.0
        self.final_world_x = 0.0
        self.lives_start = -1
        self.lives_final = -1
        self.start_level = -1
        self.goal_reached = False
        self.goal_frame = -1
        self.transition_level = -1
        self.level_clear = False
        self.life_lost = False
        self.planning_failed = False
        self.failed = False
        self.failure = ""
        self.nonadv_streak = 0
        self.regress_plans = 0
        self.alive_confirmed = False
        self.search_rounds = 0
        self.search_expanded = 0
        self.stopped_at_target = False
        self.commit_frames = self.block_frames
        if self.commit_frames > self.horizon:
            raise ValueError(
                f"block_frames({self.commit_frames}) 必须 <= horizon({self.horizon})"
            )

    def _candidates(self) -> list[list[list[int]]]:
        """Deprecated: 48 个固定模板。run() 已改用内核窗口搜索，这里只为兼容保留。"""
        adv, jump, left = self.adv, self.jump, self.left
        back = left | pack(Button.B)
        out: list[list[list[int]]] = []
        self._primary: set[int] = set()
        # 先用 24 帧跳（已验证能到 world x≈1564），不安全时才启用 40 帧长跳。
        for delay in (0, 12, 24, 36, 48, 60):
            self._primary.add(len(out))
            out.append([[adv, delay], [jump, 24], [adv, 80]])
        self._primary.add(len(out))
        out.append([[adv, 150]])
        for back_frames in (30, 60, 90, 120):
            self._primary.add(len(out))
            out.append([[back, back_frames], [adv, 50], [jump, 24], [adv, 80]])
        for delay in (0, 12, 24, 36, 48, 60):
            out.append([[adv, delay], [jump, 40], [adv, 80]])
        for back_frames in (30, 60, 90, 120):
            out.append([[back, back_frames], [adv, 50], [jump, 40], [adv, 80]])
        # 1548-1563 是水管：先退到管前，再助跑 + 长按跳。
        for back_frames in (20, 40, 60):
            for run_frames in (20, 40, 60):
                for hold in (40, 60, 80):
                    self._primary.add(len(out))
                    out.append([[back, back_frames], [adv, run_frames],
                                [jump, hold], [adv, 80]])
        return out

    def _truncate(self, segments: list[list[int]]) -> list[list[int]]:
        """Deprecated: 按 block_frames 截断模板。run() 已不再使用，仅为兼容保留。"""
        out: list[list[int]] = []
        remaining = self.block_frames
        for bits, frames in segments:
            if remaining <= 0:
                break
            take = min(int(frames), remaining)
            if take > 0:
                out.append([int(bits), take])
                remaining -= take
        return out

    @staticmethod
    def _safe(result: dict) -> bool:
        """掉命/消失/掉出屏幕过滤（已不参与 _choose 的排序键，仅供外部调用兼容）。"""
        if bool(result.get("dead", result.get("lost_life", False))):
            return False
        x, y = int(result.get("x", 0)), int(result.get("y", 0))
        return not ((x == 0 and y == 0) or y > 244 or y < 0)

    def _choose(self, results: list[dict]) -> dict | None:
        """Deprecated: probe 结果的字典序选择。run() 已改用 search，签名与行为不变。

        没有任何 dead=False 的候选时返回 None（“全部候选都死”由 run() 的
        _judge_plan 负责翻译成失败文案）。
        """
        if not results:
            return None
        live = [
            r for r in results
            if not bool(r.get("dead", False)) and self._safe(r)
        ]
        if not live:
            return None

        def key(r: dict) -> tuple:
            return (not bool(r.get("dead", False)),
                    int(r.get("x_commit", r.get("x", -1))),
                    int(r.get("world_x", -1)),
                    -int(r.get("dead_frame", -1)))

        return max(live, key=key)

    def _judge_plan(self, best: dict | None, current_world_x: float,
                    nonadv_streak: int) -> tuple[int, str]:
        """Deprecated: 旧模板链的接受/停滞判定。run() 已不再调用，行为保持不变。

        best is None 或 best['dead'] 为真 ⇒ 全部候选都死（活的一定赢排序）。
        其余情况一律接受，即使 x_commit 小于历史最大值——先退后助跑需要这个口子；
        连续 STUCK_PLANS 次没前进才判 stuck。
        """
        if best is None or bool(best.get("dead", False)):
            return nonadv_streak, f"all candidates dead at wx={current_world_x:.0f}"
        if int(best.get("x_commit", -1)) > current_world_x:
            return 0, ""
        streak = nonadv_streak + 1
        if streak >= STUCK_PLANS:
            return streak, f"stuck: {STUCK_PLANS} consecutive non-advancing plans"
        return streak, ""

    def _scan_alive(self, next_packet, *, lives_addr: int, start_lives: int,
                    player_present=None, frames: int = ALIVE_CONFIRM_FRAMES,
                    miss_frames: int = ALIVE_MISS_FRAMES) -> dict:
        """停止后空按 frames 帧，确认角色仍然活着。

        硬事实只有两条：$075A 变化，或玩家框连续消失 miss_frames 帧。
        next_packet 是取帧回调（可抛异常，由调用方处理），player_present 为
        None 时关闭“框消失”规则（旗杆/切关期间框会正常消失）。
        """
        miss = 0
        miss_max = 0
        lives_final = int(start_lives)
        n = 0
        for i in range(max(0, int(frames))):
            pkt = next_packet()
            n = i + 1
            if lives_addr is not None and int(lives_addr) >= 0:
                lives_final = int(pkt.ram[int(lives_addr)])
                if int(start_lives) >= 0 and lives_final != int(start_lives):
                    return {"alive_confirmed": False, "failure": "death after stop",
                            "lives_final": lives_final, "frames": n,
                            "miss_max": miss_max}
            if player_present is not None:
                try:
                    present = bool(player_present(pkt))
                except Exception:  # noqa: BLE001 - 判框失败按“没有玩家”处理
                    present = False
                if present:
                    miss = 0
                else:
                    miss += 1
                    miss_max = max(miss_max, miss)
                    if miss >= int(miss_frames):
                        return {"alive_confirmed": False,
                                "failure": "death after stop",
                                "lives_final": lives_final, "frames": n,
                                "miss_max": miss_max}
        return {"alive_confirmed": True, "failure": "", "lives_final": lives_final,
                "frames": n, "miss_max": miss_max}

    def _dump_failure(self, pkt, result: dict) -> None:
        """失败现场留档：一行 search 摘要 + 一张截图（旧候选清单已无意义）。"""
        if self.quiet:
            return
        frames = sum(int(f) for _, f in (result.get("segments") or []))
        self._say(f"  search dead: alive={result.get('alive')} "
                  f"dead_frame={result.get('dead_frame')} "
                  f"x_commit={result.get('x_commit')} frames={frames}")
        try:
            import cv2
            cv2.imwrite("/tmp/fc_solver_fail.png",
                        cv2.cvtColor(pkt.screen, cv2.COLOR_RGB2BGR))
            self._say("saved /tmp/fc_solver_fail.png")
        except Exception as exc:  # noqa: BLE001 - 截图失败不影响结论
            self._say(f"screenshot skipped: {exc}")

    def _result_stats(self, processed: int, elapsed_s: float) -> dict:
        """最终 stats：既有 17 个键一个不少，新增 search_rounds/search_expanded/stopped_at_target。"""
        return {
            "processed": processed,
            "probes": self.probes,
            "max_world_x": round(self.max_world_x, 1),
            "final_world_x": round(self.final_world_x, 1),
            "lives_start": self.lives_start,
            "lives_final": self.lives_final,
            "start_level": self.start_level,
            "life_lost": self.life_lost,
            "planning_failed": self.planning_failed,
            "one_life": not self.life_lost and self.alive_confirmed,
            "goal_reached": self.goal_reached,
            "transition_level": self.transition_level,
            "level_clear": self.level_clear,
            "failure": self.failure,
            "elapsed_s": round(elapsed_s, 2),
            "regress_plans": self.regress_plans,
            "alive_confirmed": self.alive_confirmed,
            "search_rounds": self.search_rounds,
            "search_expanded": self.search_expanded,
            "stopped_at_target": self.stopped_at_target,
        }

    @staticmethod
    def level_progress(
        *,
        goal_x: int,
        world_x: float,
        current_level: int,
        target_level: int,
        goal_frame: int,
        frame_id: int,
        timeout: int = 300,
    ) -> tuple[bool, bool, int, str]:
        """返回 (进入终点区, 确认清关, 当前关卡号, 失败原因)。

        进入终点区后锁存；之后坐标可能因切关重置，不能再要求 world_x>=goal_x。
        只有当前关卡号等于配置的目标关卡号才算清关。
        """
        if goal_frame < 0:
            if not goal_x or world_x < goal_x:
                return False, False, current_level, ""
            return True, False, current_level, ""
        if current_level < 0 or target_level < 0:
            return True, False, current_level, "goal reached but no level evidence"
        if current_level == target_level:
            return True, True, current_level, ""
        if frame_id - goal_frame > timeout:
            return True, False, current_level, "goal reached but no level transition"
        return True, False, current_level, ""

    def _say(self, msg: str) -> None:
        """运行期诊断一律走 stderr：stdout 留给 runner 的 JSON（C5）。"""
        if not self.quiet:
            print(msg, file=sys.stderr, flush=True)

    def _confirm_alive(self, k, percep) -> None:
        """返回前的存活确认：跑完当前计划，空按 ALIVE_CONFIRM_FRAMES 帧再看硬事实。

        实测依据：旧版在 one_life=True 之后 208 帧才掉命（
        docs/diagnosis-why-never-perfect.md §1），所以“没跑到确认帧”不许报绿。
        """
        if self.failed or self.life_lost:
            return
        # 旗杆/切关序列里玩家框会正常消失，这两个状态下只认 $075A（A6）。
        box_ok = (not self.goal_reached) and (not self.level_clear)

        def has_player(pkt) -> bool:
            pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
            return pf.player is not None and pf.player.box is not None

        try:
            # 1) 取消未完成的计划：worker 收到空 segments 会把 bits 置 0 并清空队列
            k.plan([], expect_frame_id=None)
            # 2) 空按：ttl 略大于确认帧数，确保全程 bits==0
            k.send(0, ttl=ALIVE_CONFIRM_FRAMES + 4, macro="alive_check")
        except Exception as exc:  # noqa: BLE001 - 确认失败按“未确认”处理
            self.alive_confirmed = False
            if not self.failure:
                self.failure = f"alive check failed: {exc}"
            return
        try:
            scan = self._scan_alive(
                lambda: k.latest_frame(timeout=1.0),
                lives_addr=self.profile.lives_addr,
                start_lives=self.lives_final,
                player_present=(lambda pkt: has_player(pkt)) if box_ok else None,
            )
        except Exception as exc:  # noqa: BLE001 - 含 TimeoutError
            self.alive_confirmed = False
            if not self.failure:
                self.failure = f"alive check failed: {exc}"
            return
        self.alive_confirmed = bool(scan["alive_confirmed"])
        self.lives_final = int(scan["lives_final"])
        if not self.alive_confirmed:
            self.life_lost = True
            self.failed = True
            self.failure = scan["failure"] or "death after stop"

    def run(self, frame_hook=None) -> dict:
        p = self.profile
        scroll_anchor = (
            (p.scroll_x_addr, p.scroll_page_addr)
            if p.scroll_x_addr >= 0 and p.scroll_page_addr >= 0 else None
        )
        percep = OamPerception(
            ground_y=p.ground_y,
            player_start=p.player_start,
            player_min_height=p.player_min_height,
            player_ram_addr=(
                (p.player_x_addr, p.player_y_addr)
                if p.player_x_addr >= 0 and p.player_y_addr >= 0 else None
            ),
            player_size=(p.player_w, p.player_h),
            scroll_addr=scroll_anchor,
        )
        t0 = time.perf_counter()
        k = KernelClient(p.rom, realtime=True, max_frames=0, autostart=False)
        try:
            k.start()
            run_boot(k, p)
            pkt = k.latest_frame()
            self.lives_start = int(pkt.ram[p.lives_addr]) if p.lives_addr >= 0 else -1
            self.lives_final = self.lives_start
            self.start_level = int(pkt.ram[p.level_addr]) if p.level_addr >= 0 else -1
            if p.level_value >= 0 and self.start_level >= 0 and self.start_level != p.level_value:
                self.planning_failed = True
                self.failed = True
                self.failure = (f"unexpected start level {self.start_level} "
                                f"!= expected {p.level_value}")
            self._say(f"solver start lives={self.lives_start} level={self.start_level} "
                      f"goal_x={p.goal_x}")

            processed = 0
            while processed < self.max_frames and not self.failed:
                # 内核可能处于 paused（plan_done 之后）：必须 new_only=False
                pkt = k.latest_frame(timeout=2.0, new_only=False)
                pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
                if frame_hook is not None:
                    frame_hook(pkt, pf)
                if p.lives_addr >= 0:
                    self.lives_final = int(pkt.ram[p.lives_addr])
                    if self.lives_start >= 0 and self.lives_final < self.lives_start:
                        self.life_lost = True
                        self.failed = True
                        self.failure = f"life lost {self.lives_start}->{self.lives_final}"
                        break
                if pf.player is None or pf.player.box is None:
                    self.planning_failed = True
                    self.failed = True
                    self.failure = "player disappeared"
                    break

                wx = pf.player.box.x + pf.scroll_x
                self.final_world_x = wx
                self.max_world_x = max(self.max_world_x, wx)
                lv = int(pkt.ram[p.level_addr]) if p.level_addr >= 0 else -1
                if self.goal_frame < 0:
                    reached, _clear, lv_now, why = self.level_progress(
                        goal_x=p.goal_x,
                        world_x=wx,
                        current_level=lv,
                        target_level=p.target_level,
                        goal_frame=-1,
                        frame_id=pkt.frame_id,
                    )
                    self.transition_level = lv_now
                    if reached:
                        self.goal_reached = True
                        self.goal_frame = pkt.frame_id
                    if why:
                        self.planning_failed = True
                        self.failed = True
                        self.failure = why
                        break
                else:
                    _reached, clear, lv_now, why = self.level_progress(
                        goal_x=p.goal_x,
                        world_x=wx,
                        current_level=lv,
                        target_level=p.target_level,
                        goal_frame=self.goal_frame,
                        frame_id=pkt.frame_id,
                    )
                    self.transition_level = lv_now
                    if clear:
                        self.level_clear = True
                        break
                    if why:
                        self.planning_failed = True
                        self.failed = True
                        self.failure = why
                        break
                if self.goal_reached:
                    # 旗杆/结算/过渡阶段必须退出普通进度搜索。内核在本轮结束时
                    # 已暂停，只能用短计划推进，否则帧号不前进、切关永远看不到。
                    try:
                        k.plan([[self.adv, 30]], pause_at_end=True,
                               timeout=PauseTimeout(30))
                    except (KernelError, TimeoutError) as exc:
                        self.planning_failed = True
                        self.failed = True
                        self.failure = f"plan rejected: {exc}"
                        break
                    processed += 1
                    continue

                if self.stop_world_x > 0 and self.max_world_x >= self.stop_world_x:
                    self.stopped_at_target = True
                    break

                ram_x = _ram_world_x(pkt.ram, p)
                cur_world_x = wx if ram_x is None else ram_x

                # ---- 窗口搜索（内核暂停在快照帧，搜索期间不推进游戏）----
                try:
                    r = k.search(commit=self.block_frames, horizon=self.horizon)
                except (KernelError, TimeoutError, ValueError) as exc:
                    self.planning_failed = True
                    self.failed = True
                    self.failure = f"search failed: {exc}"
                    break
                self.probes += 1
                self.search_rounds += 1
                self.search_expanded += int(r.get("expanded", 0))
                elapsed = float(r.get("elapsed_s", 0.0))
                self._say(f"probe={self.probes} search={self.search_rounds} "
                          f"wx={wx:.0f} cur={cur_world_x:.0f} "
                          f"x_commit={int(r.get('x_commit', -1))} "
                          f"alive={bool(r.get('alive'))} "
                          f"dead={int(r.get('dead_frame', -1))} "
                          f"expanded={int(r.get('expanded', 0))} "
                          f"search_s={elapsed:.2f}")
                if not r.get("alive", False):
                    self.planning_failed = True
                    self.failed = True
                    self.failure = search_failure(cur_world_x,
                                                 int(r.get("dead_frame", -1)))
                    self._dump_failure(pkt, r)
                    break
                segs = r.get("segments") or []
                if not segs:
                    self.planning_failed = True
                    self.failed = True
                    self.failure = "search failed: empty segments"
                    break
                if int(r.get("x_commit", -1)) <= cur_world_x:
                    # 被接受但没有前进：允许（先退后助跑），但要记账
                    self.nonadv_streak += 1
                    self.regress_plans += 1
                    if self.nonadv_streak >= STUCK_PLANS:
                        self.planning_failed = True
                        self.failed = True
                        self.failure = (f"stuck: {STUCK_PLANS} consecutive "
                                        f"non-advancing searches")
                        break
                else:
                    self.nonadv_streak = 0
                # 计划由内核逐帧执行，并在最后一帧原子暂停（C1）
                try:
                    k.plan(segs, expect_frame_id=k.last_search_frame,
                           pause_at_end=True,
                           timeout=PauseTimeout(self.block_frames))
                except (KernelError, TimeoutError) as exc:
                    self.planning_failed = True
                    self.failed = True
                    self.failure = f"plan rejected: {exc}"
                    break
                processed += 1

            self._confirm_alive(k, percep)
            return self._result_stats(processed, time.perf_counter() - t0)
        finally:
            k.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--max-frames", type=int, default=3000)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--block-frames", type=int, default=45)
    ap.add_argument("--stop-world-x", type=int, default=STOP_WORLD_X,
                    help="推进到这个 world x 就停下做存活确认（0 关闭）")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    solver = OneLifeSolver(
        load_profile(args.game),
        max_frames=args.max_frames,
        horizon=args.horizon,
        block_frames=args.block_frames,
        stop_world_x=args.stop_world_x,
        quiet=args.quiet,
    )
    stats = solver.run()
    print("stats", stats)
    return 0 if stats["one_life"] and stats["level_clear"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
