"""一命求解器：用内核快照前瞻搜索跳跃时机。

不是规则控制器：每个决策点用 `probe` 在快照上试一组候选动作，只接受
“不掉命且 world x 最大”的计划，然后按计划执行。代价是 probe 时内核暂停，
不适合 30 Hz 实时，但用于“自动一命通关”的离线/慢速运行。

    python -m fca.solver --game supermario --max-frames 3000
"""
from __future__ import annotations

import argparse
import time
from collections import deque

from fca.act.buttons import Button, pack
from fca.config import load_profile
from fca.kernel.client import KernelClient, run_boot
from fca.perceive.oam import OamPerception


class OneLifeSolver:
    def __init__(
        self,
        profile,
        *,
        max_frames: int = 3000,
        horizon: int = 150,
        block_frames: int = 45,
        quiet: bool = False,
    ) -> None:
        self.profile = profile
        self.max_frames = int(max_frames)
        self.horizon = int(horizon)
        self.block_frames = max(10, int(block_frames))
        self.quiet = quiet
        self.adv = profile.advance_bits or pack(Button.RIGHT)
        self.jump = pack(Button.A) | self.adv
        self.left = pack(Button.LEFT)
        self.plan_until = -1
        self.probes = 0
        self.max_world_x = 0.0
        self.final_world_x = 0.0
        self.lives_start = -1
        self.lives_final = -1
        self.level_clear = False
        self.failed = False
        self.failure = ""

    def _candidates(self) -> list[list[list[int]]]:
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

    def _choose(self, results: list[dict]) -> dict:
        def key(r: dict) -> tuple:
            lost = bool(r.get("lost_life", False))
            x, y = int(r.get("x", 0)), int(r.get("y", 0))
            dead = (x == 0 and y == 0) or y > 244 or y < 0
            short = int(r.get("candidate", -1)) in self._primary
            return (0 if not lost else 1, 0 if not dead else 1,
                    0 if short else 1,
                    int(r.get("max_world_x", -1)), int(r.get("world_x", -1)))

        return max(results, key=key)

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
            if not self.quiet:
                print(f"solver start lives={self.lives_start} goal_x={p.goal_x}")

            processed = 0
            while processed < self.max_frames:
                pkt = k.latest_frame(timeout=0.5)
                pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
                if frame_hook is not None:
                    frame_hook(pkt, pf)
                if p.lives_addr >= 0:
                    self.lives_final = int(pkt.ram[p.lives_addr])
                    if self.lives_start >= 0 and self.lives_final < self.lives_start:
                        self.failed = True
                        self.failure = f"life lost {self.lives_start}->{self.lives_final}"
                        break
                if pf.player is None or pf.player.box is None:
                    self.failed = True
                    self.failure = "player disappeared"
                    break

                wx = pf.player.box.x + pf.scroll_x
                self.final_world_x = wx
                self.max_world_x = max(self.max_world_x, wx)
                if p.goal_x and wx >= p.goal_x:
                    self.level_clear = True
                    break

                # 计划由内核逐帧执行；这里只等待并监控生命。
                if pkt.frame_id < self.plan_until:
                    processed += 1
                    time.sleep(1 / 30)
                    continue

                # 计划结束：做一次前瞻搜索
                try:
                    results = k.probe(
                        self._candidates(),
                        x_addr=p.player_x_addr,
                        y_addr=p.player_y_addr,
                        scroll_x_addr=p.scroll_x_addr,
                        scroll_page_addr=p.scroll_page_addr,
                        lives_addr=p.lives_addr,
                        horizon=self.horizon,
                        timeout=12.0,
                    )
                except Exception as exc:  # noqa: BLE001
                    self.failed = True
                    self.failure = f"probe failed: {exc}"
                    break
                self.probes += 1
                best = self._choose(results)
                if not self.quiet:
                    print(f"probe={self.probes} wx={wx:.0f} best={best}")
                if best.get("lost_life", False) or (
                    int(best.get("x", 0)) == 0 and int(best.get("y", 0)) == 0
                ):
                    self.failed = True
                    self.failure = f"no safe plan at wx={wx:.0f}: {best}"
                    if not self.quiet:
                        for r in results:
                            print(f"  cand={r.get('candidate')} x={r.get('x')} y={r.get('y')} "
                                  f"wx={r.get('world_x')} max={r.get('max_world_x')} "
                                  f"lives={r.get('lives')} lost={r.get('lost_life')} "
                                  f"done={r.get('done')}")
                        try:
                            import cv2
                            cv2.imwrite("/tmp/fc_solver_fail.png",
                                        cv2.cvtColor(pkt.screen, cv2.COLOR_RGB2BGR))
                            print("saved /tmp/fc_solver_fail.png")
                        except Exception:
                            pass
                    break

                segments = self._truncate(
                    self._candidates()[int(best["candidate"])]
                )
                k.plan(segments)
                self.plan_until = pkt.frame_id + sum(int(f) for _, f in segments)

                processed += 1
                time.sleep(1 / 30)

            return {
                "processed": processed,
                "probes": self.probes,
                "max_world_x": round(self.max_world_x, 1),
                "final_world_x": round(self.final_world_x, 1),
                "lives_start": self.lives_start,
                "lives_final": self.lives_final,
                "one_life": not self.failed,
                "level_clear": self.level_clear,
                "failure": self.failure,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        finally:
            k.close()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--max-frames", type=int, default=3000)
    ap.add_argument("--horizon", type=int, default=150)
    ap.add_argument("--block-frames", type=int, default=45)
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    solver = OneLifeSolver(
        load_profile(args.game),
        max_frames=args.max_frames,
        horizon=args.horizon,
        block_frames=args.block_frames,
        quiet=args.quiet,
    )
    stats = solver.run()
    print("stats", stats)
    return 0 if stats["one_life"] and stats["level_clear"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
