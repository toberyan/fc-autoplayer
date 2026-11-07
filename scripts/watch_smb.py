"""实时观看 SMB：内核 60 Hz + 规则快环 + Laya 慢环 + YOLO 框。

侧栏显示 Laya 实际读到的 state、intent/risk 概率、仲裁后的 policy；画面上画
YOLO 敌人框和 OAM 道具/玩家框。Game Over 自动重开。

    DISPLAY=:0 PYTHONPATH=src .venv/bin/python scripts/watch_smb.py --game supermario
    ... --no-laya     # 只看规则
    ... --no-yolo     # 不看检测框
按 q / Esc 退出。
"""
from __future__ import annotations

import argparse
import textwrap
import time

import cv2
import numpy as np

from fca.config import load_profile
from fca.contracts import Policy
from fca.decide.laya_client import LayaClient
from fca.decide.policy import PolicyStore
from fca.decide.rules import RuleController
from fca.decide.slow_loop import ActionLoop
from fca.encode.state import encode_checked
from fca.kernel.client import KernelClient, run_boot
from fca.perceive.oam import OamPerception
from fca.perceive.structured import to_world_state
from fca.perceive.yolo import YoloDetector

SIDEBAR_W = 430


def _make_percep(p):
    scroll = (
        (p.scroll_x_addr, p.scroll_page_addr)
        if p.scroll_x_addr >= 0 and p.scroll_page_addr >= 0 else None
    )
    return OamPerception(
        ground_y=p.ground_y,
        player_start=p.player_start,
        player_min_height=p.player_min_height,
        player_ram_addr=(
            (p.player_x_addr, p.player_y_addr)
            if p.player_x_addr >= 0 and p.player_y_addr >= 0 else None
        ),
        player_size=(p.player_w, p.player_h),
        scroll_addr=scroll,
    )


def _message(win, text: str, w: int = 1200, h: int = 820) -> None:
    img = np.zeros((h, w, 3), dtype=np.uint8)
    cv2.putText(img, text, (30, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                (230, 230, 230), 2)
    cv2.imshow(win, img)
    cv2.waitKey(1)


def _sidebar(game_h: int, laya_view: dict, policy: Policy, source: str,
             n_entities: int, client: LayaClient | None) -> np.ndarray:
    panel = np.zeros((game_h, SIDEBAR_W, 3), dtype=np.uint8)
    lines: list[tuple[str, tuple[int, int, int]]] = []
    if client is None:
        lines.append(("LAY A: RULES ONLY", (200, 200, 200)))
    else:
        lines.append(("LAY A: ACTION  3 Hz", (200, 255, 200)))
        if not client.loaded:
            lines.append(("model loading...", (255, 200, 120)))
        else:
            ans = laya_view.get("answer")
            if isinstance(ans, Exception):
                lines.append((f"error: {ans}", (255, 120, 120)))
            elif ans is not None:
                lines.append((f"action={ans.action} p={ans.action_p:.3f} "
                              f"c={ans.action_conf:.3f}", (220, 220, 220)))
            lines.append((f"latency={client.last_predict_ms:.0f} ms", (160, 160, 160)))
    lines.append((f"POLICY action={policy.action or '-'} target={policy.target}",
                  (255, 230, 150)))
    lines.append((f"jump={policy.jump_plan} risk={policy.risk} "
                  f"src={policy.source}", (255, 230, 150)))
    lines.append((f"action_p={policy.action_p:.3f} c={policy.action_conf:.3f} "
                  f"review={policy.needs_review}", (255, 230, 150)))
    lines.append((f"PERCEPTION src={source} entities={n_entities}", (180, 220, 255)))
    lines.append(("--- LAYA STATE ---", (160, 160, 160)))
    state = laya_view.get("state", "")
    if not state:
        lines.append(("waiting for first slow-loop state...", (150, 150, 150)))
    else:
        for line in textwrap.wrap(state, width=46):
            lines.append((line, (200, 200, 200)))
    y = 24
    for text, color in lines[:38]:
        cv2.putText(panel, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
        y += 20
    return panel


def _session(p, args, win, snapshot_state: dict, client: LayaClient | None,
             store: PolicyStore, detector: YoloDetector | None,
             laya_view: dict) -> str:
    percep = _make_percep(p)
    controller = RuleController(
        use_wall_jump=p.wall_jump, advance_bits=p.advance_bits or None
    )
    store.set(Policy(target="advance_right", risk="normal"))
    laya_view.clear()
    slow = None
    if client is not None:
        slow = ActionLoop(client, store, on_update=lambda pol, ans, st: laya_view.update(
            policy=pol, answer=ans, state=st, seq=laya_view.get("seq", 0) + 1
        ))
        slow.start()
    k = KernelClient(p.rom, realtime=True, max_frames=0, autostart=False)
    processed = 0
    prev_lives = -1
    last_t = time.perf_counter()
    fps = 0.0
    last_state_frame = -10**9
    actions: list[str] = []
    try:
        k.start()
        run_boot(k, p)
        print("BOOT_DONE", flush=True)
        while args.frames <= 0 or processed < args.frames:
            frame_t0 = time.perf_counter()
            pkt = k.latest_frame(timeout=0.5)
            pf = percep.update(pkt.ram, pkt.screen, pkt.frame_id)
            source = "oam"
            if detector is not None:
                try:
                    yents = [e for e in detector.predict(pkt.screen)
                             if e.kind != "player"]
                    oam_items = [e for e in pf.entities if e.kind == "item"]
                    if oam_items:
                        # YOLO 的 item 类还没训好；红蘑菇可能被标成 enemy，
                        # 与 OAM item 高度重叠时以 item 为准。
                        yents = [
                            e for e in yents
                            if not any(e.box.iou(it.box) > 0.30 for it in oam_items)
                        ]
                    ykinds = {e.kind for e in yents}
                    extras = [e for e in pf.entities
                              if e.kind in ("item", "block")
                              and e.kind not in ykinds]
                    if yents:
                        pf.entities = yents + extras
                        source = "yolo+oam"
                except Exception as exc:  # noqa: BLE001
                    source = f"yolo_error:{type(exc).__name__}"

            policy = store.get()
            controller.policy = policy
            decision = controller.step(pf)
            k.send(decision.command.bits, ttl=decision.command.ttl,
                   macro=decision.reason)
            actions.append(decision.reason)
            actions = actions[-6:]

            lives = int(pkt.ram[p.lives_addr]) if p.lives_addr >= 0 else -1
            if prev_lives < 0:
                prev_lives = lives

            if client is not None and pkt.frame_id - last_state_frame >= 6:
                ws = to_world_state(
                    pf, game=p.name, level=p.level, lives=lives,
                    elapsed_s=pkt.frame_id // 60, goal=p.goal,
                    recent_actions=actions, deaths=0,
                    form="small", player_desc=p.player_desc,
                )
                if ws is not None:
                    try:
                        # 给 Laya 动作问题 3 个目标：敌人/箱子/道具都能进 state。
                        text, _ = encode_checked(ws, style="laya", max_entities=3)
                        assert slow is not None
                        slow.submit(text, pkt.frame_id)
                        laya_view["state"] = text
                    except ValueError:
                        pass
                last_state_frame = pkt.frame_id

            bgr = cv2.cvtColor(pkt.screen, cv2.COLOR_RGB2BGR)
            big = cv2.resize(bgr, (256 * args.scale, 240 * args.scale),
                             interpolation=cv2.INTER_NEAREST)
            if pf.player is not None and pf.player.box is not None:
                b = pf.player.box
                cv2.rectangle(big, (int(b.x * args.scale), int(b.y * args.scale)),
                              (int(b.x2 * args.scale), int(b.y2 * args.scale)),
                              (0, 255, 0), 2)
            for e in pf.entities:
                b = e.box
                color = (0, 0, 255) if e.kind != "item" else (255, 0, 255)
                cv2.rectangle(big, (int(b.x * args.scale), int(b.y * args.scale)),
                              (int(b.x2 * args.scale), int(b.y2 * args.scale)),
                              color, 1)
                cv2.putText(big, e.kind,
                            (int(b.x * args.scale), max(10, int(b.y * args.scale) - 2)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

            now = time.perf_counter()
            if now > last_t:
                fps = 0.9 * fps + 0.1 * (1.0 / (now - last_t))
            last_t = now
            wx = (pf.player.box.x + pf.scroll_x) if pf.player and pf.player.box else -1
            game = cv2.copyMakeBorder(big, 64, 0, 0, 0, cv2.BORDER_CONSTANT,
                                      value=(24, 24, 24))
            cv2.putText(game,
                        f"WORLD x={wx:7.1f}  SCREEN x={pf.player.box.x if pf.player and pf.player.box else -1:5.1f}"
                        f"  LIVES={lives}  FPS={fps:4.1f}",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
            cv2.putText(game,
                        f"ACTION={decision.reason:20s}  PIT={pf.pit_ahead_t}  "
                        f"BEHIND={pf.pit_behind_t}  WALL={pf.wall_ahead_t}  "
                        f"GROUND={pf.ground_ahead_t}",
                        (8, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (180, 220, 255), 1)
            cv2.putText(game, "q / Esc = quit", (8, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (150, 150, 150), 1)
            panel = _sidebar(game.shape[0], laya_view, policy, source,
                             len(pf.entities), client)
            canvas = np.hstack([game, panel])
            cv2.imshow(win, canvas)
            if not snapshot_state["saved"]:
                cv2.imwrite(args.snapshot, canvas)
                snapshot_state["saved"] = True
                print(f"VIEWER_READY snapshot={args.snapshot} frame={pkt.frame_id}",
                      flush=True)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return "quit"
            if lives >= 0 and prev_lives >= 0 and lives < prev_lives:
                print(f"LIFE_LOST {prev_lives}->{lives} at world_x={wx:.0f}", flush=True)
                prev_lives = lives
                store.clear()
            elif lives >= 0 and prev_lives >= 0 and lives > prev_lives:
                prev_lives = lives
            if lives == 0:
                print(f"GAME_OVER at world_x={wx:.0f}", flush=True)
                return "gameover"
            processed += 1
            # 30 Hz 是目标周期，不是“处理完再额外睡 33 ms”。
            # 之前 body 16~22 ms + sleep 33 ms -> 实际 18~24 FPS。
            budget = 1 / 30 - (time.perf_counter() - frame_t0)
            if budget > 0:
                time.sleep(budget)
        return "done"
    finally:
        if slow is not None:
            slow.stop()
        k.close()
        print(f"SESSION_END frames={processed} fps={fps:.1f}", flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default="supermario")
    ap.add_argument("--scale", type=int, default=3)
    ap.add_argument("--frames", type=int, default=0, help="0 = 直到关闭窗口")
    ap.add_argument("--snapshot", default="/tmp/fc_viewer_frame.png")
    ap.add_argument("--no-laya", action="store_true")
    ap.add_argument("--no-yolo", action="store_true")
    ap.add_argument("--yolo-model", default="models/fc_smb11_openvino_model")
    ap.add_argument("--no-restart", action="store_true")
    args = ap.parse_args(argv)

    p = load_profile(args.game)
    win = f"FC Autoplayer - {p.name}"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 256 * args.scale + SIDEBAR_W,
                     240 * args.scale + 64)

    client = None
    if not args.no_laya:
        _message(win, "Loading Laya (808MB, ~7s)...")
        client = LayaClient()
        try:
            t0 = time.perf_counter()
            client.load()
            print(f"LAYA_LOADED {time.perf_counter() - t0:.1f}s device={client.device}",
                  flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"LAYA_LOAD_FAILED {exc}", flush=True)
            client = None

    detector = None
    if not args.no_yolo:
        _message(win, "Loading YOLO OpenVINO...")
        try:
            detector = YoloDetector(args.yolo_model)
            detector.warmup()
            print(f"YOLO_LOADED {detector.info()}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"YOLO_LOAD_FAILED {exc}", flush=True)
            detector = None

    store = PolicyStore()
    laya_view: dict = {}
    snapshot_state = {"saved": False}
    try:
        while True:
            result = _session(p, args, win, snapshot_state, client, store,
                              detector, laya_view)
            if result == "quit":
                break
            if result == "done" and args.no_restart:
                break
            _message(win, "GAME OVER - restarting...", 1200, 820)
            cv2.waitKey(700)
            if args.no_restart:
                break
        return 0
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    raise SystemExit(main())
