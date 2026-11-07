from fca.config import load_profile
from fca.solver import OneLifeSolver


def _solver() -> OneLifeSolver:
    s = OneLifeSolver(load_profile("supermario"))
    s._candidates()  # 建立 _primary
    return s


def test_choose_filters_lost_and_offscreen():
    s = _solver()
    safe = {"candidate": 0, "x": 100, "y": 176,
            "max_world_x": 1000, "world_x": 1000, "lost_life": False}
    lost = {"candidate": 1, "x": 120, "y": 176,
            "max_world_x": 2000, "world_x": 2000, "lost_life": True}
    offscreen = {"candidate": 2, "x": 239, "y": 252,
                 "max_world_x": 3000, "world_x": 3000, "lost_life": False}

    assert s._choose([lost, offscreen, safe]) is safe
    assert s._choose([lost, offscreen]) is None


def test_progress_beats_primary_preference():
    s = _solver()
    primary = {"candidate": 0, "x": 100, "y": 176,
               "max_world_x": 1560, "world_x": 1560, "lost_life": False}
    better = {"candidate": 99, "x": 120, "y": 176,
              "max_world_x": 2000, "world_x": 2000, "lost_life": False}
    assert s._choose([primary, better]) is better


def test_level_clear_requires_transition_evidence():
    # 只进入终点区域，不算清关
    assert OneLifeSolver.level_progress(
        goal_x=2900, world_x=2899, current_level=0, target_level=1,
        goal_frame=-1, frame_id=0,
    ) == (False, False, 0, "")
    assert OneLifeSolver.level_progress(
        goal_x=2900, world_x=2900, current_level=0, target_level=1,
        goal_frame=-1, frame_id=10,
    ) == (True, False, 0, "")
    # 进入终点区后坐标重置也不能丢锁存
    assert OneLifeSolver.level_progress(
        goal_x=2900, world_x=100, current_level=1, target_level=1,
        goal_frame=0, frame_id=10,
    ) == (True, True, 1, "")
    # 必须是目标关卡，不能只是“编号不同”
    assert OneLifeSolver.level_progress(
        goal_x=2900, world_x=2900, current_level=0, target_level=2,
        goal_frame=0, frame_id=10,
    ) == (True, False, 0, "")
    # 等不到切换必须失败
    assert OneLifeSolver.level_progress(
        goal_x=2900, world_x=2900, current_level=0, target_level=1,
        goal_frame=0, frame_id=400,
    )[3] == "goal reached but no level transition"
    # 没有关卡证据也必须失败
    assert OneLifeSolver.level_progress(
        goal_x=2900, world_x=2900, current_level=-1, target_level=1,
        goal_frame=0, frame_id=10,
    )[3] == "goal reached but no level evidence"
