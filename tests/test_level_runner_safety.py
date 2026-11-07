from fca.config import load_profile
from fca.levels import LevelRunner, load_levels


def test_unconfigured_level_is_rejected():
    profile = load_profile("supermario")
    level = [lv for lv in load_levels("supermario") if lv.id == "1-2"][0]
    assert level.goal_x is None

    results = LevelRunner(profile, [level], one_life=True).run()
    assert len(results) == 1
    assert not results[0].cleared
    assert results[0].planning_failed
    assert "goal_x" in results[0].failure
