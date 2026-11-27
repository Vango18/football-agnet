import pytest

from agent import squad


@pytest.mark.parametrize("formation", list(squad.FORMATIONS))
def test_every_formation_has_11_slots(formation):
    assert len(squad.FORMATIONS[formation]) == 11


@pytest.mark.parametrize("formation", list(squad.FORMATIONS))
def test_full_squad_within_budget(formation):
    result = squad.recommend(formation=formation, budget=500_000)
    assert len(result["picks"]) == 11
    assert result["unfilled"] == []
    assert result["total_cost"] <= 500_000
    assert len({p["name"] for p in result["picks"]}) == 11  # no duplicates


def test_slots_use_compatible_positions():
    result = squad.recommend(formation="4-2-3-1", budget=1_000_000)
    for p in result["picks"]:
        assert p["position"] in squad.eligible_positions(p["slot"])


def test_league_filter():
    result = squad.recommend(formation="4-3-3", budget=500_000, league="Premier League")
    assert len(result["picks"]) == 11
    assert all(p["league"] == "Premier League" for p in result["picks"])


def test_bigger_budget_gives_better_or_equal_team():
    cheap = squad.recommend(budget=150_000)
    rich = squad.recommend(budget=3_000_000)
    assert rich["avg_overall"] >= cheap["avg_overall"]


def test_tiny_budget_leaves_slots_unfilled():
    result = squad.recommend(budget=10_000)
    assert result["unfilled"]
    assert result["total_cost"] <= 10_000


def test_unknown_formation_raises():
    with pytest.raises(ValueError):
        squad.recommend(formation="2-2-6")
