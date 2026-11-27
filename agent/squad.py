"""EA Sports FC squad recommender built with pandas (no AI needed here!).

Lesson 7: not every step of an agent needs an LLM. Deterministic Python code is
cheaper, faster and easier to test. The LLM is only used afterwards to *explain*
the squad in natural language.
"""
from pathlib import Path
from typing import Optional

import pandas as pd

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "fc_players.csv"

# Each formation is a list of 11 position slots.
FORMATIONS: dict[str, list[str]] = {
    "4-3-3":   ["GK", "LB", "CB", "CB", "RB", "CM", "CM", "CM", "LW", "ST", "RW"],
    "4-4-2":   ["GK", "LB", "CB", "CB", "RB", "LM", "CM", "CM", "RM", "ST", "ST"],
    "4-2-3-1": ["GK", "LB", "CB", "CB", "RB", "CDM", "CDM", "LW", "CAM", "RW", "ST"],
    "3-5-2":   ["GK", "CB", "CB", "CB", "LM", "CDM", "CM", "CM", "RM", "ST", "ST"],
}

# If no exact match is found, these positions are acceptable substitutes.
COMPATIBLE: dict[str, list[str]] = {
    "GK": [],
    "CB": [],
    "LB": [],
    "RB": [],
    "CDM": ["CM"],
    "CM": ["CDM", "CAM"],
    "CAM": ["CM"],
    "LM": ["LW"],
    "LW": ["LM"],
    "RM": ["RW"],
    "RW": ["RM"],
    "ST": [],
}

STATS = ["pace", "shooting", "passing", "dribbling", "defending", "physical"]


def load_players(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the sample player CSV (lines starting with # are comments)."""
    return pd.read_csv(path, comment="#")


def eligible_positions(slot: str) -> list[str]:
    return [slot] + COMPATIBLE.get(slot, [])


def _apply_filters(df: pd.DataFrame, league=None, nation=None, club=None) -> pd.DataFrame:
    """Case-insensitive 'contains' filters, so 'premier' matches 'Premier League'."""
    for column, value in (("league", league), ("nation", nation), ("club", club)):
        if value:
            df = df[df[column].str.contains(value, case=False, na=False, regex=False)]
    return df


def recommend(
    formation: str = "4-3-3",
    budget: int = 500_000,
    league: Optional[str] = None,
    nation: Optional[str] = None,
    club: Optional[str] = None,
    priority_stat: Optional[str] = None,
    players: Optional[pd.DataFrame] = None,
) -> dict:
    """Pick the best affordable XI for a formation.

    Greedy algorithm:
      1. Go through the slots one by one.
      2. For each slot, try players from best to worst.
      3. Take the first one that still leaves enough coins to fill every
         remaining slot with the cheapest available players.
    """
    if formation not in FORMATIONS:
        raise ValueError(f"Unknown formation '{formation}'. Choose from: {', '.join(FORMATIONS)}")
    if priority_stat and priority_stat not in STATS:
        priority_stat = None

    df = load_players() if players is None else players.copy()
    pool = _apply_filters(df, league, nation, club)

    slots = FORMATIONS[formation]
    picks: list[dict] = []
    unfilled: list[str] = []
    used: set[str] = set()
    remaining = int(budget)

    def min_cost_to_fill(rest: list[str], taken: set[str]) -> int:
        """Cheapest way to fill the remaining slots with different players."""
        taken = set(taken)
        cost = 0
        for s in rest:
            options = pool[pool["position"].isin(eligible_positions(s)) & ~pool["name"].isin(taken)]
            if options.empty:
                continue  # this slot can't be filled anyway
            cheapest = options.loc[options["price"].idxmin()]
            taken.add(cheapest["name"])
            cost += int(cheapest["price"])
        return cost

    for i, slot in enumerate(slots):
        rest = slots[i + 1:]
        options = pool[pool["position"].isin(eligible_positions(slot)) & ~pool["name"].isin(used)].copy()
        # Best first: highest overall, natural position before substitutes, then the favoured stat.
        options["exact"] = options["position"] == slot
        sort_cols = ["overall", "exact"] + ([priority_stat] if priority_stat else [])
        options = options.sort_values(sort_cols, ascending=False)

        chosen = None
        for _, candidate in options.iterrows():
            price = int(candidate["price"])
            # Only buy this player if we can still afford the rest of the team afterwards.
            if price + min_cost_to_fill(rest, used | {candidate["name"]}) <= remaining:
                chosen = candidate
                break

        if chosen is None:
            unfilled.append(slot)
            continue

        player = chosen.drop(labels="exact").to_dict()
        player["slot"] = slot
        picks.append(player)
        used.add(player["name"])
        remaining -= int(player["price"])

    total_cost = sum(int(p["price"]) for p in picks)
    avg = round(sum(p["overall"] for p in picks) / len(picks), 1) if picks else 0.0

    return {
        "formation": formation,
        "budget": int(budget),
        "filters": {"league": league, "nation": nation, "club": club, "priority_stat": priority_stat},
        "picks": picks,
        "total_cost": total_cost,
        "remaining_budget": int(budget) - total_cost,
        "avg_overall": avg,
        "unfilled": unfilled,
    }


def squad_to_markdown(result: dict) -> str:
    """Render the picked squad as a Markdown table."""
    header = "| Slot | Player | Club | Pos | OVR | PAC | SHO | PAS | DRI | DEF | PHY | Price |\n"
    header += "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    rows = "".join(
        f"| {p['slot']} | {p['name']} | {p['club']} | {p['position']} | {p['overall']} | "
        f"{p['pace']} | {p['shooting']} | {p['passing']} | {p['dribbling']} | "
        f"{p['defending']} | {p['physical']} | {int(p['price']):,} |\n"
        for p in result["picks"]
    )
    return header + rows
