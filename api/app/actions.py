"""What a crew should do next at each site, and what it is expected to cost (ADR 0008).

The action follows from the latest field report, else from what we know about the site:
a DEP-listed orphan well is real and located, so it is tested or plugged; a detection is
checked first, cheaply by drone if it is uncertain, on foot if it is likely."""

from typing import Literal

Action = Literal[
    "plug_urgent", "methane_test", "plug", "ground_visit", "drone_check", "landowner", "none"
]

# Plugging one shallow western-PA oil well (ADR 0008 has the sources):
PLUG_USD = 92_000  # DEP contract OOGM FS22-14, Venango Co.: $1,756,185 / 19 wells
PLUG_LOW_USD = 22_000  # 2025 MERP grants to small pluggers: $7.24M / 329 wells
PLUG_HIGH_USD = 110_000  # first IIJA grant: $25M / 227 wells
# Checks: planning assumptions, not sourced. They are ~1% of a plug, so the plan barely
# moves if they are off by 2x. Replace with DEP's own numbers when we have them.
CHECK_USD: dict[Action, int] = {
    "drone_check": 1_000,  # share of a drone magnetometer flight over a site cluster
    "ground_visit": 800,  # two people, half a day, magnetometer + methane meter
    "methane_test": 1_500,  # wellhead and nearby water-well methane screening
    "landowner": 300,  # letters and calls for access
}
LIKELY = 0.7  # P(well) at which walking in beats flying a drone first
HIGH_DANGER = 0.5

LABELS: dict[Action, str] = {
    "plug_urgent": "Plug now: leak reported",
    "methane_test": "Test for methane, then plug",
    "plug": "Add to the next plugging contract",
    "ground_visit": "Ground visit with magnetometer and methane meter",
    "drone_check": "Drone magnetometer check first",
    "landowner": "Ask the landowner for access",
    "none": "No action: no well found",
}


def recommend(
    kind: str,
    probability: float,
    danger: float | None,
    outcome: str | None,
    mined: bool,
    doubted: bool = False,
) -> Action:
    if outcome == "leaking":
        return "plug_urgent"
    if outcome == "confirmed":
        return "methane_test" if (danger or 0) >= HIGH_DANGER else "plug"
    if outcome == "no_well":
        return "none"
    if outcome == "inaccessible":
        return "landowner"
    if kind == "known_orphan":
        return "methane_test" if (danger or 0) >= HIGH_DANGER else "plug"
    # Fly first where a magnetometer can settle it cheaply: mine features also read as
    # steel, and the triage agent may have seen a look-alike.
    if probability >= LIKELY and not mined and not doubted:
        return "ground_visit"
    return "drone_check"


def expected_cost(action: str, probability: float) -> float:
    """Check cost, plus a plug if the site turns out to be a well."""
    if action == "none":
        return 0.0
    if action in ("plug_urgent", "plug"):
        return float(PLUG_USD)
    return CHECK_USD[action] + probability * PLUG_USD  # type: ignore[index]
