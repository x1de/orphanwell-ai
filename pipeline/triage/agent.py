"""Claude triage agent: double-checks the top detected sites before a crew drives out.

    uv run --group claude python -m triage.agent              # top 25 from the API on :8000
    uv run --group claude python -m triage.agent --top 40 --api http://localhost:8000

For each of the top sites it gives Claude the site's facts and two tools: look at the
old map crop and the LiDAR hillshade, and list what is nearby (DEP well records,
buildings, roads, streams, water wells, mine features). Claude returns a Verdict: keep,
or demote with the look-alike it suspects, plus a draft DEP inspection work order.
Verdicts are POSTed to the API, which halves a demoted detection's risk at the next
refit; DEP-listed wells only get the work order. The agent can never delete a site or
raise one, and a field report always overrides it (ADR 0009).

Needs ANTHROPIC_API_KEY (or `ant auth login`), data/raw/, data/maps/sheets.parquet and
data/dem/channels/. eval/triage_val.py scores the same agent on the validation block.
"""

import argparse
import base64
import io
import json
from pathlib import Path
from typing import Literal

import anthropic
import geopandas as gpd
import matplotlib
import requests
from assets import CHANNELS, HILLSHADE_BAND, SHEETS, crop
from common.crs import STORAGE_CRS, local_utm
from pydantic import BaseModel, Field
from shapely.geometry import Point

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
MODEL = "claude-opus-5-5"
MAX_TURNS = 8
VIEWS_M = {"map": 300, "lidar": 150, "lidar_wide": 400}

SYSTEM = """You check sites that a model flagged as possible undocumented orphan oil or
gas wells in Warren County, Pennsylvania, before a state DEP crew drives out. Old wells
here were mostly shallow oil wells drilled 1860-1950 on small leveled pads, often at the
end of a lease road, sometimes with a pump jack, tank or a steel casing stub left.

Look at the evidence with your tools, then decide:
- keep: nothing argues against a well, or the evidence supports one.
- demote: the flagged spot is more likely something else (a house or yard, a road,
  driveway or culvert, a pond or stream bank, a mine feature, a field edge or clearing),
  or a DEP record within about 60 m is probably this same, already documented well
  (DEP coordinates are often 10-75 m off).
Demote only when you can name a concrete reason you saw. A flat pad in the woods with
no other explanation is a keep. You cannot delete sites, and a crew's report always
overrides you, so when unsure, keep. If the site's kind is known_orphan, it is on DEP's
orphan list: keep it and focus on the work order.

Then draft a short inspection work order for the crew: how to get there (nearest road
and direction), what to bring, what to check on site, and any safety note. Use plain
English and only facts from the tools; do not invent landowner names or addresses."""

Lookalike = Literal[
    "none",
    "building_or_yard",
    "road_or_driveway",
    "pond_or_stream_bank",
    "mine_feature",
    "field_or_clearing",
    "documented_well_nearby",
    "other",
]


class WorkOrder(BaseModel):
    access: str = Field(description="How to reach the site: nearest road, direction, distance")
    bring: list[str] = Field(description="Equipment to bring")
    check: list[str] = Field(description="What to look for and measure on site")
    safety: str = Field(description="Safety note, or 'none'")


class Verdict(BaseModel):
    verdict: Literal["keep", "demote"]
    lookalike: Lookalike
    confidence: Literal["low", "medium", "high"]
    reason: str = Field(description="One or two plain-English sentences citing what you saw")
    work_order: WorkOrder


TOOLS = [
    {
        "name": "look",
        "description": "See a picture centred on the site (red ring = flagged spot, about "
        "36 m across on the map, 18 m on 'lidar'). 'map' = oldest USGS 1:24k topo sheet "
        "that covers the site, 300 m square; well symbols are small circles. 'lidar' = 1 m "
        "LiDAR hillshade, 150 m square, shows pads, pits and road cuts. 'lidar_wide' = the "
        "same at 400 m, for roads and context.",
        "input_schema": {
            "type": "object",
            "properties": {"view": {"type": "string", "enum": list(VIEWS_M)}},
            "required": ["view"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "name": "nearby",
        "description": "List mapped features within radius_m of the site, nearest first: DEP "
        "well records (status, spud year), buildings, roads, streams, drinking-water wells, "
        "abandoned-mine features.",
        "input_schema": {
            "type": "object",
            "properties": {"radius_m": {"type": "integer", "enum": [50, 100, 250, 500]}},
            "required": ["radius_m"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]


class Context:
    """The county layers and rasters the tools read, loaded once."""

    def __init__(self, show_dep: bool = True) -> None:
        raw = DATA / "raw"
        self.utm = local_utm(gpd.read_parquet(raw / "county.parquet"))
        read = lambda n: gpd.read_parquet(raw / f"{n}.parquet").to_crs(self.utm)  # noqa: E731
        # In validation runs DEP records are the labels, so the agent must not see them.
        self.dep = read("dep_wells") if show_dep else None
        self.layers = {
            "building": read("buildings"),
            "road": read("roads"),
            "stream": read("streams"),
            "water well": gpd.pd.concat([read("pagwis"), read("pws_wells")]),
            "mine feature": gpd.pd.concat([read("aml_points"), read("aml_polygons")]),
        }
        self.sheets = gpd.read_parquet(SHEETS).to_crs(STORAGE_CRS).sort_values("year")
        self.tiles = sorted(CHANNELS.glob("*.tif"))

    def nearby(self, p: Point, radius_m: int) -> str:
        lines = []
        if self.dep is not None:
            d = self.dep.distance(p)
            for i in d[d <= radius_m].sort_values().index[:10]:
                w = self.dep.loc[i]
                year = str(w.spud_date)[:4] if w.spud_date is not None else "unknown"
                year = "unknown" if year in ("1800", "NaT", "None") else year
                lines.append(f"DEP well record {d[i]:.0f} m away: {w.well_status}, spud {year}")
        for name, g in self.layers.items():
            d = g.distance(p)
            near = d[d <= radius_m]
            if len(near):
                extra = ""
                if name == "road" and "fullname" in g:
                    extra = f" ({g.loc[near.idxmin()].fullname or 'unnamed'})"
                lines.append(f"{len(near)} {name}(s) within {radius_m} m, nearest "
                             f"{near.min():.0f} m{extra}")  # fmt: skip
            elif name in ("road", "building"):
                lines.append(f"no {name} within {radius_m} m (nearest {d.min():.0f} m)")
        return "\n".join(lines) or f"nothing mapped within {radius_m} m"

    def look(self, p4326: Point, view: str) -> str | None:
        """Base64 PNG of the view, or None where there is no sheet or DEM tile."""
        half = VIEWS_M[view] / 2
        img, cmap, title = None, None, ""
        if view == "map":
            for s in self.sheets[self.sheets.contains(p4326)].itertuples():
                img = crop(DATA / s.path, p4326, half, [1, 2, 3])
                if img is not None:
                    title = f"USGS 1:24k, {s.quad} {s.year}"
                    break
        else:
            for t in self.tiles:
                img = crop(t, p4326, half, [HILLSHADE_BAND])
                if img is not None:
                    cmap, title = "gray", f"LiDAR hillshade 1 m, {VIEWS_M[view]} m square"
                    break
        if img is None:
            return None
        fig, ax = plt.subplots(figsize=(5, 5.3))
        ax.imshow(img.squeeze(), cmap=cmap, interpolation="nearest")
        h, w = img.shape[:2]
        ring = 18 / VIEWS_M[view] * w  # 36 m across, the registry-match scale
        ax.add_patch(plt.Circle((w / 2, h / 2), ring, fill=False, color="red", lw=1.5))
        ax.set_title(title, fontsize=9)
        ax.axis("off")
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=110, bbox_inches="tight")
        plt.close(fig)
        return base64.standard_b64encode(buf.getvalue()).decode()


def _run_tool(ctx: Context, name: str, args: dict, p_utm: Point, p4326: Point) -> list | str:
    if name == "nearby":
        return ctx.nearby(p_utm, int(args["radius_m"]))
    png = ctx.look(p4326, args["view"])
    if png is None:
        return f"No {args['view']} picture covers this site."
    return [{"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": png}}]  # fmt: skip


def triage(client: anthropic.Anthropic, ctx: Context, facts: dict, p4326: Point) -> Verdict | None:
    """Investigate one site. None if Claude declines or runs out of turns."""
    p_utm = gpd.GeoSeries([p4326], crs=STORAGE_CRS).to_crs(ctx.utm).iloc[0]
    messages: list = [{"role": "user", "content": "Site facts:\n" + json.dumps(facts, indent=1)}]
    for _ in range(MAX_TURNS):
        r = client.beta.messages.parse(
            model=MODEL,
            max_tokens=16_000,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
            output_format=Verdict,
            output_config={"effort": "medium"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if r.stop_reason == "refusal":
            return None
        messages.append({"role": "assistant", "content": r.content})
        calls = [b for b in r.content if b.type == "tool_use"]
        if not calls:
            return r.parsed_output
        messages.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": c.id,
             "content": _run_tool(ctx, c.name, c.input, p_utm, p4326)}
            for c in calls
        ]})  # fmt: skip
    return None


def site_facts(props: dict) -> dict:
    keys = ["rank", "kind", "probability", "danger", "reasons", "in_mined_area",
            "dist_water_well_m", "dist_building_m", "dist_stream_m"]  # fmt: skip
    return {k: props.get(k) for k in keys}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--api", default="http://localhost:8000")
    ap.add_argument("--top", type=int, default=25)
    args = ap.parse_args()
    fc = requests.get(f"{args.api}/candidates", params={"limit": 10_000}, timeout=60).json()
    sites = fc["features"]
    ctx, client = Context(), anthropic.Anthropic()
    verdicts = []
    for f in sites[: args.top]:
        p = f["properties"]
        v = triage(client, ctx, site_facts(p), Point(f["geometry"]["coordinates"]))
        if v is None:
            print(f"#{p['rank']}: no verdict")
            continue
        print(f"#{p['rank']}: {v.verdict} ({v.lookalike}, {v.confidence}): {v.reason}")
        verdicts.append({"cand_id": p["cand_id"], "model": MODEL, **v.model_dump()})
    r = requests.post(f"{args.api}/triage", json=verdicts, timeout=60)
    r.raise_for_status()
    print(f"{len(verdicts)} verdicts saved; {sum(v['verdict'] == 'demote' for v in verdicts)} "
          "demoted. The API re-ranks now.")  # fmt: skip


if __name__ == "__main__":
    main()
