# Devpost fields (prototype round)

Paste-ready. Word counts are checked by the script at the end. `[...]` marks a number
still open in `facts.md` (#11). Every other number has a source in `facts.md`.

## Problem/opportunity statement (limit 300 words)

Pennsylvania drilled America's first commercial oil well in 1859, and many wells since then were abandoned without a plug or a record. The Department of Environmental Protection (DEP) estimates that 100,000 to 560,000 abandoned oil and gas wells are still unaccounted for, on top of about 27,000 orphan and abandoned wells it already tracks. Unplugged wells can leak methane and brine into the air, drinking water and streams; abandoned wells may produce 4–7% of the state's human-caused methane. In October 2026 DEP plugged its 500th well under the current administration. It had been leaking gas in a residential neighborhood.

Money is no longer the main limit: Pennsylvania has received about $216 million in federal plugging grants. Finding wells is. DEP can only plug a well it can locate, and today it depends on landowner reports, old paper records and slow field surveys. A plug costs about $92,000 and a field check takes a crew day, yet no list ranks suspected wells by how likely they are to be real and how much harm they would do.

The evidence still exists. USGS topographic maps from 1947 to 1992 mark each well with a small circle, and 1 m LiDAR shows the flat pads that drilling left under the forest. No one can read thousands of map sheets and a whole county of terrain by hand.

OrphanWell AI reads both with deep learning, sets aside sites that DEP already has on record, and ranks every candidate and known orphan well by risk: the chance it is a well times the danger to nearby water wells, homes and streams if it leaks. An AI agent double-checks top sites and drafts work orders, and each field result refits the ranking within seconds.

## MVP use case (limit 300 words)

A DEP planner in the Northwest Regional Office (an example user) has $1 million and a few field crews for Warren County, an old oil county. Today she starts from landowner calls.

With OrphanWell she opens the ranked list: suspected undocumented wells and known orphan wells, each with a risk score, a next step and an expected cost. She opens site #1. Six figures show the chance it is a well, the danger if it leaks, the risk, and the distance to the nearest water well, building and stream. She sees why it is there, the old map symbol and the LiDAR terrain, and the AI agent's check: "looks like a well", or "may be a pond bank", with a draft work order.

On the Budget plan tab she enters $1 million. OrphanWell picks the sites that remove the most risk per dollar and compares that with spending straight down the list ([...]% vs [...]% of county risk). On the Crew day tab she gets the stops in driving order with their work orders, and prints them for the contractor.

In the field, the crew taps Found, Leaking, No well or Inaccessible. Within seconds the ranking refits, and a banner says in plain English what changed and which sites moved. A leaking well jumps to "plug now". Confirmed wells go to DEP's plugging contracts, and every result makes the next county's list better.

The benefits: crews go where hidden wells are most likely and most dangerous, not where the last phone call came from. Every score explains itself in one line, which helps in grant reports. The method uses public data only, so it scales to every county and to other states with historic maps. OrphanWell is for DEP and its contractors only; it is not a public map.

## Data availability (limit 300 words)

All prototype data is public and free.

1. USGS Historical Topographic Map Collection: scanned, georeferenced 1:24,000 sheets. We use the 1947–1992 editions, when USGS drew wells with one consistent symbol.
2. Lawrence Berkeley National Laboratory's trained map-reading U-Net and code, released into the public domain on NETL's Energy Data eXchange.
3. USGS 3DEP 1 m LiDAR elevation models, which cover Warren County.
4. PA DEP oil and gas well locations, including DEP's Orphan and Abandoned lists: our known-well list and our training labels.
5. DCNR's Pennsylvania Groundwater Information System (PaGWIS) water wells, and DEP public water supply wells and intakes.
6. FEMA USA Structures building footprints, USGS National Hydrography Dataset streams and Census roads.
7. DCNR's Abandoned Mine Land inventory, to flag look-alikes from coal mining.

Labels and honest testing: a site counts as a real well if a drilled DEP well lies within the measured match distance (50 m). We split the county into spatial train, validation and test blocks, so the model is never scored on ground it learned from. This label is conservative: a real undocumented well counts as a miss.

Privacy: we keep only the fields we need, drop every address, owner and operator name on download, and never publish candidate locations.

The prototype covers one county, Warren. The MVP needs the same public layers for more counties, a few hundred hand-checked map tiles if fine-tuning helps, field results from DEP or a plugging contractor to retrain on, and, if DEP shares them, its internal suspected-well reports and contract-level plugging costs.

## Technology (limit 350 words)

Map reader: LBNL's U-Net (TensorFlow) segments well symbols on 256-pixel map tiles with a 25-pixel overlap, so a symbol on a tile edge is found once. We compare it with two baselines: an OpenCV Hough circle detector (no learning) and Claude vision on the same tiles. Symbols within the measured cutoff of a DEP-registered well are set aside as already known.

LiDAR detector, in two stages: a training-free filter finds flat 4 m pads inside sloped rings, and two verifiers rescore each candidate (a ResNet-34 encoder with a linear head, PyTorch and segmentation_models_pytorch, seeing 64 m and 128 m around the spot). On held-out land, it finds 43% of modern DEP-listed wells within 30 m (54% with two guesses per well), up from 33% and 38% for our first model.

Fusion and ranking: a logistic stacker merges map and LiDAR evidence into one calibrated chance that a site is a well (Brier score [...]). Risk = chance × (0.1 + 0.9 × danger), where danger weights distance to water wells, buildings and streams 4:3:2, the receptors DEP already uses to prioritize orphan wells. Each site gets a next step and an expected cost; a budget planner picks the sites that remove the most risk per dollar, and a crew-day router orders the stops.

Triage agent: Claude (claude-opus-5-5) looks at each top site's map crop and LiDAR views and at nearby records, then keeps or demotes it with a cited reason and drafts a work order. The guardrails live in code, not the prompt: the agent can only halve a site's risk, never remove it, and a field result always overrides it.

Feedback loop: each field press starts a refit about 5 seconds later (FastAPI background task, one at a time), and a nightly job fine-tunes the LiDAR model.

Stack: Python 3.11 with GeoPandas and rasterio; FastAPI, SQLAlchemy and PostGIS; React, TypeScript and MapLibre; Docker Compose; GPU training on Google Colab.

MVP: sign-in for DEP and contractors, more counties, active learning from field results, and export to NETL's PRIMO plugging optimizer.

## Word counts

Run from the repo root: each section's text, without its heading, against its limit.

```
python3 -c "import re;t=open('docs/submission/devpost-fields.md').read();[print(h.split('(')[0].strip(), len(b.split()), 'of', l) for h,l,b in re.findall(r'## (.+?\(limit (\d+) words\))\n(.*?)(?=\n## )', t, re.S)]"
```
