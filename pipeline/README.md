# pipeline

Downloads public data, trains and runs the detection models, and scores every site.
Python 3.11, managed with [uv](https://docs.astral.sh/uv/).

```bash
cd pipeline
uv sync                  # core dependencies
uv sync --group lidar    # adds PyTorch + segmentation_models_pytorch
uv run pytest            # matcher, leakage and verifier checks
```

Outputs go under `data/` at the repo root (git-ignored): GeoParquet for vectors,
cloud-optimized GeoTIFF for rasters. Each module's docstring lists its exact inputs,
outputs and options.

## Run order

| # | Command | What it does | Where |
|---|---|---|---|
| 1 | `uv run python -m download` | County vector layers (Warren by default; pass a FIPS code for another county) | laptop |
| 2 | `uv run python -m dem` | 1 m LiDAR tiles and the 3 terrain channels | laptop |
| 3 | `uv run python -m blocks` | Locks the held-out test and validation blocks (`blocks.json`, committed) | laptop, once |
| 4 | `uv run python -m maps.topo` | Historic topo sheets, 1947-1992 | laptop |
| 5 | `python -m maps.reader` | LBNL U-Net reads well symbols (`maps/colab.ipynb`) | GPU |
| 6 | `python -m maps.hough` | Hough circle baseline | laptop |
| 7 | `python -m maps.match` | Measures the registry cutoff and sets aside known wells | laptop |
| 8 | `uv run python -m lidar.chips` | Training chips | laptop |
| 9 | `python -m lidar.train`, then `python -m lidar.scan` | Trains the LiDAR U-Net and scans the county (`lidar/colab.ipynb`) | GPU |
| 10 | `uv run python -m rank.stack` | Merges evidence into sites with a calibrated P(well) | laptop |
| 11 | `uv run python -m rank.ranker` | Risk ranking, writes `data/out/candidates.geojson` | laptop |
| 12 | `cd ../api && uv run python -m app.seed ../data/out/candidates.geojson` | Loads the run into PostGIS | laptop |
| 13 | `uv run python -m assets` | Map and LiDAR pictures for each site | laptop |
| 14 | `uv run --group claude python -m triage.agent` | Triage agent checks the top sites (needs `ANTHROPIC_API_KEY`) | laptop |
| 15 | `uv run python -m eval.evaluate` and `eval.maps` | Held-out scores, run once | laptop |

## Rules that protect the results

- Only `eval/` may read test-block labels. Run `split.assert_no_leakage` on the real
  training table before every training run.
- Do metric work in the county's UTM zone from `common.crs.local_utm`. Never hardcode a
  CRS: Pennsylvania spans zones 17N and 18N.
- Run `tests/test_verify.py` (needs torch) before every LiDAR training run.

The full rules are in [AGENTS.md](../AGENTS.md). The method choices are in
[docs/decisions](../docs/decisions/).
