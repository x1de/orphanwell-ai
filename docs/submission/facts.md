# Fact sheet for the prototype submission

Every number in `devpost-fields.md` and `video-script.md` comes from this page. Change a
number here first, then in the texts. Checked on Dec 10, 2026.

## The problem

| Claim | Value | Source |
|---|---|---|
| Wells unaccounted for in state records | 100,000 to 560,000 | PA DEP, "Status of DEP's Orphan and Abandoned Well Plugging Initiatives", Climate Change Advisory Committee, Apr 22, 2025 ([PDF](https://files.dep.state.pa.us/energy/office%20of%20energy%20and%20technology/oetdportalfiles/Climate%20Change%20Advisory%20Committee/2025/04-22/CCAC_Status%20of%20DEP%E2%80%99s%20Orphan%20and%20Abandoned%20Well%20Plugging%20Initiatives%20in%20PA.pdf)); same range in the [DEP 2017 Oil and Gas Annual Report](https://gis.dep.pa.gov/2017oilandgasannualreport) |
| Orphan and abandoned wells DEP already tracks | about 27,000 | Same CCAC deck; DEP news release on the 500th well, Oct 21, 2026 ("more than 27,000") |
| Share of PA's human-caused methane from abandoned wells | **4–7%** (one value everywhere, as Rishi approved) | Kang et al., PNAS 2014, ["Direct measurements of methane emissions from abandoned oil and gas wells in Pennsylvania"](https://www.pnas.org/doi/10.1073/pnas.1408315111). The 2016 follow-up gives 5–8%; we use 2014's 4–7%. |
| 500th well plugged under the current administration | Oct 21, 2026, Somerset Township, Washington County; it had been leaking gas in a residential neighborhood | [DEP news release](https://www.pa.gov/agencies/dep/newsroom/2026-10-21-shapiro-administration-celebrates-500th-orphan-and-abandoned-well-plugged); the leak detail is from the governor's office, as reported by [MyChesCo](https://www.mychesco.com/a/news/pennsylvania/pennsylvania-plugs-500th-abandoned-well-as-cleanup-expands/) |
| Federal plugging money received | about $216M: $25M initial grant (Oct 2022) + $76.4M Phase 1 formula (Sep 2024) + $114.6M Phase 2 formula (Mar 2026) | [DEP IIJA page](https://www.pa.gov/agencies/dep/programs-and-services/oil-and-gas/legacy-wells/infrastructure-investment-and-jobs-act-iija); [DEP 400th-well release, Jun 10, 2026](https://www.pa.gov/agencies/dep/newsroom/2026-06-10-plugging-more-wells-shapiro-administration-marks-400th-orphan-and-abandoned-well-plugged); ADR 0009 |
| Formula grant eligibility | $305.6M total; $191M of it received | ADR 0009 (DEP IIJA page) |
| Cost to plug one shallow western-PA well | about $92,000 (range $22,000–$110,000) | ADR 0009: DEP contract OOGM FS22-14, Venango Co., $1,756,185 for 19 wells |
| Approved by Rishi (PR #69 comment), not re-checked here | 27,000+ known orphan wells, up to 300,000 more may be undocumented (PA DEP 2026; Boutot et al. 2026) · US: 130,122 documented orphan wells, up from 117,672 in 2022 (DOI 2026) · 4.6M Americans live within 1 km of one, and **22% of PA's abandoned wells are within 100 m of a building** (RFF 2026) · national average plug cost about $67k (RFF 2026) · DEP plugged 500 wells in four years, more than the previous 12 years combined · at about 150–300 plugs a year, the known wells alone would take over a century (our calculation) | Rishi's list. Do not use "IOGCC estimates 800k US wells". |

## The data

| Layer | Source (as `pipeline/download.py`, `dem.py`, `maps/topo.py` fetch it) |
|---|---|
| Historic topo maps | USGS Historical Topographic Map Collection, 1:24,000 sheets from 1947–1992 (one consistent well symbol), via The National Map API |
| Map-reading model | LBNL U-Net and code (Ciulla et al., ES&T 2024), public domain on NETL EDX |
| LiDAR | USGS 3DEP 1 m DEMs, via The National Map API |
| Known wells, orphan and abandoned lists | PA DEP Oil and Gas well FeatureServer (names and operators dropped) |
| Water wells | DCNR PaGWIS (addresses dropped on download) |
| Public water supply wells and intakes | DEP eMapPA |
| Buildings | FEMA USA Structures |
| Streams | USGS NHD flowlines |
| Abandoned mine features | DCNR Abandoned Mine Land points |
| Roads | Census TIGER 2024 |

## Our results so far

| Result | Value | Where it comes from |
|---|---|---|
| LiDAR two-stage detector, whole-tile validation, 30 m | finds **43%** of modern DEP-listed wells with 1 guess per well, **54%** with 2 guesses (first model 33% / 38%); pre-1980 wells **11%** (first model 8%) | Rishi's whole-tile scorecard, Dec 9 (PR #69 comment). Do **not** use "54% precision@100": that came from the chip test, which inflates scores; on whole tiles the verifier scored about 30%. |
| Blind aerial check (AI-judged, small sample) | 12 of 22 top unmatched sites show a well pad; 0 of 36 random spots | Rishi, PR #69 comment |
| Hough map baseline, test block, 50 m cutoff | 845 symbols, map recall 0.119, matched share 0.263, median location error 37.8 m | PR #41 |
| LBNL U-Net map reader, test block, 50 m cutoff | 1,336 symbols, map recall **0.185**, matched share 0.297, median location error **27.5 m** (Hough on the same run: 0.119, 0.263, 37.8 m) | `eval.maps`, county run of Dec 10 (PR #70) |
| County-wide map run, all of Warren | U-Net 8,540 symbols on 21 sheets (26 min on a laptop-class CPU); Hough 2,297 on 22 sheets | PR #70 |
| One real oil field near Youngsville (video shot 04) | 51 U-Net symbols on the 1969 sheet in a 2.4 × 1.35 km frame; **29 of 51 have no DEP well on record within 50 m**; 7 of the other 22 are on DEP's Abandoned List | DEP well layer of Dec 10, nearest well to each symbol; frame centred at UTM 17N 640692 E, 4633829 N |

## Open numbers (#11, Rishi)

The texts mark each of these as `[...]`. Fill them here first.

- [x] U-Net map reader on the test block (done Dec 10, table above)
- [ ] Claude vision baseline on the same test block (`eval.maps` with the vision run)
- [ ] Hand-check precision of map detections (#17, 200 crops)
- [x] LiDAR numbers: whole-tile validation, approved by Rishi (table above)
- [ ] Stacker reliability: Brier score (`rank.stack`)
- [ ] Triage agent on the validation block: precision before and after, real wells wrongly demoted (`eval.triage_val`)
- [ ] Warren County totals from the real run: candidates, known orphans, "plug now" sites
- [ ] Budget plan at $1M on the real run: sites, expected wells plugged, share of county risk, and the straight-down-the-list baseline
