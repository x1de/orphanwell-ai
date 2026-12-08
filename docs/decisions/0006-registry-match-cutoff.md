# 0006. Registry match cutoff and spud-date filter

- Status: accepted (value to re-measure on the U-Net symbols)
- Date: 2026-12-07
- Deciders: Soham

## Context
A map symbol with a DEP well nearby is a well DEP already knows; the rest are
candidates. DEP's coordinates sit some distance from the printed symbol (scan
georeferencing, NAD27 sheets, old surveys), so "nearby" needs a measured distance.
The cutoff sets both the stacker's label (`rank.stack.LABEL_M`) and which detected
sites the ranker keeps.

## Decision
`pipeline/maps/match.py`, outside the test block only:
1. Spud-date filter: a symbol on an edition of year Y matches only wells drilled in or
   before Y (spud date, else permit date; neither known = eligible). Never-drilled
   permits are excluded.
2. Clear matches: symbol and well are each other's nearest within 300 m.
3. Chance pairs: the same symbols moved 0.5-1.5 km at random (20 draws) give the
   distances that pairs reach by chance. Their mean count per 10 m bin is subtracted.
4. Cutoff = the distance holding 95% of the matches above chance, rounded up to 10 m,
   minimum 50 m. Shares matched at 50, 100 and 150 m are reported with it.

Step 3 is a change from the plan's "95% of clear matches". Many symbols have no DEP
well (that is what we look for), and their nearest well makes a flat tail out to
300 m. On the Hough symbols the plain 95% is 260 m, which would call almost every
symbol known. With the tail subtracted the matches sit in 0-50 m.

## Results so far (Hough baseline, Warren, 23 sheets, test block excluded)
- 1,452 symbols, 307 clear matches, cutoff **50 m** (the floor; plain 95% = 260 m).
- Matched at 50 / 100 / 150 m: 8.7% / 14.9% / 19.3% of symbols.
- Clarion check (Strattanville 1968, 114 abandoned-mine polygons on the sheet): 0 of 39
  symbols in or within 100 m of a mine feature, so the reader does not fire on mine
  symbols there. Too few clear matches (14) for a Clarion cutoff.
- Photorevision overprint (purple) adds wells drilled after the base year. The spud
  filter uses the base year, so those symbols can miss their well and show up as
  candidates. Check them in the hand-check.

## Consequences
`maps.match` writes `data/maps/symbols_cutoff.json`; `rank.stack` reads its
`cutoff_m` (50 m if the file is missing), and `rank.ranker` follows. Re-run
`python -m maps.match` after the U-Net run on Colab and update the numbers here.
