# 5-minute video: script and recording checklist

Limit: 5:00. The rubric scores innovation, impact, UX and accessibility, ethics, and
feasibility equally, and the video must show the prototype working. The voice-over is
about 400 words (about 3 minutes at a calm pace), so the demo has room for pauses while
the screen changes. Rishi's production script (PR #69 comment) is the fuller version of this one. Numbers come from `facts.md`; `[...]`
is still open (#11).

## Script

| Time | On screen | Voice-over | Rubric |
|---|---|---|---|
| 0:00–0:30 | DEP photo of the 500th plugged well; then the text "100,000–560,000 wells unaccounted for" | "In October, Pennsylvania plugged a well that was leaking gas into a neighborhood. It was the 500th well plugged under this administration. DEP estimates that 100,000 to 560,000 more abandoned wells are still unaccounted for. They can leak methane into the air and into drinking water." | Impact |
| 0:30–1:00 | Text: "$216M in federal grants · ~$92,000 per plug · 1 crew day per check" | "Money is no longer the main problem. Pennsylvania has about 216 million dollars in federal plugging grants. The problem is finding the wells. A plug costs about 92 thousand dollars, and every check takes a crew day, so a wasted trip is expensive." | Problem |
| 1:00–1:30 | **Real footage (done: `oilfield_1080p.mp4`):** one real place near Youngsville, slow zoom. The 1969 USGS map with our U-Net's 51 detections, then 1 m LiDAR, then today's aerial photo. At the end, white rings = DEP has a well on record within 50 m, red = no record. | "Here is a real place near Youngsville, in Warren County. In 1969 the map called it an oil field, and our AI finds 51 well symbols on it. LiDAR still shows the old pads under the trees. From the air today, you see woods, fields and homes. And 29 of those 51 wells have no DEP well on record nearby." | Problem, innovation |
| 1:30–2:00 | Pipeline diagram: maps + LiDAR → AI readers → set aside known wells → risk ranking → agent check → field results → refit | "OrphanWell AI reads both with deep learning, sets aside the wells DEP already knows, and ranks every site by risk: the chance it is a well, times the danger to nearby water wells, homes and streams if it leaks." | Technical merit |
| 2:00–3:10 | **Live demo, Ranked sites:** headline and key numbers; click site #1; the figures grid; "Why it is here"; the map crop and LiDAR picture; the agent check and draft work order | "This is Warren County. Each site has a risk score, a next step and an expected cost. Site one: a [...] percent chance it is a well, [...] meters from a drinking-water well. Here is why it is on the list: the old map symbol and the LiDAR pad. Our AI agent checked it too, and drafted the work order for the crew." | Demo, UX |
| 3:10–3:40 | **Live demo, Budget plan:** type $1,000,000; the plan totals; the baseline line | "With one million dollars, OrphanWell picks the sites that remove the most risk per dollar: [...] percent of the county's risk, against [...] percent if you just go down the list." | Demo, impact |
| 3:40–4:05 | **Live demo, Crew day:** stops in driving order; "Print work orders". Then site #3: tap **Leaking**; the What changed banner appears | "The crew gets its stops in driving order, with a work order for each. In the field, they tap what they found. Watch: we report a leak, and within seconds the ranking refits and tells us what changed." | Demo, feasibility |
| 4:05–4:30 | Results card: modern wells found within 30 m, 43% (2 guesses: 54%) vs first model 33% (38%); map reader 18.5% vs Hough 11.9%; blind aerial check: 12 of 22 top "misses" show a well pad | "Does it work? On land the model never saw, it finds 43 percent of the modern wells DEP has on file, and 54 percent with two guesses, up from 33 and 38 percent with our first model. And in a blind check of aerial photos, more than half of the top sites we count as misses showed a well pad. So these numbers are conservative." | Innovation, feasibility |
| 4:30–4:45 | Text: "DEP and contractors only · no addresses or owner names · the agent can only lower a score · field results always win" | "We built it to be safe. It is not a public map. We store no addresses or owner names. The agent can only lower a site's score, never remove it, and a crew's result always wins." | Ethics |
| 4:45–5:00 | Statewide map of USGS map sheets; text: "Next: every county · field results from DEP · PRIMO export" | "Next, every county in Pennsylvania, then other states with old maps. We are OrphanWell AI: finding the wells, so they can be plugged." | Feasibility, impact |

## Before recording

- [ ] Real Warren run loaded, not the 8-site test fixture: `docker compose up --build`, then load the real `sites` and scores (Rishi's run). The fixture works only as a fallback.
- [ ] Triage verdicts loaded for the top sites (`ANTHROPIC_API_KEY` set where the agent runs), so the agent check shows on site #1.
- [ ] Map tiles load (the base map needs internet). Check Satellite once.
- [ ] Browser window at 1920×1080, zoom 100%, no bookmarks bar, no other tabs. Light mode for the video; one short cut to dark mode is optional.
- [ ] Fill every `[...]` in this script from `facts.md`, and use the same numbers on screen and in the voice-over.
- [ ] Pick the site for the Leaking step ahead of time, and do a dry run: it changes the ranking. Reload the data before the real take.

## Recording

- Record the demo (2:00–4:05) as one screen recording, then cut it to time. Record the voice-over separately, in a quiet room, with the script on screen.
- Images for 0:00–1:30: the DEP photo needs its credit (Commonwealth Media Services), and the map and LiDAR images are public USGS data. Credit them in the video description.
- Add captions (the rubric scores accessibility).
- Show the finished video to 2 people who do not know the project, and fix the part that confuses them.
- Export as 1080p MP4, check the length is 5:00 or less, and upload by noon Friday (deadline 5 p.m. ET).
