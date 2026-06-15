# BRANCH C — Loss Forensics: how our ladder bots actually lose (2026-06-12)

**Data**: 50 newest ladder replays (25 per sub) of our 2 active submissions, scraped to
`recon/intel/ourbots/` (+ `meta.json` with agents/teamIds):
- **v4-heur** = submissionId **53611004** (public 1264.5 at scrape time, climbing)
- **producer_v2s** = submissionId **53608892** (public 1240.1)

Our TeamId = **15922086** (LB CSV `TeamMemberUserNames == innerf1re`).
Method: win = `rewards[our_seat] == max(rewards)`; launch targets resolved with
`orbital.first_collision` (exact engine projection); opponent teamIds mapped to LB
names/scores via the 06-12 LB CSV. Analysis scripts: `/tmp/forensics.py`,
`/tmp/differential.py`, `/tmp/evidence2.py` (output `/tmp/forensics_rows.json`).

**Scrape gotchas (for re-runs)**: `ListEpisodes` is hard rate-limited (429s for >1h,
follows token AND IP buckets; replays on kaggleusercontent are NOT limited). The fast
path: our own submissionIds come straight from the authenticated API —
`api.competition_submissions('orbit-wars')[i].ref` IS the episode-graph submissionId —
then one `ListEpisodes(subId)` call per sub. No BFS crawl needed for own subs
(greedy up-ladder crawl misses our band: 40 expansions found 0).

## Record

| mode | W | L | WR | mean opp score (W pool) | mean opp score (L pool) |
|---|---|---|---|---|---|
| 2p | 17 | 9 | **65%** | 1170 | **1257** (max 1363) |
| 4p | 9 | 15 | **37.5%** | 1177 | 1192 |

Per sub: v4-heur 2p W8-L2, 4p **W5-L10**; producer_v2s 2p W9-L7, 4p W4-L5
(2p code paths are byte-identical — the 2p spread is pool noise).

★ **The leak is 4p.** 2p losses come from a visibly stronger pool (+87 rating) —
expected at matchmaking equilibrium. 4p losses happen against an equal-strength pool.

## Loss-cause table (24 losses; causes overlap)

| cause | 2p | 4p | total | evidence summary |
|---|---|---|---|---|
| (a) early elimination (<t200) | 7 | 10 | 17 | avg elim turn: 2p 192, 4p 163; 13/15 4p losses end in elimination |
| (b) out-expanded mid-game (≥2 planet deficit by t≤130, ships within ~10%) | 8 | 9 | 17 | 2p L @t60: 6.8 vs 9.0 planets while ships 545 vs 595; cheap neutrals (G 4–29) still unclaimed in **9/9** 2p losses |
| (c) ganged in 4p (≥2 opps each ≥80 ships at us) | — | 13 | 13 | BUT wins are also ganged (2.11 vs 2.2 attackers) — differential is **volume**: 2276 enemy ships directed at us in L vs 1301 in W |
| (c') leader-bash subset (planet-rank-1 @t60 → dogpiled) | — | 4 | 4 | 79682002, 79686243, 79684683, 79681889 |
| (e) vickimar-like big-fleet bot in lobby | 1 | 7 | 8 | **7/15 4p losses vs 0/9 4p wins**; their ratings 1091–1303 ≈ pool avg → not a rating confound |
| (d) late near-tie loss at t500 | 0 | 0 | 0 | every loss = annihilation (margin −1.00; one −0.79) |
| (f) agent errors / timeouts | 0 | 0 | 0 | 0 missing actions while alive, statuses all DONE, no overage burn |

Wins for contrast (the differential): in wins we are +1 planet by t60 and snowball by
t90 (2p: 10.8 vs 7.9 planets; 4p: 8.2 vs 4.6); we eat heavy attacks and convert
(2p W absorb 9355 attacking ships vs 2785 in L — opponents die on our defense).

## Evidence snippets

**2p out-expanded (the 2p mechanism, 8/9 losses)**
- `79680010` vs koh(1346): t30 **8/8** planets → t60 **5/16** (!), ships 451 vs 954; elim t80.
  15 neutrals with G=14–32 still on board at t60.
- `79684370` vs nadhir hasan(1286): t60 **5/11** planets with ships EVEN (266 vs 236); elim t125.
  20 neutrals at t60, G from 6.
- `79683673` vs Ezra(1363): t60 6/10 planets, ships even (419/417); elim t155.
- Early-launch profile (t<60, all 2p): we spend 22.9 of 33.6 launches reinforcing own
  planets, only 7.8 at neutrals — garrison hoarding while the opponent converts.
- Exception: `79682271` vs Surabhi veda(1241, vickimar-like): symmetric 4/4-planet stall,
  ground down over 497 turns — attrition, not expansion.

**4p ganged / fell behind (9/15: planet-rank ≥3 at t60 → eaten)**
- `79682854` (elim t97): rank 4/4 at t60, two producer-likes send 843+714 ships.
- `79679276` (elim t176): rank 2 at t60, 3 attackers 431/540/1566 ships.
- `79689151` (alive but margin −0.79): vickimar-like "Merchant API"(1266) sent **7117 ships** at us.

**4p leader-bash (4/15: we lead → dogpile)**
- `79682002` (elim t189): 8 planets @t60 = rank 1; opp0 ramps 156→1681→2418 ships per
  50-turn window from t50 to t200, plus 2 helpers — 4901 total.
- `79684683` (elim t267): rank 1 at t60, all-vickimar lobby; kei-sho alone delivers 1916
  ships in t150–200 window.

**Vickimar-family signal**: a big-fleet consolidator (avg fleet ≥90, vickimar lineage)
present in 7/15 4p losses, 0/9 4p wins. Producer's flow scorer assumes opponents
do-nothing; a 1–2k single stack arrives faster (size→speed) than our reserve logic
can mass a response.

## Top-2 fixes (frequency × fixability)

### Fix 1 — 4p threat-aware posture (CONFIG_4P retune + threat-scaled reserve + leader-guard)
Covers ~15/24 of all losses (the whole 4p bleed, incl. ganged 13 and leader-bash 4).
- Feed the **already-computed** `cheap_enemy_pressure` tensor (currently regroup-only,
  `submissions/producer_v2s/main.py`) into per-planet reserve / `capture_floor` so border
  garrisons scale with reachable enemy mass. Differential support: losses absorb 1.75×
  the attack volume of wins — the bot keeps expanding while under 2-opponent pressure.
- **Leader-guard**: when planet-rank-1 after t≈50, shift ROI budget from expansion to
  reserve/consolidation (roman's fork has a leader-guard graft in the plan backlog).
  Replay proof: 79682002 (lead at t60 → 4901 ships dogpile → elim t189).
- Re-tune the rest of CONFIG_4P for V2's knobs (only `reinforce_size_beta` was ever
  changed). **Caution flag**: v4-heur (beta 3.2) shows 4p W5-L10 in its newest 25
  episodes despite the local gate (0.67–0.69 vs v2s, n=150+80). Small n and
  day-1-climb pool noise, but re-gate beta before building on it — local 4p CV pool
  (producer/penguin selfplay) contains no vickimar-like big-fleet bots, which is
  exactly the family present in 7/15 ladder losses. Add a vickimar/penguin-family bot
  to the 4p gate pool.
- Gate: 4p WR vs v2s, n≥150 seat-balanced, per plan methodology.

### Fix 2 — mid-game expansion conversion (2p + 4p): opening ROI schedule + waves
Covers the (b) mechanism present in 17/24 losses.
- `roi_threshold` 1.5 → ~1.0–1.2 for t<90 (phase schedule), `max_waves_per_turn` 6→7
  (shuming exp48 graft, already in backlog), multi-fraction sizing (0.5/0.75/1.0 ×
  safe_drain — pilkwang).
- Replay proof: ships even at t60 in 8/9 2p losses while 2–11 planets behind, with
  G≤30 neutrals unclaimed in every one (79680010: 5v16 planets at t60 with 15 cheap
  neutrals left; 79684370: 5v11, G-6 neutral untouched). Our launch budget goes 3:1
  to self-reinforcement vs neutrals in the first 60 turns.
- This is exactly how our own wins look (+1 planet at t60 → snowball), so the target
  state is observable in-sample.
- Gate: 2p n≥120 + 4p n≥60 vs v2s (watch that lower ROI doesn't worsen leader-bash
  exposure in 4p — interact with Fix 1's leader-guard).

Non-fixes (buckets that are empty): no timeouts/empty actions (f), no near-tie
endgame losses (d) — endgame banking and tie logic are NOT current leaks.
