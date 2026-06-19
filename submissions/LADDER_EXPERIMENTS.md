# pcrux_aggro / pcrux_heavy — ladder experiments (offline can't judge config)

Both = pcrux_v1 base (2p deep-rollout crux search + policy.pt) with one axis changed, submitted
as LIVE-LADDER experiments. Rationale: offline-vs-clone WR ANTI-correlates with the ladder
(team-measured Spearman -1; "the least clone-beating variant sat highest"), and a broad joint
config search found nothing offline -> offline CANNOT judge config heuristics. The only valid
test is the ladder. These probe two diverse axes:

- **pcrux_aggro** — AGGRESSIVE expansion: roi_threshold 1.5->1.1, min_ships_to_launch 6->3,
  max_waves_per_turn 6->8, max_offensive_targets 16->18, reinforce_size_beta 2.2->1.6. Tests
  whether aggressive expansion ladders HIGH (ladder rewards aggression/tempo) despite flat offline.
- **pcrux_heavy** — HEAVY search: MAX_CRUX 10->32, band 0.34-0.66->0.28-0.72, OVERAGE_FLOOR
  30->14, NKEYS 3->4 (drain the overage pool like bowwow/flg). Timing-safe (10.5s/game, 0 non-DONE).

Read over 2-3 days vs the pcrux-class (~1257). If either ladders meaningfully higher -> heuristics
DO help and offline was hiding it. Lock the best of {aggro, heavy, pcrux_v1, hsearch} at deadline.
