# pcrux_4pagg — notes (what was done)

A 4p variant of `pcrux_v1`, motivated by **live loss-forensics** (not a blind sweep).
Replaces the (failed-direction) `pcrux_g4` 4p approach.

## What it is
- **2p path: byte-identical to `pcrux_v1`** (the 1257 anchor; policy.pt bundled).
- **4p path: aggressive opening** — `CONFIG_4P` with `reinforce_size_beta` 4.47 -> **2.2**
  and `roi_threshold` 1.5 -> **1.2** (env-overridable G4_BETA/G4_ROI/G4_WAVES). No
  defensive reserve (G4_RESERVE off).

## Why (live forensics, 2026-06-18)
Scraped 309 live ladder episodes of our current pair via the EpisodeService API. Result:
- **4p WR = 0.374** (the leak; 2p ~0.467). The earlier `pcrux_g4` G4_RESERVE guard did
  NOT move it (confirmed noise live).
- Deep-parsed 16 4p losses: **11/16 = rank 3-4 by t60 -> early elimination (median t108)**;
  only 4/16 leader-bash. **The dominant 4p loss is FALLING BEHIND IN THE OPENING**, not
  being dogpiled and not a defense failure.

This inverts the prior fix. `pcrux_g4` made us *more passive* (hold reserve) — exactly
wrong for a falling-behind failure mode. The root cause is that `CONFIG_4P` is
over-conservative: `reinforce_size_beta=4.47` (≈2× the 2p value) makes the 4p bot DECLINE
captures it fears the enemy will reinforce -> it loses the opening land-grab -> rank 3-4 by
t60 -> eaten. That 4.47 came from a CMA-ES tune gated on the offline-vs-clone metric, which
*rewards* the conservatism that anti-correlates with the ladder (Spearman -1). So nobody
had tried LOWERING it.

## The fix (data-justified direction: expand more early)
Lower `reinforce_size_beta` (4.47->2.2, toward the 2p value) + lower `roi_threshold`
(1.5->1.2) -> decline fewer captures, fire more waves in the opening -> claim planets faster.

## Behavioral validation (mechanism, NOT the anti-correlated WR)
`az_4p_rankprobe.py`: cand seat-0 vs 3x producer_v2s, real engine, n=24, measuring
RANK@t60 (does it fall behind less?):

| CONFIG_4P | ahead@t60 (rank 1-2) | 4p WR | elim median |
|---|---|---|---|
| baseline (beta4.47, roi1.5) | 54% | 0.208 | t131 |
| **aggressive (beta2.2, roi1.2) [shipped]** | **62%** | 0.250 | t127 |
| very-agg (beta1.5, roi1.0, waves9) | 58% | 0.250 | t101 (over-extends, dies earlier) |

Moderate aggression reduces falling-behind (54->62%) and lifts 4p WR to parity, without the
earlier-death of the very-aggressive setting. Honest caveat: offline-vs-clone WR
anti-correlates with the ladder, so this is submitted as a **data-justified ladder
experiment** — the *direction* is grounded in live forensics + the "ladder rewards
aggression" law; only the live ladder is the final judge. 2p is untouched (the 1257 anchor),
so no 2p downside.

## Build / files
Self-contained `submission.tar.gz` (main.py + producer_core.py + orbit_lite/ +
_cruxsim/_cruxorb/_polkit + value_mlp_v3.json + policy.pt). policy.pt gitignored as a loose
file but bundled in the tarball. Smoke-tested (no-__file__ exec, agent callable).
