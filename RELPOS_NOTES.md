# Relative positional encoding for the AZ net (`az_relpos.py`) — research + spec

The likely architectural unlock for the stuck learned-policy path (BC 0.0-0.025,
self-play 0.000, residual 0.58 cap). Post-lock / next-cycle gold bet — NOT a 06-23
this-lock submit. Status: net + featurizer implemented and self-test-validated locally
(~90k params, same class as baseline; `compute_R` reach via `solve_intercept` works).

## Origin (intel + literature)
A top competitor ("poured a megaton of compute") uses **pair-wise relative positional
encoding** — "PairPose": for an entity pair (i,j), the relative distance + bearing/
orientation angles, injected via RoPE/PoPE. NOTE: the cited arxiv **2301.01609 is NOT
about positional encoding** — it's "Emergent collective intelligence" (Lux multi-agent
RL), i.e. the *compute/RL* approach. The pos-encoding technique itself is standard in
geometric/multi-agent transformers; the closest analog to our setting is **MAST (2025,
arxiv 2509.17195)** — RoPE extended to continuous 2D multi-agent. Other refs: RoFormer
(2104.09864), Shaw relative attention (1803.02155), GeoTransformer (2202.06688),
PoPE (2509.10534).

## Why it could unlock the path
Our net feeds ABSOLUTE per-planet features (x,y,owner,ships,prod) and must infer the
move-driving predicate "can source i take target j" — a hard nonlinear function of
ORBITAL intercept geometry + sun-crossing + defenders-at-arrival. A 2-layer/64-dim
encoder attending on content has almost no inductive path to it; self-play/BC must
rediscover intercept math from raw scalars with a sparse signal. Giving the attention the
RELATIVE pairwise geometry directly is the right inductive bias for a continuous,
rotating-2D, intercept-targeting game (translation/rotation-invariant). Literature: 2-5x
sample-efficiency from relative vs absolute encoding on this class of task.

## The graft (why it's unusually clean here)
Our policy head is ALREADY an O(N^2) source->target pointer einsum
(`az_train.make_net` L142: `torch.einsum("bid,bjd->bij", q, k)`). So we do NOT fight RoPE
into `nn.MultiheadAttention`; we add an **additive relative-attention bias** to that pair
matrix. Crucially the bias carries **FEASIBILITY** (reach/eta from the exact
`solve_intercept` solver, which integrates the orbit over the flight) — which RoPE cannot
express, and which is the actual decision variable. ~20 lines, N<=32 so O(N^2) is free.

`az_relpos.py` provides:
- `compute_R(planets, av, me, comet_ids, comets) -> [MAX_P,MAX_P,RF=11]`: per-pair
  [log-distance, sin/cos bearing, sin/cos relative-orbital-phase, **reach**
  (solve_intercept sun-safe), net-ships proxy, base-offset] + **3 COMET features for
  target=comet**: is_comet, tanh(remaining_life/50), capturable-before-expiry. The `reach`
  feature is the geometry unlock; the comet features let the learned net exploit comets
  (the producer break-evens on them via the no-seams wall, but a learned net isn't
  no-seams-bound, so it can find when a comet is a real free-economy capture vs a departing
  trap — the one place comets add value, see comet analysis below).
- `make_net_relpos(...)`: AZNet with a multi-head pointer + `self.rel` MLP (R->per-head
  bias) added to the content scores. Same interface as `make_net` + an R arg in forward.

## A/B plan (beleriand — the decisive cheap experiment)
Piggyback on `beleriand_search_distill.sh` (strong teacher = dense correct labels isolates
the FEATURE variable). One change set:
1. `az_distill_search._gen`: after building P/M/G, also `R = compute_R(planets, av, pid)`;
   save `R` in the npz alongside P/M/G/Y/S/W.
2. `az_train.train`: load `R`; build `net = make_net_relpos(...)`; pass `R_` to
   `net(P_,M_,G_,R_)` (and to the val forward). (Or run a small training driver importing
   `az_relpos.make_net_relpos`.)
3. `az_actor`: `compute_R` at inference, pass to the net.
Then train TWO nets on the SAME npz — baseline `make_net` vs `make_net_relpos` — and gate
both via `az_actor.py test ... 128` vs producer.

**Decision rule:** `+R` materially higher (e.g. clears the 0.30 launchpad where baseline is
~0.0) -> geometry is a real lever -> proceed to DAgger + scale (post-lock). Both flat-low
-> the cap is interface/credit-assignment, NOT features -> stop, don't rebuild.

## Honest verdict
Relative encoding is **necessary, not sufficient**. The flatline is suspiciously flat (BC
0.0 smells like an additional always-NOOP / action-interface bug on top), and the residual
hitting 0.58 shows content/value learning works — what fails is *originating* good moves,
which is exactly what the relative bias attacks. Expect `+R` to help the **distillation**
path (dense correct labels) much more than raw self-play; realistic best case ~0.4-0.7 vs
producer = gold-border (~1300-1400), beating residual 0.58 — but still needs DAgger on top
and is unlikely alone to clear gold (>1469) inside 5 days. **Do the cheap A/B for its
diagnostic value (it converts "features vs interface?" into a number); treat the full
migration as the post-lock / next-cycle gold bet. Keep hsearch/pcrux as the this-lock
medal pair.**
