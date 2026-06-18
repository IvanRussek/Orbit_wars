# Wiring relpos(+comet) into the RL loop (az_pg5) — integration spec

The team's RL gold-stack is COMPLETE: az_pg4 (GAE(λ) credit assignment, W2 fix) + az_pg5
(curriculum-PFSP league w_i=WR_i(1-WR_i)+floor, W1 fix) + az_mcts3 (ExIt) on the az_train3
net (PF=20, rich node features). The ONE thing none of them use = **pairwise relative
positional encoding + comet awareness** (`az_relpos.py`) — the architecture the top
competitor used. az_train3.make_net still scores targets with an ABSOLUTE pointer einsum
(az_train3.py:129 `torch.einsum("bid,bjd->bij")`), so the net must infer intercept geometry
from per-node scalars. relpos adds the feasibility-aware relative pair bias directly.

`make_net_relpos` is now module-agnostic (pf/gf params) — drops onto az_train3 (verified:
PF=20, ~91k params, forward OK).

## The integration (az_pg5 + az_train3), minimal change set

1. **Net:** swap `AZ.make_net(torch, nn, **cfg)` -> `az_relpos.make_net_relpos(torch, nn,
   **cfg, pf=AZ.PF, gf=AZ.GF)` in az_pg5 `_load_net` (line 25-27). Forward now takes R.

2. **R at gen:** in az_pg5 `_fwd` (line 60), after building P,M,G, also
   `R = az_relpos.compute_R(planets, av, me, comet_ids=obs_comet_ids, comets=obs_comets)`
   and call `net(P_t, M_t, G_t, R_t)`. Record R alongside (P,M,G,Y,LP,...) in the trajectory
   `rec` (line 131-ish). compute_R is ~O(N^2) intercept solves/state — the gen cost; keep
   EP_LEN sane or memoize per-step (planets move, so recompute per turn).

3. **R through GAE/train:** add R to `_gen_batch`'s arrays and the train batch; in the PPO
   update (the `net(P_,M_,G_)` calls) pass `R_`. The GAE/_gae path (line 193) is unchanged
   (advantage is on the value head, which is unchanged).

4. **Warm-start:** the relpos net has extra params (`self.rel`) -> an old absolute-net
   checkpoint won't `load_state_dict` cleanly. Options: (a) `strict=False` load (shared
   layers warm, self.rel fresh) — fastest; (b) re-distill a relpos warm-start via
   `az_distill_search` + `make_net_relpos` first (cleaner). Use (a) for the cheap A/B.

5. **Comet data:** az_pg5 plays on sim (`_cruxsim`/sim.py) — pass the state's
   `comet_planet_ids` + `comets` into compute_R (sim advances existing comets; spawns are
   off, which is fine — relpos only needs CURRENT comets' remaining-life from path_index).

## The decisive A/B (beleriand)
Run az_pg5 IDENTICALLY twice from the same warm-start: baseline `AZ.make_net` vs
`make_net_relpos`. Gate both with `az_actor.py test` vs producer every few iters.
- `+relpos` breaks above the 0.58 residual / silver ceiling and climbs gen-over-gen ->
  the geometry was the missing inductive bias (the competitor's unlock); scale the net
  (d_model 128) and run the full PFSP+GAE.
- both plateau at the same level -> geometry isn't the binding constraint here (it's
  credit/exploration/scale); fall back to the existing az_pg5 + more compute.

## Honest verdict
This is the single highest-leverage UNTRIED combination: the team's GAE+PFSP loop (the
credit + league fixes) running on the geometry+comet-aware net (the feature fix the
competitor used). It is the most credible path above silver toward gold. But: (a)
beleriand-only (the RL loop needs scale; locally only syntax/shape validate — done), (b)
post-lock per the 06-23 timeline (RL won't finish + lock in time; it's the frozen-phase /
next-cycle gold bet), (c) necessary-not-sufficient (gold also needs the compute the
competitor "poured a megaton of" — relpos is the architecture, not a free win). Keep the
{pcrux_v1, hsearch} silver pair as the locked medal; run this as the gold moonshot.
