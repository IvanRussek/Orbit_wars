# relpos+comet -> svbc (the learned net that's actually climbing: 777 -> 970)

svbc is the team's improving path (svbc_v1 777 -> svbc_b2 970 via data-scaling to 6M states,
d256 L6, FEAT_V3 27-dim). The one thing its entity-transformer LACKS = pairwise RELATIVE
positional encoding: it scores source->target with an ABSOLUTE pointer, so it must infer
intercept geometry from per-node scalars. relpos adds the feasibility-aware relative bias
that lifted per-state move-prediction 0.55 -> 0.785 in my elite-BC test. Near-free: at
d256L6 it adds only ~5k params to a 3.5M net (verified).

`az_relpos.py` is the drop-in. compute_R is FEATURE-AGNOSTIC (needs only raw
planets/av/comets, independent of FEAT_V3) -> no conflict with svbc's node features.

## Integration (4 small changes to the svbc pipeline)

1. **Featurizer** (per state, both gen + inference): after building FEAT_V3 P/M/G, also
   `R = az_relpos.compute_R(planets, av, me, comet_ids=obs.get("comet_planet_ids"),
   comets=obs.get("comets"))` -> [MAX_P, MAX_P, RF=11]. Save R alongside P/M/G in the npz
   (32*32*11*4B ~= 45KB/state; for 6M states that's large -> compute R on-the-fly in the
   data loader OR store float16 (~22KB) OR subsample). On-the-fly in the loader is simplest.

2. **Net** (the pointer head): make the source->target pointer multi-head and ADD a
   relative bias from R. Replace the single-head `einsum("bid,bjd->bij", q, k)` with:
   ```python
   # __init__: self.rel = nn.Sequential(nn.Linear(RF, d_model), nn.ReLU(), nn.Linear(d_model, nhead))
   dh = d_model // nhead
   q = self.wq(h).view(B,N,nhead,dh).permute(0,2,1,3)   # [B,H,N,dh]
   k = self.wk(h).view(B,N,nhead,dh).permute(0,2,1,3)
   content = torch.einsum("bhid,bhjd->bhij", q, k) * dh**-0.5    # [B,H,N,N]
   relbias = self.rel(R).permute(0,3,1,2)                        # [B,H,N,N]
   tgt = (content + relbias).mean(1)                            # [B,N,N]
   ```
   then mask + concat NOOP exactly as now. (This IS `az_relpos.make_net_relpos` — can import
   it directly: `net = az_relpos.make_net_relpos(torch, nn, d_model=256, nhead=8, layers=6,
   pf=FEAT_V3_DIM, gf=GLOBAL_DIM)`, then `forward(P,M,G,R)`.)

3. **Train loop**: thread R into the batch + the `net(P,M,G)` -> `net(P,M,G,R)` calls.

4. **Inference (the deployed agent)**: compute_R at each turn, pass to forward; decode
   unchanged (per-source argmax target -> robust_aim, with a NOOP-bias if needed -- note the
   greedy NOOP-collapse on sparse-launch data: subtract a small bias from the NOOP logit so
   it actually launches, see az_elite_relpos NOOP_BIAS).

## Expected effect + honest caveat
relpos lifts per-state PREDICTION (geometry is the right inductive bias for continuous
rotating-2D intercept). svbc already works (970, not the 0.000 my from-scratch elite-BC hit
-- its FEAT_V3 + defensive-reserve + 6M-scale avoid full collapse), so a prediction lift
should transfer to a ladder lift more than it did for raw BC. Realistic: a few % composite /
some ladder points, not a guaranteed silver-break. But it's the single highest-leverage add
to the one bot that's actually climbing -- and it's ~free (5k params, on-the-fly R).

## Cheap A/B (beleriand)
Train svbc_b2 IDENTICALLY with vs without the relpos bias on the same 6M states; gate both
on the 8-bot pool + ladder. If +relpos lifts composite/ladder -> keep; if flat -> the geometry
is already captured by FEAT_V3's combat/garrison features (possible -- FEAT_V3 is rich).
