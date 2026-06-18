#!/usr/bin/env bash
# =============================================================================
# SEARCH-DISTILL -> DAgger : the real run for "beat producer hard" on beleriand.
# Distill the UNCAPPED heavy crux-search (the strong CONSISTENT teacher, ~0.8-0.917
# vs producer) into a fast greedy entity-net with a LOSSLESS action (robust_aim).
# Forum insight: clone a strong consistent teacher (not blind replays) + fix
# compounding with DAgger (the exact thing that killed the team's earlier BC 0.0-0.025).
#
# Pieces (all in repo, validated end-to-end on the local mac at tiny scale):
#   az_distill_search.py  gen  -> (state, search-best-move) labels in az_train format
#   az_train.py           train-> entity net BC on the labels
#   az_actor.py           test -> WR vs producer (lossless robust_aim, greedy)   <-- the GATE
#
# beleriand: 72 CPU workers, ~1410-2000 states/sec equiv; search-labeling is the cost.
# Run from the repo root.  Edit JOBS / N to taste.
# =============================================================================
set -e
cd "$(dirname "$0")"
JOBS=${JOBS:-64}
mkdir -p models

echo "######## PHASE 1 — BC pass: distill the uncapped search ########"
# n games of producer-trajectory, EVERY state labelled by the forced-uncapped search.
# label_every=1 = dense labels (max data per game). Scale n until ~100-200k states.
python3 az_distill_search.py gen models/sd_bc 1500 $JOBS 970000 2 1
# -> models/sd_bc.npz  (P,M,G,Y,S,W,GID)

python3 az_train.py train models/sd_bc models/sd_bc.pt --epochs 35 --lr 3e-4
# watch: launch-acc should climb (NOT stay 0.000 like the degenerate tiny run);
# bal-acc > 0.6 means it's learning real launches, not always-HOLD.

echo "######## GATE 1 (launchpad) — search-distilled net vs producer ########"
python3 az_actor.py test models/sd_bc.pt 128 $JOBS
# GO/NO-GO (the decisive call, never been run with a STRONG teacher):
#   WR >= 0.30  -> teacher transfers; proceed to DAgger (Phase 2).  <-- the green light
#   WR  ~0.10-0.30 -> partial; DAgger may rescue it (compounding fix). Try 1 DAgger iter.
#   WR  < 0.10  -> BC structurally capped even with strong teacher + lossless action
#                  -> STOP, keep hsearch as the medal bet (don't burn the window).

echo "######## PHASE 2 — DAgger iterations (the compounding fix) ########"
# The BC pass labels PRODUCER-visited states. The student visits DIFFERENT states at
# deploy -> compounding (this is what capped the team's BC at 0.0-0.025). DAgger fixes it:
# play the STUDENT, label the states IT actually visits with the search teacher, append,
# retrain. Repeat. Each iter the student's own distribution gets covered.
#
# Adapt az_distill_search.py -> az_dagger_search.py: ONE change in _gen — the trajectory
# action comes from the STUDENT net (az_actor.act on the loaded model.pt) instead of
# producer's run_turn; labels still come from _TEACH.agent (the forced search). Pass the
# current model path via env STUDENT_PT. (az_dagger.py has the play-student loop to copy.)
PREV=models/sd_bc.pt
for IT in 1 2 3; do
  echo "---- DAgger iter $IT (student=$PREV) ----"
  STUDENT_PT=$PREV python3 az_dagger_search.py gen models/sd_dag$IT 800 $JOBS $((980000+IT*1000)) 2 1
  # merge BC + all DAgger npz, retrain warm from previous (az_train accepts multiple via featurize/merge,
  # or concatenate npz first). Warm-start keeps the learned base, adds the new on-distribution states.
  python3 az_train.py train models/sd_dag$IT models/sd_dag$IT.pt --epochs 20 --lr 2e-4 --warm $PREV
  python3 az_actor.py test models/sd_dag$IT.pt 128 $JOBS
  # keep iterating while WR vs producer rises gen-over-gen. STOP when it plateaus.
  PREV=models/sd_dag$IT.pt
done

echo "######## DONE ########"
echo "Best model = highest az_actor.py-test WR vs producer across {sd_bc, sd_dag1..3}."
echo "Honest ceiling: distilled net <= teacher (~0.8 pool-enforced). 0.90 deployable is"
echo "ABOVE the teacher -> unlikely; realistic 0.6-0.8 = gold-border (~1300-1400), the"
echo "strongest learned bot we'd have (beats residual 0.58, deployable-search 0.65)."
echo "If a DAgger gen-over-gen climb appears, that's the signal to scale the net (Phase 3:"
echo "d_model 128, 4 layers, 2-4M params, GPU-batched inference) and add more DAgger iters."
