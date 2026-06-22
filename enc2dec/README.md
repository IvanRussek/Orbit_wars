# enc2dec — end-to-end run order (multi-A100 rented box)

Encoder-decoder transformer policy for **Orbit Wars**, trained by behavior
cloning on the top-team replay corpus, finetuned on Jake, then PPO-polished from
the BC base. Everything obeys `SPEC.md` (the LOCKED contract: shapes, flags,
checkpoint schema). The only physics dependency is the vendored, bit-exact
`engine.py`. **Do not import any other `orbit-wars/` module — all of it is
outdated.**

```
FEAT_VERSION = 1          # bump in SPEC.md + features.py together, never silently
d_model=256 nhead=8 enc_layers=6 dec_layers=4 ffn_mult=4   (~10.5M params)
MAX_P=64  MAX_FLEETS=96  N_PLANET_FEATS=90  N_GLOBAL_FEATS=46  MAX_ENEMIES=3
checkpoint = {state(cpu), cfg{...}, flags{per_enemy,autoreg,decoder,
              num_size_bins=0,size_param="log_fraction",stop_bias=1.5,...}, meta}
```

The pipeline (each step has a copy-pasteable command):

| stage | script | output |
|------|--------|--------|
| 0 | setup / deps | venv with torch + kaggle_environments + numpy |
| 1 | `engine.py` self-test | physics bit-exact vs live engine |
| 2 | `data.py build` | `shards/strong_1500/` BC corpus |
| 3 | `torchrun train_bc.py` | `ckpts/bc_strong_1500/e{08..30}.pt` |
| 4 | `eval_matches.py` | the checkpoint + `stop_bias` chosen **by matches** |
| 5 | `finetune_jake.py` | `ckpts/jake_ft/` (2 gates) |
| 6 | `ppo.py` | `ckpts/ppo/` (PFSP league + KL-anchor) |
| 7 | `pack.py` | `submission.tar.gz` + sanity, then submit |

Stages 0–3 and the featurizer/model/data are written and self-testing
(`engine.py`, `features.py`, `model.py`, `data.py`, `train_bc.py`). Stages 4–7
(`eval_matches.py`, `finetune_jake.py`, `ppo.py`, `pack.py`, `deploy/main.py`)
are the next-stage scripts; their **exact invocations, flag names and the
checkpoint contract they consume/emit are fixed below** so they drop straight in.

Set this once for every shell:

```bash
export E2D=/home/max/kaggle/orbit-wars/enc2dec
cd "$E2D"
```

---

## 0. Setup / deps

Pin BLAS threads to 1 in *every* shell BEFORE importing torch (cgroup CPU
throttle on rented boxes caps usable cores; oversubscribed BLAS pools thrash the
DataLoader workers and corrupt match timing — see S10).

```bash
# put these in ~/.bashrc on the box so they apply to torchrun workers too
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1

python3 -m venv ~/e2d && source ~/e2d/bin/activate
pip install --upgrade pip
# CUDA 12.x A100 wheels; match the box's driver
pip install torch --index-url https://download.pytorch.org/whl/cu121
pip install numpy kaggle_environments

# sanity: GPUs visible + bf16 capable (A100 -> True)
python - <<'PY'
import torch
print("torch", torch.__version__, "cuda", torch.cuda.is_available(),
      "n_gpu", torch.cuda.device_count(),
      "bf16", torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)
PY
```

Replay corpus must be present at
`/home/max/kaggle/orbit-wars/recon/intel/strong_1500/` (1767 replay `*.json`).
Jake replays at `/home/max/kaggle/orbit-wars/recon/intel/jakewill/`.

---

## 1. Build / engine self-test (physics bit-exact)

Validates the scalar oracle vs the live `kaggle_environments` engine AND the
NumPy `first_collision_batch` (used to speed up featurization) bit-for-bit vs the
scalar path. Must print `RESULT: PASS` with `FAIL=0` before anything downstream.

```bash
python engine.py --games 6 --seed 0          # expect FAIL=0, RESULT: PASS

# featurizer smoke: shapes [MAX_P,90] / [46], NaN/inf == 0, fast==slow threats
python features.py --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 \
    --n_files 8 --per_file 8                  # expect RESULT: PASS, NaN/inf 0

# model self-test: ~10.5M params, decode + teacher-forced shapes, ckpt round-trip
python model.py                              # expect '=== SELF-TEST PASS ==='
```

If `features.py` ever fails the fast==slow assert, **stop** — the threat block
(planet cols 30..57) is the only physics-driven part and must stay bit-exact, or
BC learns from wrong inbound-ship accounting.

---

## 2. Build BC shards from strong_1500

Every seat of every game = one `(obs, action)` sample. No filtering/subsampling
(the do-nothing imbalance is handled in the LOSS via `launch_weight`, not by
dropping rows). The recorded action is turned into the canonical autoregressive
label sequence (SOURCE→TARGET→SIZE, terminal STOP), target planet recovered by
`engine.first_collision`, launches ordered ships-DESC.

```bash
# (optional) survey first: row count, launch/no-op split, suggested launch_weight
python data.py stats \
    --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 --workers 32

# full corpus -> memmapped float16 shards + manifest.json
python data.py build \
    --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 \
    --out   "$E2D/shards/strong_1500" \
    --workers 32 --rows_per_shard 500000
```

Expect a `BUILD DONE` report (rows total, launch %, on-disk GB, `feat_version
1`). The manifest's `feat_version` is checked at train time — a mismatch hard-
errors (refuses to train) rather than silently misaligning features.

Quick smoke build before committing 32 workers for an hour:
`... data.py build --limit_files 40 --out "$E2D/shards/_smoke" --workers 8`.

---

## 3. torchrun BC train (multi-GPU DDP)

DDP data-parallel, GLOBAL batch held at 2048 (split across ranks), AdamW, linear
warmup → cosine decay, AMP (bf16 on A100). Per-row launch upweight flows through
`sample_w`. Saves the FROZEN `{state,cfg,flags,meta}` dict at the scheduled
epochs.

```bash
# single 8xA100 node (--nproc_per_node = #GPUs on the box)
torchrun --standalone --nproc_per_node=8 train_bc.py \
    --shards "$E2D/shards/strong_1500" \
    --out    "$E2D/ckpts/bc_strong_1500" \
    --epochs 30 --global_batch 2048 --lr 3e-4 --warmup_frac 0.03 \
    --launch_weight 8.0 --size_weight 0.2 --value_weight 0.0 \
    --ckpt_epochs 8,12,16,20,25,30 --num_workers 8 --amp --seed 0
```

```bash
# multi-node (NN nodes x 8 GPUs): run per node, rendezvous on the master
torchrun --nnodes=$NN --node_rank=$RANK --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=$MASTER:29500 train_bc.py \
    --shards "$E2D/shards/strong_1500" --out "$E2D/ckpts/bc_strong_1500" \
    --epochs 30 --global_batch 2048 --lr 3e-4 --warmup_frac 0.03 \
    --launch_weight 8.0 --size_weight 0.2 --value_weight 0.0 \
    --ckpt_epochs 8,12,16,20,25,30 --num_workers 8 --amp --seed 0

# single GPU is fine too:
torchrun --standalone --nproc_per_node=1 train_bc.py \
    --shards "$E2D/shards/strong_1500" --out "$E2D/ckpts/bc_strong_1500" --amp
# RESUME (optim/sched/scaler/epoch restored):
torchrun --standalone --nproc_per_node=8 train_bc.py ... \
    --resume "$E2D/ckpts/bc_strong_1500/train_state.pt"
```

Imitation loss falls monotonically (~2.05→~1.10) but real strength **plateaus
and can regress** — every saved ckpt carries `meta.selected_by="PENDING_MATCHES"`
on purpose. **Do not pick the lowest-loss checkpoint.** Pick in stage 4.

---

## 4. eval_matches — pick checkpoint + stop_bias BY MATCHES (not loss)

This is the single most important non-obvious step. `eval_matches.py` plays each
candidate checkpoint head-to-head, in **both 2p and 4p**, against a **diverse
strong opponent set** (the best shipped bot + the strongest foreign kernels + an
old RL agent + the other checkpoints), sweeping `stop_bias ∈ {0.5,1.0,1.5}` but
**ranking ONLY at aggression 1.0–1.5** (rankings INVERT below ~1.0).

```bash
python eval_matches.py \
    --ckpt_dir "$E2D/ckpts/bc_strong_1500" \
    --epochs 8,12,16,20,25,30 \
    --stop_bias 0.5,1.0,1.5 \
    --opponents pcrux_v1,greedy_v1,producer_v3,rlres_v1,jake_bc \
    --subs_dir /home/max/kaggle/orbit-wars/submissions \
    --pairs 24 --formats 2p,4p --jobs 16 --seed 100000
```

`--opponents` is a comma list of **submission DIR NAMES** resolved under
`--subs_dir` (the best shipped bot + the 3 strongest foreign kernels + an old RL
agent), NOT a file of paths. Each cell is `--pairs` seat-balanced games per
`(ckpt, stop_bias, opponent, format)`; `--formats 2p,4p` plays BOTH formats. The
report (per-checkpoint × per-aggression × per-format win-rate ± stderr + an
INVALID-game column, plus the recommended `(checkpoint, stop_bias)` pick) is
printed to stdout — there is no `--report` / `--games_2p` / `--games_4p` flag.
For head-to-head between checkpoints only (no foreign panel) add `--h2h`. The
harness enforces the SPEC §9 invariants:

- **bundle isolation** — each agent loaded in its own process / unique module
  name, with the shared vendored engine modules purged between loads (a second
  naive import reuses the first agent's cached feature logic → silent 0 moves →
  false wins);
- **`assert launched>0` for BOTH sides** over each game (the S7 trap: a silent
  agent "wins" on spawn ships);
- enough games that spawn luck doesn't dominate; balanced, **seat-rotated**
  equal-rep head-to-head (the 4p free-for-all-with-a-weak-bot setup gives
  reversed strength signals — never use it to rank).

The reference run peaked at **epoch 16** (e16 beats e8/e12 AND the lower-loss
e20/e30). Take the printed recommended `(checkpoint, stop_bias)` pick, set its
`flags.selected_by="matches"`, and use that `(epoch, stop_bias)` as the BC base
for stages 5–6. **Gate against DIVERSE strong opponents, not a self-clone** —
self-clone env_gate WR is known to be *anti-correlated* with the real ladder
(conservative play wins the clone gate but loses rank).

```bash
# promote the chosen ckpt to a stable name the next stages read
cp "$E2D/ckpts/bc_strong_1500/e16.pt" "$E2D/ckpts/bc_base.pt"
```

---

## 5. Jake finetune under 2 gates

Finetune the BC base on the Jake replay subset with **rotation augmentation
~×2.7** (whole-board rigid rotations by the spawn-ring symmetry `k·2π/n_players`
+ small jitter; coords, velocities AND fleet headings rotate together — **never a
mirror**, a mirror flips the orbit direction). Build the Jake set first:

```bash
python data.py build-jake \
    --intel /home/max/kaggle/orbit-wars/recon/intel/jakewill \
    --out   "$E2D/shards/jake" \
    --team "Jake Will" --aug 2.7 --workers 32
# if the team name is absent from the JSON, pass an episode-id allowlist instead:
#   --jake-ids "$E2D/jake_episode_ids.txt"
```

This is a **SOFT** finetune (LR = `base_lr/lr_div`, default `3e-4/10 = 3e-5`, few
epochs), saved + validated every epoch on the REAL engine. There is **no**
`--kl_coef` and **no** `--mix_frac` here — instead `finetune_jake.py` keeps the
finetune honest with the SPEC §9 **two real gates**, checked AFTER EACH EPOCH
head-to-head on the ground-truth engine at the decisive aggressions `stop_bias ∈
{1.0, 1.5}` (0.5 is diagnostic only — rankings invert below ~1.0):

- **Gate (a) — WR-vs-PANEL not below base.** The candidate's win-rate vs the
  panel (`--panel` foreign agent `main.py` files, e.g. crux_v1 + penguin_v1, plus
  any `--panel_ckpts`) must stay `>= base_wr - --panel_slack`, so the finetune
  may not regress general strength.
- **Gate (b) — H2H beats the base.** The candidate must WIN head-to-head vs the
  frozen BC base (win-rate `> 0.5 + --h2h_slack_below`).

`finetune_jake.py` **SELECTS the LAST epoch that passes BOTH gates** at the
decisive aggressions (`--decisive_stop_bias 1.0,1.5`), writing it to
`<out>/jake_ft_selected.pt` (per-epoch ckpts at `<out>/ft_eNN.pt`). If NO epoch
passes, it prints "lower the LR" advice and exits `2`. The finetune is light, so
a single GPU is plenty (plain `python`, not torchrun):

```bash
python finetune_jake.py \
    --base   "$E2D/ckpts/bc_base.pt" \
    --jake_shards "$E2D/shards/jake" \
    --out    "$E2D/ckpts/jake_ft" \
    --epochs 4 --base_lr 3e-4 --lr_div 10 \
    --launch_weight 8.0 --size_weight 0.2 \
    --panel /home/max/kaggle/orbit-wars/submissions/crux_v1/main.py \
            /home/max/kaggle/orbit-wars/submissions/penguin_v1/main.py \
    --games_per_pair 24 --seeds 0 --num_workers 8 --amp

# quick smoke (tiny games, no foreign panel -> base-vs-candidate H2H only):
python finetune_jake.py --base "$E2D/ckpts/bc_base.pt" \
    --jake_shards "$E2D/shards/jake" --out "$E2D/ckpts/jake_ft" \
    --epochs 2 --games_per_pair 6 --self_panel

# the gated winner is already chosen for you:
cp "$E2D/ckpts/jake_ft/jake_ft_selected.pt" "$E2D/ckpts/jake_base.pt"
```

`finetune_jake.py` reuses `model.load_model` (the FROZEN ckpt schema) for
`--base` and emits the same `{state,cfg,flags,meta}` dict —
`feat_version`/flags carried through unchanged, `meta.selected_by =
"jake_finetune+gated_matches"`.

---

## 6. PPO stage from the BC base (PFSP league + KL anchor)

Self-play polishing from the (Jake-finetuned) BC base. Multiprocess CPU actors
roll out real `kaggle_environments` games; the learner does PPO on GPU.
`model.sample_decode` (temperature sampling) generates the on-policy actions;
`model.value(...)` is the critic (value head trained here, `value_weight` was 0
in BC).

The league is always on (it is the whole point of this stage — there is no
`--league` toggle). Two stabilizers that match the SPEC and the known traps:

- **PFSP league.** Opponents are sampled prioritized-fictitious-self-play from a
  pool = lagged self-snapshots (added every `--snapshot_every` iters) **+ a
  frozen STRONG TEACHER (`--teacher_agent`) + the shipped producer
  (`--producer_agent`) + the frozen BC net** (NOT pure self-clone). Pure
  self-play is orthogonal to ladder strength here; the strong-teacher fraction in
  the pool pulls gradients toward the real objective. PFSP prioritises opponents
  we currently beat ~50% (steepest signal). If a teacher/producer agent file is
  absent, the frozen BC net stands in.
- **KL anchor to the BC base** (`--kl_coef`, default `0.5`): a per-step KL penalty
  toward the frozen BC policy so PPO improves *around* the imitation prior
  instead of collapsing to a degenerate (e.g. silent) policy. An entropy bonus
  (`--ent_coef`) breaks the symmetric-stalemate attractor.

PPO warm-starts policy AND value from `--bc_ckpt` and writes the SAME
`{state,cfg,flags,meta}` ckpt schema (only `meta` differs: `meta.stage='ppo'`).
A periodic GATE (`--gate_every`) keeps a new policy only if it does NOT degrade
vs the panel AND beats the current base H2H, else rolls back and lowers LR. Plain
`python` (1 learner on GPU + `--actors` CPU processes — not torchrun):

```bash
# Reward = final score-diff (garrison + in-flight at episode end), short games.
python ppo.py \
    --bc_ckpt "$E2D/ckpts/jake_base.pt" \
    --out     "$E2D/ckpts/ppo" \
    --teacher_agent  /home/max/kaggle/orbit-wars/submissions/crux_v1/main.py \
    --producer_agent /home/max/kaggle/orbit-wars/submissions/crux_v1/main.py \
    --iters 400 --actors 64 --games_per_actor 4 --game_len 130 \
    --gamma 0.99 --gae_lambda 0.95 --clip 0.2 --kl_coef 0.5 --ent_coef 0.01 \
    --lr 1e-4 --epochs_per_iter 4 --minibatch 4096 \
    --snapshot_every 10 --gate_every 20 --gate_games 80 \
    --train_stop_bias 1.25 --gate_stop_bias 1.0,1.25,1.5 --seed 0

# SEPARATE 4p policy (PDF: biggest open lever):
#   python ppo.py --bc_ckpt "$E2D/ckpts/jake_base.pt" --out "$E2D/ckpts/ppo_4p" \
#       --fourp_only --teacher_agent .../main.py --producer_agent .../main.py ...

# select the PPO winner BY MATCHES again (diverse opponents, 2p AND 4p)
python eval_matches.py --ckpt_dir "$E2D/ckpts/ppo" --epochs <saved iters> \
    --stop_bias 0.5,1.0,1.5 \
    --opponents pcrux_v1,greedy_v1,producer_v3,rlres_v1,jake_bc \
    --subs_dir /home/max/kaggle/orbit-wars/submissions \
    --pairs 24 --formats 2p,4p --jobs 16 --seed 100000
cp "$E2D/ckpts/ppo/<winner>.pt" "$E2D/ckpts/final.pt"
```

Actors pin `OMP/MKL/OPENBLAS=1` and `torch.set_num_threads(1)` (set in step 0) —
otherwise the bot's adaptive wall-deadline makes it play weaker on a loaded box
and corrupts both the rollouts and the gate WR. Run gates only on idle GPUs.

If PPO does not beat the BC/Jake base by matches, **ship the stage-4/5 winner** —
BC/finetune is the medal floor; PPO is the swing.

---

## 7. Pack + sanity + submit (`.tar.gz`)

`pack.py` assembles the Kaggle bundle from `final.pt` plus the deploy runtime
(`deploy/main.py`, `engine.py`, `features.py`, `model.py`), runs a full CPU game
in BOTH 2p and 4p, then writes a single `.tar.gz` (Kaggle 504s on many-file
bundles).

`deploy/main.py` is the agent entrypoint and MUST (per SPEC §6):

- set `OMP/MKL/OPENBLAS_NUM_THREADS=1` **before** `import torch`;
  `torch.set_grad_enabled(False)`; `torch.set_num_threads(1)`; `net.eval()`;
- guard `__file__` (Kaggle execs `main.py` without it):
  `try: HERE=dirname(abspath(__file__)) except NameError: HERE=getcwd();
  sys.path.insert(0,HERE)`;
- `model.load_model(ckpt)` → read `cfg`+`flags` back, rebuild the net, load
  `state`, reconstruct features at `feat_version` (HARD-ERROR on mismatch — never
  silently make zero moves, the S10 trap);
- read `stop_bias` from `flags` (override via env `E2D_STOP_BIAS` for the S8
  sweep); per-turn 1s soft budget + ~60s overage pool — keep a floor, cap
  per-turn spend.

```bash
# pack: copies runtime + final.pt, runs a 2p AND 4p CPU game, writes the tarball
python pack.py \
    --ckpt "$E2D/ckpts/final.pt" \
    --runtime "$E2D/deploy" \
    --include engine.py features.py model.py \
    --out "$E2D/submission.tar.gz" \
    --selftest_games 2

# independent post-pack sanity: unpack to a temp dir and run a full game from it,
# asserting launched>0 for our seat in both 2p and 4p
python pack.py verify --tar "$E2D/submission.tar.gz" --games 2

# submit (only after explicit go-ahead per wave — never auto-submit)
kaggle competitions submit -c orbit-wars \
    -f "$E2D/submission.tar.gz" \
    -m "enc2dec BC(e16)+jakeFT+PPO, stop_bias=1.5, feat_v1"
```

Post-submit: confirm the submission actually scored (the Kaggle CLI can print a
false `400 Bad Request` while the submission succeeded — poll the submissions
list, do not blind-retry and burn the daily quota).

---

## WHAT WE IMPROVED BEYOND THE PDF

1. **Separate 4p policy / aggression.** A single `stop_bias` knob and an explicit
   `is_2p`/`is_4p` global + per-enemy planet features let the same net play 2p
   and 4p with format-appropriate aggression (proactivity OFF in 4p, where it
   hurts), instead of one undifferentiated policy.

2. **Analytic, bit-exact threats for faster featurization.** Every in-flight
   fleet is driven to the planet it *actually* hits via
   `engine.first_collision_batch` — a NumPy vectorization that is bit-for-bit
   equal to the scalar engine `first_collision` (asserted in
   `features.py`). Inbound friendly/enemy ships + nearest ETA per target are
   therefore physically accurate, and computed fast enough for a 10M-sample BC
   corpus and per-turn deploy.

3. **Log-normal size head calibrated on a holdout.** The send size is a
   continuous **log-fraction** head (`size_param="log_fraction"`, `frac =
   exp(LOG_FRAC_MIN·(1-u))`, log-uniform in ~[0.02,1.0]) instead of bins —
   matching the empirical log-normal launch-size distribution and trained with a
   send-fraction term, then validated by matches (not just held-out fraction
   error).

4. **PFSP league + KL-anchor PPO.** PPO opponents are sampled
   prioritized-fictitious-self-play from past snapshots **plus the BC base plus
   the diverse strong bots** (not pure self-clone), and a KL penalty anchors the
   policy to the BC prior. This is exactly the "strong teacher part of the time
   pulls gradients to optimal" recipe — pure self-play here is orthogonal to
   ladder strength.

5. **Canonical per-enemy ordering for 4p permutation-invariance.** Enemy slots
   `e0,e1,e2` use a frozen ordering (ascending seat distance from `me`), applied
   identically to the per-enemy planet features, per-enemy threat columns, and
   global standings. The 4p policy is invariant to which seat an opponent
   occupies — it sees "nearest enemy / 2nd / 3rd", not raw seat ids.

6. **Rotate-to-canonical (no mirror).** Each state is rotated so the observer's
   home sector lands on +x, removing seat/spawn dependence for free; the emitted
   angle is un-rotated by `-theta` at deploy. Augmentation uses only whole-board
   rigid rotations by the spawn-ring symmetry — **never a mirror**, which would
   flip `angular_velocity` and break the orbital physics.

7. **Gating vs DIVERSE strong opponents, selecting by matches.** Checkpoint and
   `stop_bias` are chosen by balanced, seat-rotated head-to-head against a
   *diverse* strong field in both 2p and 4p — **not** by imitation loss and
   **not** vs a self-clone. Self-clone env_gate WR is known to be
   anti-correlated with the real ladder (conservative play wins the gate, loses
   rank); selecting by loss ships a worse policy (strength peaked at e16 while
   loss kept falling to e30).
```