"""
data.py — enc2dec DATA PIPELINE (S2 of SPEC.md, FROZEN contract).

Implements PDF Section 2 EXACTLY:

  * Behavior cloning of the top-20 teams' replays in
    /home/max/kaggle/orbit-wars/recon/intel/strong_1500/  (CLI arg, default
    that path) — for EVERY seat of EVERY game, the (acting seat's obs, the
    action it took that turn) is one training sample. NO filtering, NO
    subsampling (the heavy do-nothing imbalance is handled in the LOSS via
    launch-turn upweighting, NOT by dropping rows).

  * The recorded action `[[src, angle, ships], ...]` is turned into the
    autoregressive decoder target (SPEC §5):
        per launch -> (source slot, target slot, log-fraction size u)
        terminal   -> STOP token (source index == MAX_P)
    The target planet of each recorded launch is recovered with
    engine.first_collision (the planet it ACTUALLY hits). Launches are ordered
    by the FROZEN canonical key (descending ships, source id asc, target id asc)
    so teacher forcing is deterministic.

  * Each example is tagged `is_launch_turn` (the turn fired >=1 legal launch) so
    the trainer can UPWEIGHT launch turns in the loss (S2/S5 imbalance fight).
    The weight itself is a TRAIN-TIME hyperparameter (see `launch_weight` in the
    DataLoader / collate), NOT baked into the shards.

  * Jake / team-#2 finetune set (S9): a separate build mode that filters by team
    identifier (`--team "Jake Will"`, matched against
    d["info"]["TeamNames"][seat]) or an explicit `--jake-ids` episode-id file,
    and applies rotation augmentation ~x2.7 (whole-board rigid rotations by the
    spawn-ring symmetry k*(2*pi/n_players) + small jitter; coords, velocities AND
    fleet headings rotate consistently). NEVER a mirror (a mirror flips the orbit
    direction and breaks physics). The augmentation is realised by re-deriving
    `theta` inside featurize via a pre-rotated obs, so the threat physics and
    canonicalization stay self-consistent.

  * Output is sharded to disk as memory-mapped .npy shards + a JSON manifest,
    sized for ~10M samples. A torch Dataset/DataLoader yields padded batches
    whose keys+shapes match model.py's teacher-forced forward signature.

The ONLY physics dependency is engine.py. features.py provides the FROZEN
featurizer; model.py provides the FROZEN constants we mirror (STOP_INDEX,
LOG_FRAC_MIN). No other orbit-wars module is imported (all of it is outdated).

--------------------------------------------------------------------------------
ON-DISK SHARD FORMAT  (one manifest.json + N shard dirs; per shard, fixed-row
memmaps so any sample is O(1) addressable and the whole corpus is memory-mapped,
never fully resident):

  <out>/manifest.json
  <out>/shard_00000/
      planets.npy     float16  [R, MAX_P, N_PLANET_FEATS]   per-planet features
      glob.npy        float16  [R, N_GLOBAL_FEATS]          global vector
      mask_alive.npy  bool     [R, MAX_P]
      mask_src.npy    bool     [R, MAX_P]
      mask_tgt.npy    bool     [R, MAX_P]
      garrison.npy    float32  [R, MAX_P]                   ships per slot (decode)
      tgt_src.npy     int16    [R, L_MAX]                   src slot / STOP_INDEX
      tgt_tgt.npy     int16    [R, L_MAX]                   tgt slot (0 on STOP)
      tgt_size_u.npy  float16  [R, L_MAX]                   log-fraction u label
      seq_mask.npy    bool     [R, L_MAX]                   real label step
      seq_len.npy     int16    [R]                          #real steps (incl STOP)
      is_launch.npy   bool     [R]                          turn fired >=1 launch
      n_players.npy   int8     [R]                          2 or 4
      theta.npy       float32  [R]                          canon rotation (audit)
  ...

  L_MAX is the manifest-recorded max launch-sequence length across the build
  (clamped at MAX_LAUNCHES_PER_TURN+1). Every row's label seq is right-padded to
  L_MAX. Shards are fixed-capacity (default 500k rows) so the last shard may be
  shorter (recorded in the manifest).

--------------------------------------------------------------------------------
DATALOADER BATCH DICT (matches model.Enc2Dec.forward / .greedy_decode exactly):

  planets    float32 [B, MAX_P, N_PLANET_FEATS]
  glob       float32 [B, N_GLOBAL_FEATS]
  mask_alive bool    [B, MAX_P]
  mask_src   bool    [B, MAX_P]
  mask_tgt   bool    [B, MAX_P]
  garrison   float32 [B, MAX_P]
  tgt_src    int64   [B, L]      (L = max seq_len in the batch)
  tgt_tgt    int64   [B, L]
  tgt_size_u float32 [B, L]
  seq_mask   bool    [B, L]
  is_launch  bool    [B]
  sample_w   float32 [B]         per-row loss weight (launch_weight on launch
                                 turns, 1.0 on do-nothing turns) — THIS is how
                                 launch-turn upweighting is EXPOSED to S5.
  n_players  int64   [B]

`collate` upcasts the float16 shard storage to float32 and right-pads label
sequences to the batch max. `launch_weight` (default 8.0) is a collate kwarg /
DataLoader arg, the single S5 imbalance knob — tune it, it is never frozen.

--------------------------------------------------------------------------------
RUN COMMANDS

  # full top-20 BC corpus -> shards (many JSON-parse workers)
  python data.py build \
      --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 \
      --out   /home/max/kaggle/orbit-wars/enc2dec/shards/strong_1500 \
      --workers 32 --rows_per_shard 500000

  # Jake / team-#2 finetune set with rotation aug ~x2.7
  python data.py build-jake \
      --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 \
      --out   /home/max/kaggle/orbit-wars/enc2dec/shards/jake \
      --team "Jake Will" --aug 2.7 --workers 32

  # corpus statistics (row count, launch/no-op split, label-len hist)
  python data.py stats \
      --intel /home/max/kaggle/orbit-wars/recon/intel/strong_1500 --workers 32
"""
from __future__ import annotations

import os
import sys
import json
import glob
import math
import time
import shutil
import tarfile
import argparse
import collections
import multiprocessing as mp
from typing import Optional

import numpy as np

# ---------------------------------------------------------------------------
# vendored / FROZEN imports ONLY
# ---------------------------------------------------------------------------
try:
    HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:  # kaggle execs without __file__
    HERE = os.getcwd()
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import engine as E  # noqa: E402
import features as FT  # noqa: E402
from features import (  # noqa: E402
    FEAT_VERSION, MAX_P, N_PLANET_FEATS, N_GLOBAL_FEATS, CENTER,
)
# mirror the decoder constants from model.py (single source of truth)
from model import STOP_INDEX, LOG_FRAC_MIN, MAX_LAUNCHES_PER_TURN  # noqa: E402

DEFAULT_INTEL = "/home/max/kaggle/orbit-wars/recon/intel/strong_1500"
L_CAP = MAX_LAUNCHES_PER_TURN + 1   # hard cap on stored label length (incl STOP)


# ===========================================================================
# label encoding — recorded action -> canonical autoregressive target
# ===========================================================================
def _recover_target_slot(src_row, angle, ships, planets, av, pid_to_slot):
    """Recover the slot of the planet a recorded launch ACTUALLY hits (SPEC §5).

    Drive the launch through engine.first_collision (bit-exact engine physics).
    kind=='planet' -> that planet's slot. If it hits sun/oob/none, fall back to
    the nearest REACHABLE planet by solve_intercept; if none reachable -> -1
    (engine-discarded noise; the launch is dropped from the label seq)."""
    plist = [planets[i] for i in range(planets.shape[0])]
    kind, hpid, _tick = E.first_collision(src_row, float(angle), int(ships),
                                          plist, av)
    if kind == "planet":
        return pid_to_slot.get(int(hpid), -1)

    # fallback: nearest reachable planet whose solve_intercept angle is closest
    # to the recorded angle (the engine discarded this one, but the player
    # intended *something*; we keep the most plausible legal target).
    best_slot = -1
    best_dang = 1e9
    for k in range(planets.shape[0]):
        if int(planets[k, 0]) == int(src_row[0]):
            continue
        sol = E.solve_intercept(float(src_row[2]), float(src_row[3]),
                                planets[k], int(ships), av)
        if sol is None:
            continue
        ang_k = sol[0]
        dang = abs(math.atan2(math.sin(ang_k - angle), math.cos(ang_k - angle)))
        if dang < best_dang:
            best_dang = dang
            best_slot = k
    # only accept the fallback if the intended angle is plausibly that target
    if best_slot >= 0 and best_dang < 0.20:   # ~11 deg tolerance
        return best_slot
    return -1


def encode_action(action, feat, planets_canon, av, theta):
    """Turn a recorded raw action into the canonical decoder label sequence.

    action       : list of [from_planet_id, angle_rad, ships]  (RAW, pre-rotation)
    feat         : the featurize() output dict for this (obs, seat)
    planets_canon: [P,7] CANONICALIZED planet rows (slot order) from featurize's
                   internal frame — we re-derive them here to stay self-contained.
    av, theta    : angular velocity, canonicalization rotation used by featurize.

    Returns (tgt_src, tgt_tgt, tgt_size_u, seq_len, is_launch):
      tgt_src   : list[int]   src slot per step, last == STOP_INDEX
      tgt_tgt   : list[int]   tgt slot per step  (0 on the STOP step)
      tgt_size_u: list[float] log-fraction u per step (0 on the STOP step)
      seq_len   : int  number of steps incl. the terminal STOP
      is_launch : bool any legal launch encoded
    """
    planet_ids = feat["planet_ids"]
    pid_to_slot = {int(planet_ids[i]): i for i in range(MAX_P)
                   if int(planet_ids[i]) >= 0}

    # garrison snapshot per slot (running ship count for the size fraction).
    # planets_canon row index == feat slot index (both built in engine slot order).
    garr = np.zeros(MAX_P, np.float64)
    for i in range(min(planets_canon.shape[0], MAX_P)):
        garr[i] = float(planets_canon[i, 5])

    # decode each recorded launch -> (src_slot, tgt_slot, ships)
    launches = []   # (ships, src_pid, tgt_pid, src_slot, tgt_slot, frac_u)
    for row in (action or []):
        if not row or len(row) < 3:
            continue
        from_pid = int(row[0])
        ang_raw = float(row[1])
        ships = int(row[2])
        if ships <= 0:
            continue
        src_slot = pid_to_slot.get(from_pid, -1)
        if src_slot < 0:
            continue  # source not an alive owned planet in this obs -> dropped
        src_row = planets_canon[src_slot]
        # recorded angle is in the RAW frame; canonicalize it to match planets
        ang_canon = ang_raw + theta
        tgt_slot = _recover_target_slot(src_row, ang_canon, ships,
                                        planets_canon, av, pid_to_slot)
        if tgt_slot < 0:
            continue  # engine-discarded noise launch
        tgt_pid = int(planet_ids[tgt_slot])
        launches.append([ships, from_pid, tgt_pid, src_slot, tgt_slot])

    # --- CANONICAL ORDER (FROZEN, SPEC §5): ships DESC, src id ASC, tgt id ASC
    launches.sort(key=lambda l: (-l[0], l[1], l[2]))

    # --- emit label seq, computing the log-fraction u against the RUNNING
    #     garrison (the same way the decoder will at deploy) -------------------
    tgt_src, tgt_tgt, tgt_u = [], [], []
    run_garr = garr.copy()
    inv_min = LOG_FRAC_MIN  # frac = exp(LOG_FRAC_MIN*(1-u)) -> u = 1 - log(frac)/LOG_FRAC_MIN
    for ships, _spid, _tpid, ss, ts in launches:
        avail = run_garr[ss]
        if avail < 2.0:
            continue  # ran out this turn -> the engine would have dropped it
        eff = min(ships, int(avail))
        frac = max(1e-6, min(1.0, eff / max(1.0, avail)))
        # invert the log-fraction map -> u target in [0,1]
        u = 1.0 - (math.log(frac) / inv_min)
        u = float(min(1.0, max(0.0, u)))
        tgt_src.append(int(ss))
        tgt_tgt.append(int(ts))
        tgt_u.append(u)
        run_garr[ss] = avail - eff
        if len(tgt_src) >= MAX_LAUNCHES_PER_TURN:
            break

    is_launch = len(tgt_src) > 0
    # terminal STOP step
    tgt_src.append(STOP_INDEX)
    tgt_tgt.append(0)
    tgt_u.append(0.0)
    return tgt_src, tgt_tgt, tgt_u, len(tgt_src), is_launch


# ===========================================================================
# rotation augmentation (Jake set, S2/S9) — pre-rotate the RAW obs so featurize
# re-derives a consistent theta. Whole-board rigid rotation; NEVER mirror.
# ===========================================================================
def _rotate_obs(obs, beta):
    """Return a deep-ish copy of obs with every position/heading rigidly rotated
    by `beta` about the sun center. angular_velocity is UNCHANGED (rotation
    preserves spin). This is the ONLY augmentation; mirrors are forbidden."""
    cb, sb = math.cos(beta), math.sin(beta)

    def rot_xy(x, y):
        dx, dy = x - CENTER, y - CENTER
        return (CENTER + cb * dx - sb * dy, CENTER + sb * dx + cb * dy)

    out = dict(obs)
    # planets [id,owner,x,y,r,ships,prod]
    if obs.get("planets"):
        np_ = []
        for p in obs["planets"]:
            if p is None:
                np_.append(p); continue
            q = list(p)
            q[2], q[3] = rot_xy(float(p[2]), float(p[3]))
            np_.append(q)
        out["planets"] = np_
    # initial_planets (home-angle derivation rotates with the board)
    if obs.get("initial_planets"):
        ip = []
        for p in obs["initial_planets"]:
            if p is None:
                ip.append(p); continue
            q = list(p)
            q[2], q[3] = rot_xy(float(p[2]), float(p[3]))
            ip.append(q)
        out["initial_planets"] = ip
    # fleets [id,owner,x,y,angle,from,ships] — rotate pos AND heading
    if obs.get("fleets"):
        nf = []
        for f in obs["fleets"]:
            if f is None:
                nf.append(f); continue
            q = list(f)
            q[2], q[3] = rot_xy(float(f[2]), float(f[3]))
            q[4] = (float(f[4]) + beta + math.pi) % (2 * math.pi) - math.pi
            nf.append(q)
        out["fleets"] = nf
    return out


def _rotate_action(action, beta):
    """Rotate a recorded action's launch angles by `beta` (positions are planet
    ids, untouched). Keeps the (obs, action) pair physically consistent."""
    if not action:
        return action
    out = []
    for row in action:
        if not row or len(row) < 3:
            out.append(row); continue
        a = (float(row[1]) + beta + math.pi) % (2 * math.pi) - math.pi
        out.append([row[0], a, row[2]])
    return out


def _aug_betas(n_players, factor, rng):
    """Augmentation rotation angles for one sample (S2 ~x2.7). The board has an
    n_players-fold spawn-ring symmetry; we draw `factor` total copies (incl. the
    identity) as k*(2*pi/n_players) + small jitter. NEVER a reflection."""
    base = 2.0 * math.pi / max(1, n_players)
    # int(factor), NOT round(factor): round(2.7)->3 would give 2 guaranteed extra
    # copies and THEN add the 0.7 fractional copy again (mean 3.7). int(2.7)->2 ->
    # 1 guaranteed extra + 0.7 prob extra + identity = mean 2.7 total (verified).
    n_extra = max(0, int(factor) - 1)
    # decide fractional extra copy probabilistically so the mean multiplier ~factor
    if rng.random() < (factor - int(factor)):
        n_extra += 1
    betas = [0.0]  # identity copy always kept
    ks = list(range(1, n_players))
    rng.shuffle(ks)
    for j in range(n_extra):
        k = ks[j % len(ks)] if ks else 0
        jitter = (rng.random() - 0.5) * (base * 0.15)  # +-7.5% of a sector
        betas.append(k * base + jitter)
    return betas


# ===========================================================================
# per-file worker — parse ONE replay JSON into a list of encoded samples
# ===========================================================================
def _featurize_and_label(obs, seat, action, n_players=None):
    """Featurize one (obs, seat) and encode its action into labels. Returns the
    per-row record dict, or None if the obs has no planets.

    n_players : authoritative seat count (len(steps[0]) from the replay). Passed
    through to the featurizer and state so the canonical enemy ordering /
    is_2p/is_4p flags are exact, even when seats 2/3 are eliminated (which makes
    the owner heuristic mislabel a 4p board as 2p)."""
    if not obs.get("planets"):
        return None
    feat = FT.featurize(obs, me=seat, use_fast=True, n_players=n_players)
    # reconstruct the canonical planet rows featurize used (same path, cheap):
    s = E.state_from_obs(obs, n_players=n_players)
    phi, _hid = FT._home_angle(obs, seat, s["planets"])
    theta = FT.CANON_HOME_ANGLE - phi
    planets_canon, _fl = FT._canonicalize(s["planets"], s["fleets"], theta)
    av = float(s["av"])

    tgt_src, tgt_tgt, tgt_u, seq_len, is_launch = encode_action(
        action, feat, planets_canon, av, theta)

    return {
        "planets": feat["planets"].astype(np.float16),
        "glob": feat["glob"].astype(np.float16),
        "mask_alive": feat["mask_alive"],
        "mask_src": feat["mask_src"],
        "mask_tgt": feat["mask_tgt"],
        "garrison": _garrison_vec(feat),
        "tgt_src": np.asarray(tgt_src, np.int16),
        "tgt_tgt": np.asarray(tgt_tgt, np.int16),
        "tgt_size_u": np.asarray(tgt_u, np.float16),
        "seq_len": int(seq_len),
        "is_launch": bool(is_launch),
        "n_players": int(s["n_players"]),
        "theta": float(theta),
    }


def _garrison_vec(feat):
    """Per-slot ship count (for the decode running-garrison) from the feature
    tensor: ships_log is col 20 -> ships = expm1(col20). Bit-faithful enough for
    the decode legality; the trainer doesn't need exactness here (labels carry
    the achieved fraction)."""
    g = np.zeros(MAX_P, np.float32)
    ships_log = feat["planets"][:, 20].astype(np.float32)
    g[:] = np.expm1(ships_log)
    g[~feat["mask_alive"]] = 0.0
    return g


def _parse_doc(d, ep_name, mode, team, jake_ids, aug, seed):
    """Parse ONE replay episode dict -> list of featurized+labelled record dicts.
    Shared by the *.json file worker and the *.tar.gz streamed-member worker."""
    steps = d.get("steps") or []
    if not steps:
        return []
    ep_id = str(d.get("id", ep_name))
    info = d.get("info") or {}
    team_names = info.get("TeamNames") or []   # one per seat
    n_agents = len(steps[0])

    # --- team / jake filtering: which seats to keep ----------------------
    if mode == "jake":
        keep_seats = set()
        if jake_ids is not None:
            if ep_id in jake_ids:
                keep_seats = set(range(n_agents))   # whole episode
        if team:
            for seat in range(n_agents):
                nm = team_names[seat] if seat < len(team_names) else None
                if nm == team:
                    keep_seats.add(seat)
        if not keep_seats:
            return []
    else:
        keep_seats = set(range(n_agents))   # ALL seats, no filter (S2)

    rng = np.random.RandomState((hash(ep_id) ^ seed) & 0x7FFFFFFF)
    recs = []
    for t, fr in enumerate(steps):
        for seat in keep_seats:
            if seat >= len(fr):
                continue
            cell = fr[seat]
            obs = cell.get("observation") or {}
            action = cell.get("action") or []
            if not obs.get("planets"):
                continue
            # Replay quirk: only seat0 carries a real `step`; non-seat0 frames
            # have step=None. The featurizer's clock/global features need it ->
            # backfill from the parent frame index. Copy so we never mutate the
            # shared obs (the jake-aug branch re-reads it).
            if obs.get("step") is None:
                obs = dict(obs); obs["step"] = t

            if mode == "jake" and aug and aug > 1.0:
                n_pl = len(steps[0])
                betas = _aug_betas(n_pl, aug, rng)
                for beta in betas:
                    if beta == 0.0:
                        ro, ra = obs, action
                    else:
                        ro = _rotate_obs(obs, beta)
                        ra = _rotate_action(action, beta)
                    r = _featurize_and_label(ro, seat, ra, n_players=n_agents)
                    if r is not None:
                        recs.append(r)
            else:
                r = _featurize_and_label(obs, seat, action, n_players=n_agents)
                if r is not None:
                    recs.append(r)
    return recs


def _parse_file(args):
    """File worker: args = (fpath, mode, team, jake_ids, aug, seed)."""
    fpath, mode, team, jake_ids, aug, seed = args
    try:
        with open(fpath) as fh:
            d = json.load(fh)
    except Exception:  # corrupt file -> skip, never crash the pool
        return []
    return _parse_doc(d, os.path.basename(fpath), mode, team, jake_ids, aug, seed)


def _parse_bytes(args):
    """tar.gz-member worker: args = (raw_bytes, ep_name, mode, team, jake_ids,
    aug, seed). Parses raw JSON bytes streamed straight out of a tarball (no
    on-disk extraction)."""
    raw, ep_name, mode, team, jake_ids, aug, seed = args
    try:
        d = json.loads(raw)
    except Exception:
        return []
    return _parse_doc(d, ep_name, mode, team, jake_ids, aug, seed)


def _iter_members(corpus_dir, limit_files=0):
    """Yield (ep_name, raw_json_bytes) for every episode in `corpus_dir`,
    transparently from EITHER a directory of *.json files OR a directory of
    *.tar.gz tarballs (the Kaggle daily dumps / HF `velocycle/orbit-wars-
    episodes` layout `episodes/<date>.tar.gz`). Tarballs are STREAMED member by
    member (mode 'r|gz') so the ~200GB uncompressed corpus is never extracted to
    disk. `limit_files` caps the number of episodes (0 = all) for smoke runs."""
    tarballs = sorted(glob.glob(os.path.join(corpus_dir, "*.tar.gz")))
    tarballs += sorted(glob.glob(os.path.join(corpus_dir, "episodes", "*.tar.gz")))
    tarballs += sorted(glob.glob(os.path.join(corpus_dir, "**", "*.tar.gz"),
                                 recursive=True))
    tarballs = sorted(set(tarballs))
    n = 0
    if tarballs:
        for tp in tarballs:
            try:
                tf = tarfile.open(tp, mode="r|gz")   # streaming, sequential
            except Exception:
                continue
            with tf:
                while True:
                    # a truncated / corrupt tarball must not kill a 200GB build
                    try:
                        m = tf.next()
                    except Exception:
                        break
                    if m is None:
                        break
                    if not (m.isfile() and m.name.endswith(".json")):
                        continue
                    f = tf.extractfile(m)
                    if f is None:
                        continue
                    try:
                        raw = f.read()
                    except Exception:
                        break
                    yield (os.path.basename(m.name), raw)
                    n += 1
                    if limit_files and n >= limit_files:
                        return
        return
    # fallback: a plain directory of already-extracted *.json episodes
    files = sorted(glob.glob(os.path.join(corpus_dir, "*.json")))
    if limit_files:
        files = files[:limit_files]
    for fp in files:
        try:
            with open(fp, "rb") as fh:
                yield (os.path.basename(fp), fh.read())
        except Exception:
            continue


# ===========================================================================
# shard writer — fixed-capacity memmapped .npy shards + manifest
# ===========================================================================
class ShardWriter:
    """Streams per-row records into fixed-capacity memmapped .npy shards. L_MAX
    is fixed up-front (L_CAP); shorter sequences are right-padded with STOP_INDEX
    on tgt_src / zeros elsewhere / False seq_mask."""

    FIELDS = [
        ("planets", np.float16, (MAX_P, N_PLANET_FEATS)),
        ("glob", np.float16, (N_GLOBAL_FEATS,)),
        ("mask_alive", np.bool_, (MAX_P,)),
        ("mask_src", np.bool_, (MAX_P,)),
        ("mask_tgt", np.bool_, (MAX_P,)),
        ("garrison", np.float32, (MAX_P,)),
        ("tgt_src", np.int16, (L_CAP,)),
        ("tgt_tgt", np.int16, (L_CAP,)),
        ("tgt_size_u", np.float16, (L_CAP,)),
        ("seq_mask", np.bool_, (L_CAP,)),
        ("seq_len", np.int16, ()),
        ("is_launch", np.bool_, ()),
        ("n_players", np.int8, ()),
        ("theta", np.float32, ()),
    ]

    def __init__(self, out_dir, rows_per_shard, meta):
        self.out = out_dir
        self.cap = rows_per_shard
        self.meta = meta
        os.makedirs(out_dir, exist_ok=True)
        self.shard_idx = -1
        self.row = 0
        self.total = 0
        self.n_launch = 0
        self.l_max_seen = 0
        self.shards = []
        self._mm = None
        self._new_shard()

    def _new_shard(self):
        if self._mm is not None:
            self._flush_shard()
        self.shard_idx += 1
        self.row = 0
        d = os.path.join(self.out, f"shard_{self.shard_idx:05d}")
        os.makedirs(d, exist_ok=True)
        self._dir = d
        self._mm = {}
        for name, dt, shp in self.FIELDS:
            path = os.path.join(d, f"{name}.npy")
            arr = np.lib.format.open_memmap(
                path, mode="w+", dtype=dt, shape=(self.cap,) + shp)
            self._mm[name] = arr

    def _flush_shard(self):
        for arr in self._mm.values():
            arr.flush()
        self.shards.append({"dir": os.path.basename(self._dir), "rows": self.row})

    def add(self, rec):
        if self.row >= self.cap:
            self._new_shard()
        i = self.row
        m = self._mm
        m["planets"][i] = rec["planets"]
        m["glob"][i] = rec["glob"]
        m["mask_alive"][i] = rec["mask_alive"]
        m["mask_src"][i] = rec["mask_src"]
        m["mask_tgt"][i] = rec["mask_tgt"]
        m["garrison"][i] = rec["garrison"]
        L = min(len(rec["tgt_src"]), L_CAP)
        # right-pad: tgt_src padded with STOP_INDEX, seq_mask False past L
        m["tgt_src"][i, :] = STOP_INDEX
        m["tgt_tgt"][i, :] = 0
        m["tgt_size_u"][i, :] = 0.0
        m["seq_mask"][i, :] = False
        m["tgt_src"][i, :L] = rec["tgt_src"][:L]
        m["tgt_tgt"][i, :L] = rec["tgt_tgt"][:L]
        m["tgt_size_u"][i, :L] = rec["tgt_size_u"][:L]
        m["seq_mask"][i, :L] = True
        m["seq_len"][i] = L
        m["is_launch"][i] = rec["is_launch"]
        m["n_players"][i] = rec["n_players"]
        m["theta"][i] = rec["theta"]
        self.row += 1
        self.total += 1
        if rec["is_launch"]:
            self.n_launch += 1
        self.l_max_seen = max(self.l_max_seen, L)

    def close(self):
        self._flush_shard()
        manifest = {
            "feat_version": FEAT_VERSION,
            "MAX_P": MAX_P,
            "n_planet_feats": N_PLANET_FEATS,
            "n_global_feats": N_GLOBAL_FEATS,
            "L_CAP": L_CAP,
            "l_max_seen": int(self.l_max_seen),
            "rows_per_shard": self.cap,
            "total_rows": int(self.total),
            "n_launch_rows": int(self.n_launch),
            "n_noop_rows": int(self.total - self.n_launch),
            "stop_index": int(STOP_INDEX),
            "log_frac_min": float(LOG_FRAC_MIN),
            "shards": self.shards,
            **self.meta,
        }
        with open(os.path.join(self.out, "manifest.json"), "w") as fh:
            json.dump(manifest, fh, indent=2)
        return manifest


# ===========================================================================
# build driver (shared by build / build-jake)
# ===========================================================================
def _build(intel, out, mode, team, jake_ids_path, aug, workers,
           rows_per_shard, seed, limit_files):
    jake_ids = None
    if jake_ids_path:
        with open(jake_ids_path) as fh:
            jake_ids = set(l.strip() for l in fh if l.strip())

    if os.path.isdir(out):
        # fresh build -> clear prior shards (manifest is the source of truth)
        shutil.rmtree(out)
    os.makedirs(out, exist_ok=True)

    meta = {
        "mode": mode, "intel": intel, "team": team,
        "jake_ids": jake_ids_path, "aug": aug, "seed": seed,
    }
    writer = ShardWriter(out, rows_per_shard, meta)

    # Stream episodes from *.json OR *.tar.gz and featurize in a BOUNDED pool so
    # memory stays flat regardless of corpus size (200GB tar.gz dumps are fine):
    # at most `maxq` episodes are decompressed + in flight at once.
    members = _iter_members(intel, limit_files)
    t0 = time.time()
    done = 0
    maxq = max(4, workers * 3)
    exhausted = False
    print(f"[build] mode={mode} intel={intel} workers={workers} out={out} "
          f"(streaming; *.tar.gz auto-detected, no extraction)")
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        inflight = collections.deque()

        def _fill():
            nonlocal exhausted
            while len(inflight) < maxq and not exhausted:
                try:
                    ep_name, raw = next(members)
                except StopIteration:
                    exhausted = True
                    break
                inflight.append(pool.apply_async(
                    _parse_bytes,
                    ((raw, ep_name, mode, team, jake_ids, aug, seed),)))

        _fill()
        if not inflight:
            print(f"[build] no episodes in {intel} "
                  f"(looked for *.json and *.tar.gz)")
            return
        while inflight:
            res = inflight.popleft()
            try:
                recs = res.get()
            except Exception:
                recs = []
            for r in recs:
                writer.add(r)
            done += 1
            _fill()
            if done % 200 == 0:
                el = time.time() - t0
                rate = writer.total / max(1e-6, el)
                print(f"  episodes={done:,} rows={writer.total:,} "
                      f"launch={writer.n_launch:,} "
                      f"noop={writer.total-writer.n_launch:,} "
                      f"{rate:.0f} rows/s  {el:.0f}s", flush=True)

    man = writer.close()
    _print_build_report(man, out)


def _print_build_report(man, out):
    total = man["total_rows"]
    nl = man["n_launch_rows"]
    nn = man["n_noop_rows"]
    # measure shard sizes on disk
    tot_bytes = 0
    for sh in man["shards"]:
        d = os.path.join(out, sh["dir"])
        for fn in os.listdir(d):
            tot_bytes += os.path.getsize(os.path.join(d, fn))
    gb = tot_bytes / 1e9
    print("=" * 70)
    print(f"BUILD DONE -> {out}")
    print(f"  rows total        : {total:,}")
    print(f"  launch turns      : {nl:,}  ({100.0*nl/max(1,total):.1f}%)")
    print(f"  do-nothing turns  : {nn:,}  ({100.0*nn/max(1,total):.1f}%)")
    print(f"  shards            : {len(man['shards'])} "
          f"(cap {man['rows_per_shard']:,} rows each)")
    print(f"  L_CAP / l_max     : {man['L_CAP']} / {man['l_max_seen']}")
    print(f"  on-disk size      : {gb:.2f} GB")
    print(f"  feat_version      : {man['feat_version']}")
    print(f"  launch upweight   : exposed at train time via "
          f"DataLoader(launch_weight=...) -> sample_w (default 8.0)")
    print("=" * 70)


# ===========================================================================
# torch Dataset / DataLoader — yields padded batches matching model.py
# ===========================================================================
def _import_torch():
    import torch  # noqa
    from torch.utils.data import Dataset, DataLoader  # noqa
    return torch, Dataset, DataLoader


class Enc2DecShardDataset:
    """Memory-mapped view over all shards. __getitem__ returns one row as numpy
    (collate upcasts + pads). The whole corpus is memmapped, so RAM stays flat
    regardless of corpus size.

    Defined at MODULE scope (not inside build_dataset) so a DataLoader with
    num_workers>0 can PICKLE it to its worker processes — a local class can't be
    pickled (S10-adjacent trap: workers silently fail to spawn). Memmaps are NOT
    pickled with the object; they are (lazily) re-opened per worker via
    `_ensure_open`, so each worker maps the files itself.

    `torch.utils.data.Dataset` is mixed in dynamically in build_dataset() so the
    build/stats subcommands run without torch installed."""

    def __init__(self, shard_dir):
        with open(os.path.join(shard_dir, "manifest.json")) as fh:
            self.man = json.load(fh)
        if self.man["feat_version"] != FEAT_VERSION:
            raise RuntimeError(
                f"shard feat_version {self.man['feat_version']} != code "
                f"{FEAT_VERSION} (S10 trap — refusing to train)")
        self.dir = shard_dir
        self.offsets = [0]
        for sh in self.man["shards"]:
            self.offsets.append(self.offsets[-1] + sh["rows"])
        self.n = self.offsets[-1]
        self.shards = None             # opened lazily (per worker process)

    def _ensure_open(self):
        if self.shards is not None:
            return
        self.shards = []
        for sh in self.man["shards"]:
            d = os.path.join(self.dir, sh["dir"])
            mm = {}
            for name, _dt, _shp in ShardWriter.FIELDS:
                mm[name] = np.load(os.path.join(d, f"{name}.npy"), mmap_mode="r")
            self.shards.append((mm, sh["rows"]))

    def __getstate__(self):
        # drop the (unpicklable) memmaps; workers reopen via _ensure_open
        st = self.__dict__.copy()
        st["shards"] = None
        return st

    def __len__(self):
        return self.n

    def _locate(self, idx):
        for si in range(len(self.offsets) - 1):
            if idx < self.offsets[si + 1]:
                return si, idx - self.offsets[si]
        raise IndexError(idx)

    def __getitem__(self, idx):
        self._ensure_open()
        si, r = self._locate(idx)
        mm, _rows = self.shards[si]
        L = int(mm["seq_len"][r])
        L = max(1, L)
        return {
            "planets": np.asarray(mm["planets"][r], np.float32),
            "glob": np.asarray(mm["glob"][r], np.float32),
            "mask_alive": np.asarray(mm["mask_alive"][r], np.bool_),
            "mask_src": np.asarray(mm["mask_src"][r], np.bool_),
            "mask_tgt": np.asarray(mm["mask_tgt"][r], np.bool_),
            "garrison": np.asarray(mm["garrison"][r], np.float32),
            "tgt_src": np.asarray(mm["tgt_src"][r, :L], np.int64),
            "tgt_tgt": np.asarray(mm["tgt_tgt"][r, :L], np.int64),
            "tgt_size_u": np.asarray(mm["tgt_size_u"][r, :L], np.float32),
            "seq_mask": np.asarray(mm["seq_mask"][r, :L], np.bool_),
            "seq_len": L,
            "is_launch": bool(mm["is_launch"][r]),
            "n_players": int(mm["n_players"][r]),
        }


# A module-level subclass that ALSO inherits torch.utils.data.Dataset, built
# lazily and cached. It is defined at module scope (set into globals) so it is
# picklable for DataLoader workers — a local/closure class is not. torch is only
# imported when a dataset is actually requested, so build/stats need no torch.
_TorchShardDataset = None


def _get_torch_dataset_cls():
    global _TorchShardDataset
    if _TorchShardDataset is None:
        _, Dataset, _ = _import_torch()

        class TorchShardDataset(Enc2DecShardDataset, Dataset):
            pass

        TorchShardDataset.__module__ = __name__
        TorchShardDataset.__qualname__ = "TorchShardDataset"
        globals()["TorchShardDataset"] = TorchShardDataset   # picklable by name
        _TorchShardDataset = TorchShardDataset
    return _TorchShardDataset


def build_dataset(shard_dir):
    """Return a (Dataset-subclass) shard dataset over a built shard directory.
    Lazy torch import so build/stats run without torch; the returned class is
    module-level and picklable for DataLoader workers (num_workers>0)."""
    cls = _get_torch_dataset_cls()
    return cls(shard_dir)


class Collator:
    """Module-level (PICKLABLE) collate callable: pads label sequences to the
    batch max and emits the per-row `sample_w` (launch_weight on launch turns,
    1.0 on do-nothing). Defined at module scope so a DataLoader with
    num_workers>0 can pickle it to its worker processes (a closure cannot be
    pickled under the spawn/forkserver start methods).

    `launch_weight` is THE S5 imbalance knob — the single tunable way launch-turn
    upweighting is exposed. Never frozen into the shards."""

    def __init__(self, launch_weight=8.0):
        self.launch_weight = float(launch_weight)

    def __call__(self, batch):
        import torch  # local import: workers import torch themselves
        B = len(batch)
        L = max(b["seq_len"] for b in batch)
        planets = torch.from_numpy(np.stack([b["planets"] for b in batch]))
        glob = torch.from_numpy(np.stack([b["glob"] for b in batch]))
        mask_alive = torch.from_numpy(np.stack([b["mask_alive"] for b in batch]))
        mask_src = torch.from_numpy(np.stack([b["mask_src"] for b in batch]))
        mask_tgt = torch.from_numpy(np.stack([b["mask_tgt"] for b in batch]))
        garrison = torch.from_numpy(np.stack([b["garrison"] for b in batch]))

        tgt_src = np.full((B, L), STOP_INDEX, np.int64)
        tgt_tgt = np.zeros((B, L), np.int64)
        tgt_u = np.zeros((B, L), np.float32)
        seq_mask = np.zeros((B, L), bool)
        for bi, b in enumerate(batch):
            l = b["seq_len"]
            tgt_src[bi, :l] = b["tgt_src"]
            tgt_tgt[bi, :l] = b["tgt_tgt"]
            tgt_u[bi, :l] = b["tgt_size_u"]
            seq_mask[bi, :l] = b["seq_mask"]
        is_launch = np.array([b["is_launch"] for b in batch], bool)
        sample_w = np.where(is_launch, np.float32(self.launch_weight),
                            np.float32(1.0)).astype(np.float32)
        n_players = np.array([b["n_players"] for b in batch], np.int64)

        return {
            "planets": planets,
            "glob": glob,
            "mask_alive": mask_alive,
            "mask_src": mask_src,
            "mask_tgt": mask_tgt,
            "garrison": garrison,
            "tgt_src": torch.from_numpy(tgt_src),
            "tgt_tgt": torch.from_numpy(tgt_tgt),
            "tgt_size_u": torch.from_numpy(tgt_u),
            "seq_mask": torch.from_numpy(seq_mask),
            "is_launch": torch.from_numpy(is_launch),
            "sample_w": torch.from_numpy(sample_w),
            "n_players": torch.from_numpy(n_players),
        }


def make_collate(launch_weight=8.0):
    """Return a PICKLABLE collate callable (Collator) — see Collator. The S5
    launch upweight flows through `sample_w`."""
    return Collator(launch_weight)


def make_dataloader(shard_dir, batch_size=2048, launch_weight=8.0,
                    shuffle=True, num_workers=8, drop_last=True,
                    sampler=None):
    """Build a DataLoader yielding the batch dict documented at the top of this
    module. `launch_weight` flows into `sample_w` (the S5 upweighting knob).
    Pass a DistributedSampler in `sampler` for DDP (then shuffle must be None)."""
    torch, _, DataLoader = _import_torch()
    ds = build_dataset(shard_dir)
    collate = make_collate(launch_weight)
    return DataLoader(
        ds, batch_size=batch_size,
        shuffle=(shuffle if sampler is None else False),
        sampler=sampler, num_workers=num_workers, drop_last=drop_last,
        collate_fn=collate, pin_memory=True, persistent_workers=(num_workers > 0),
    )


# ===========================================================================
# stats subcommand — corpus survey (no shards written)
# ===========================================================================
def _stats_doc(d):
    """Lightweight per-episode stats (no featurization): seat-turn count, launch
    vs no-op, launch-count histogram, team names."""
    steps = d.get("steps") or []
    if not steps:
        return None
    n_agents = len(steps[0])
    info = d.get("info") or {}
    teams = info.get("TeamNames") or []
    rows = launch = 0
    nlh = {}
    for fr in steps:
        for seat in range(min(n_agents, len(fr))):
            obs = fr[seat].get("observation") or {}
            if not obs.get("planets"):
                continue
            rows += 1
            a = fr[seat].get("action") or []
            nl = len([r for r in a if r and len(r) >= 3 and r[2] > 0])
            if nl > 0:
                launch += 1
            nlh[nl] = nlh.get(nl, 0) + 1
    return (rows, launch, nlh, n_agents, tuple(teams))


def _stats_bytes(args):
    raw = args
    try:
        d = json.loads(raw)
    except Exception:
        return None
    return _stats_doc(d)


def _stats(intel, workers, limit_files):
    members = _iter_members(intel, limit_files)
    rows = launch = 0
    nlh = {}
    fmt = {2: 0, 4: 0}
    team_files = {}
    t0 = time.time()
    maxq = max(4, workers * 3)
    seen = 0
    exhausted = False
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        inflight = collections.deque()

        def _fill():
            nonlocal exhausted
            while len(inflight) < maxq and not exhausted:
                try:
                    _name, raw = next(members)
                except StopIteration:
                    exhausted = True
                    break
                inflight.append(pool.apply_async(_stats_bytes, (raw,)))

        _fill()
        if not inflight:
            print(f"[stats] no episodes in {intel} "
                  f"(looked for *.json and *.tar.gz)")
            return
        while inflight:
            res = inflight.popleft()
            try:
                r = res.get()
            except Exception:
                r = None
            _fill()
            seen += 1
            if r is None:
                continue
            rr, l, h, na, teams = r
            rows += rr; launch += l
            fmt[na] = fmt.get(na, 0) + 1
            for k, v in h.items():
                nlh[k] = nlh.get(k, 0) + v
            for tn in teams:
                team_files[tn] = team_files.get(tn, 0) + 1
            if seen % 500 == 0:
                print(f"  scanned {seen:,} episodes rows={rows:,} "
                      f"{time.time()-t0:.0f}s", flush=True)
    noop = rows - launch
    print("=" * 70)
    print(f"STATS  intel={intel}")
    print(f"  episodes            : {seen:,}  "
          f"(2p={fmt.get(2,0)} 4p={fmt.get(4,0)})")
    print(f"  total seat-turns    : {rows:,}")
    print(f"  launch turns        : {launch:,}  ({100.0*launch/max(1,rows):.1f}%)")
    print(f"  do-nothing turns    : {noop:,}  ({100.0*noop/max(1,rows):.1f}%)")
    print(f"  -> ~{rows:,} BC samples (no aug); ~x2.7 for the Jake set")
    top = sorted(nlh.items())[:9]
    print(f"  launch-count hist   : "
          + "  ".join(f"{k}:{v:,}" for k, v in top))
    print(f"  upweight target     : launch turns are the minority "
          f"({100.0*launch/max(1,rows):.1f}%) -> set DataLoader launch_weight "
          f"~ noop/launch = {noop/max(1,launch):.1f}")
    tt = sorted(team_files.items(), key=lambda x: -x[1])[:15]
    print(f"  top teams (by episode appearances; pick --team for Jake from here):")
    for nm, c in tt:
        print(f"      {c:5d}  {nm}")
    print("=" * 70)


# ===========================================================================
# __main__ — subcommands build / build-jake / stats
# ===========================================================================
def main():
    ap = argparse.ArgumentParser(
        description="enc2dec data pipeline (S2). Subcommands: build / build-jake / stats")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("--intel", type=str, default=DEFAULT_INTEL,
                       help="corpus dir: either *.json episodes OR *.tar.gz "
                            "dumps (auto-detected, streamed without extraction). "
                            "Point at the HF velocycle/orbit-wars-episodes "
                            "download dir, e.g. /data/velo-episodes")
        p.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 4)))
        p.add_argument("--limit_files", type=int, default=0,
                       help="cap files (0 = all); for a quick smoke build")
        p.add_argument("--seed", type=int, default=0)

    pb = sub.add_parser("build", help="full top-20 BC corpus -> shards (no filter)")
    common(pb)
    pb.add_argument("--out", type=str, required=True)
    pb.add_argument("--rows_per_shard", type=int, default=500_000)

    pj = sub.add_parser("build-jake", help="team-#2 finetune set + rotation aug")
    common(pj)
    pj.add_argument("--out", type=str, required=True)
    pj.add_argument("--rows_per_shard", type=int, default=200_000)
    pj.add_argument("--team", type=str, default="Jake Will",
                    help="TeamNames[seat] to keep (default 'Jake Will')")
    pj.add_argument("--jake-ids", dest="jake_ids", type=str, default=None,
                    help="file of episode ids (one per line) to keep entirely; "
                         "use when the team name is absent from the JSON")
    pj.add_argument("--aug", type=float, default=2.7,
                    help="rotation-augmentation multiplier (~x2.7, NEVER mirror)")

    ps = sub.add_parser("stats", help="corpus survey (row count, launch/no-op split)")
    common(ps)

    args = ap.parse_args()

    if args.cmd == "build":
        _build(args.intel, args.out, mode="full", team=None, jake_ids_path=None,
               aug=1.0, workers=args.workers, rows_per_shard=args.rows_per_shard,
               seed=args.seed, limit_files=args.limit_files)
    elif args.cmd == "build-jake":
        if not args.team and not args.jake_ids:
            ap.error("build-jake needs --team or --jake-ids")
        _build(args.intel, args.out, mode="jake", team=args.team,
               jake_ids_path=args.jake_ids, aug=args.aug, workers=args.workers,
               rows_per_shard=args.rows_per_shard, seed=args.seed,
               limit_files=args.limit_files)
    elif args.cmd == "stats":
        _stats(args.intel, args.workers, args.limit_files)


if __name__ == "__main__":
    main()
