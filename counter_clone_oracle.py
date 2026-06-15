"""COUNTER-CLONE ORACLE FLIP-RATE STUDY (parallel, 1-thread workers).

Deterministic, paired sizing experiment for lose-gated counter-clone search.

Both seats = producer_v2s planner (the V2 clone). Mirror games played in sim.py
(comet-free, deterministic). For every game seat0 LOSES, at checkpoints t in
CHECKPOINTS we generate K alternative WHOLE producer plans for seat0 (producer
re-run under config variants) and roll each branch forward to game end with the
bit-exact engine, opponent = the exact same v2s policy seat1 ran (deterministic
-> its future is exactly reproducible). Measured: % of lost games where >=1
alternative branch flips seat0 to a WIN. Deterministic + paired => no gate
noise. KILL: flip-rate < 15%.

  .venv/bin/python counter_clone_oracle.py <n_games> <seed_base> [out.json] [jobs] [mode]
  mode: oneturn (default) = branch deviates ONLY at the checkpoint turn, then
        reverts to base. full = branch uses variant cfg for all remaining turns.
"""
from __future__ import annotations
import os, sys, json, copy, time, dataclasses
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
PROD = os.path.join(HERE, "submissions", "producer_v2s")

MAX_STEPS = 498        # real env terminates at step >= episodeSteps(500) - 2
NUM_AGENTS = 2
CHECKPOINTS = [80, 160]   # 80 = mirror still symmetric (even); 160 = symmetry broken (behind)


def _init():
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    import warnings; warnings.filterwarnings("ignore")


# globals filled lazily inside each worker
_G = {}


def _load():
    if _G:
        return _G
    sys.path.insert(0, HERE); sys.path.insert(0, PROD)
    import torch
    torch.set_grad_enabled(False); torch.set_num_threads(1)
    import sim as S
    import main as pm
    from orbit_lite.adapter import single_obs_to_tensor, sparse_action_row_to_moves
    BASE = pm.ProducerLiteConfig()
    def c(**kw): return dataclasses.replace(BASE, **kw)
    VARIANTS = {
        "base":       BASE,
        "mean4p":     pm.CONFIG_4P,
        "aggro":      c(reinforce_size_beta=0.66, min_ships_to_launch=1.2,
                        max_offensive_targets=24, roi_threshold=0.9),
        "hyperaggro": c(reinforce_size_beta=0.0, min_ships_to_launch=1.2,
                        max_offensive_targets=36, max_waves_per_turn=12, roi_threshold=0.5),
        "defensive":  c(reinforce_size_beta=6.6, max_defensive_targets=6,
                        max_regroup_time=14.0, min_ships_to_launch=8.0),
        "ot16":       c(max_offensive_targets=16),
        "widesrc":    c(max_sources_per_lane=18, max_waves_per_turn=12),
    }
    _G.update(S=S, pm=pm, sot=single_obs_to_tensor, sam=sparse_action_row_to_moves,
              BASE=BASE, VARIANTS=VARIANTS, torch=torch)
    return _G


def _obs(state, pid):
    return {"planets": [list(p) for p in state["planets"]],
            "fleets": [list(f) for f in state["fleets"]],
            "initial_planets": [list(p) for p in state["initial_planets"]],
            "comets": state["comets"], "comet_planet_ids": list(state["comet_planet_ids"]),
            "angular_velocity": state["angular_velocity"], "next_fleet_id": state["next_fleet_id"],
            "step": state["step"], "player": pid, "episode_steps": MAX_STEPS}


def _plan(g, state, pid, cfg, mem):
    o = _obs(state, pid)
    ot = g["sot"](o, player_id=pid)
    row = g["pm"].run_turn(ot, config=cfg, player_count=NUM_AGENTS, memory=mem)
    return g["sam"](row, o, player_id=pid)


def _elim(state, pl):
    return not (any(p[1] == pl for p in state["planets"]) or any(f[1] == pl for f in state["fleets"]))


def _winner(sc):
    """seat0 env reward: +1 iff score[0]==max and max>0 (ties at max all win);
    0 reserved for the all-zero degenerate; -1 = loss. Matches orbit_wars.py."""
    mx = max(sc)
    if mx <= 0:
        return 0
    return 1 if sc[0] == mx else -1


def _initial_state(g, seed):
    import contextlib, io
    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
        from kaggle_environments import make
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.reset(NUM_AGENTS)
    return g["S"].state_from_obs(env.steps[0][0]["observation"])


def _play_mirror(g, seed, record):
    state = _initial_state(g, seed)
    m0, m1 = g["pm"].ProducerLiteMemory(), g["pm"].ProducerLiteMemory()
    snaps = {}
    margin_at = {}   # cp -> score[0]-score[1] BEFORE turn cp (negative => seat0 behind)
    rec = set(record)
    last_t = 0
    for t in range(MAX_STEPS):
        if t in rec:
            snaps[t] = copy.deepcopy(state)
            sc = g["S"].score(state, NUM_AGENTS)
            margin_at[t] = round(sc[0] - sc[1], 2)
        a0 = _plan(g, state, 0, g["BASE"], m0)
        a1 = _plan(g, state, 1, g["BASE"], m1)
        g["S"].step(state, [a0, a1], NUM_AGENTS)
        last_t = t
        if _elim(state, 0) or _elim(state, 1):
            break
    return g["S"].score(state, NUM_AGENTS), snaps, last_t, margin_at


ROLLOUT_CAP = 200      # turns past the checkpoint; base loss snowballs by ~+100t


def _rollout(g, snap, t0, cfg, oneturn):
    state = copy.deepcopy(snap)
    m0, m1 = g["pm"].ProducerLiteMemory(), g["pm"].ProducerLiteMemory()
    end = min(MAX_STEPS, t0 + ROLLOUT_CAP)
    for t in range(t0, end):
        c0 = cfg if (t == t0 or not oneturn) else g["BASE"]
        a0 = _plan(g, state, 0, c0, m0)
        a1 = _plan(g, state, 1, g["BASE"], m1)
        g["S"].step(state, [a0, a1], NUM_AGENTS)
        if _elim(state, 0) or _elim(state, 1):
            break
    # If not eliminated by the cap, settle by current ship-mass (env would do the
    # same at step>=498). A still-symmetric stalemate => seat0 ties-at-max => win,
    # but that's vanishingly rare post-checkpoint; recorded as the mass winner.
    return _winner(g["S"].score(state, NUM_AGENTS))


def _one_game(args):
    seed, oneturn = args
    g = _load()
    sc, snaps, term_t, margin_at = _play_mirror(g, seed, CHECKPOINTS)
    res = _winner(sc)
    out = {"seed": seed, "score": [round(sc[0], 1), round(sc[1], 1)],
           "result": res, "term_t": term_t, "margin_at": margin_at}
    if res == -1:
        bf = {}
        per_cp = {}
        base_ok = {}
        for ck in CHECKPOINTS:
            if ck not in snaps or ck >= term_t:
                continue
            base_ok[ck] = (_rollout(g, snaps[ck], ck, g["BASE"], oneturn) == -1)
            flips = []
            for b in g["VARIANTS"]:
                if b == "base":
                    continue
                if _rollout(g, snaps[ck], ck, g["VARIANTS"][b], oneturn) == 1:
                    flips.append(b)
            per_cp[ck] = flips
            if flips:
                bf[ck] = flips
        out["branch_flips"] = bf
        out["per_cp"] = per_cp
        out["base_reproduces_loss"] = base_ok
    return out


def main():
    n_games = int(sys.argv[1]) if len(sys.argv) > 1 else 80
    seed_base = int(sys.argv[2]) if len(sys.argv) > 2 else 500000
    out_path = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "recon", "counter_clone_oracle.json")
    jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 18
    mode = sys.argv[5] if len(sys.argv) > 5 else "oneturn"
    oneturn = (mode == "oneturn")

    tasks = [(seed_base + i, oneturn) for i in range(n_games)]
    games = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=jobs, initializer=_init) as ex:
        for k, r in enumerate(ex.map(_one_game, tasks, chunksize=1)):
            games.append(r)
            if (k + 1) % 5 == 0:
                nl = sum(1 for x in games if x["result"] == -1)
                fl = sum(1 for x in games if x.get("branch_flips"))
                print(f"...{k+1}/{n_games}  L={nl} flipped={fl}  {time.time()-t0:.0f}s", flush=True)
                json.dump({"partial": True, "done": k + 1, "games": games},
                          open(out_path + ".partial", "w"))

    n_win = sum(1 for x in games if x["result"] == 1)
    n_tie = sum(1 for x in games if x["result"] == 0)
    n_loss = sum(1 for x in games if x["result"] == -1)
    flipped = sum(1 for x in games if x.get("branch_flips"))
    losses = [x for x in games if x["result"] == -1]
    BR = [b for b in ("mean4p", "aggro", "hyperaggro", "defensive", "ot16", "widesrc")]
    cp_lr = {ck: 0 for ck in CHECKPOINTS}     # losses reaching cp
    cp_any = {ck: 0 for ck in CHECKPOINTS}
    cp_base_loss = {ck: 0 for ck in CHECKPOINTS}
    br_tot = {b: 0 for b in BR}
    # split by whether seat0 was genuinely BEHIND (margin<-1) vs EVEN (|margin|<=1) at cp
    behind_lr = {ck: 0 for ck in CHECKPOINTS}; behind_any = {ck: 0 for ck in CHECKPOINTS}
    even_lr = {ck: 0 for ck in CHECKPOINTS}; even_any = {ck: 0 for ck in CHECKPOINTS}
    # games genuinely behind at the LAST reached checkpoint that flipped
    flipped_from_behind = 0
    for x in losses:
        marg = x.get("margin_at", {})
        any_behind_flip = False
        for ck in CHECKPOINTS:
            pc = x.get("per_cp", {})
            if ck not in pc:
                continue
            cp_lr[ck] += 1
            if x.get("base_reproduces_loss", {}).get(ck):
                cp_base_loss[ck] += 1
            m = marg.get(str(ck), marg.get(ck, 0.0))
            behind = m < -1.0
            if behind:
                behind_lr[ck] += 1
            elif abs(m) <= 1.0:
                even_lr[ck] += 1
            if pc[ck]:
                cp_any[ck] += 1
                if behind:
                    behind_any[ck] += 1; any_behind_flip = True
                elif abs(m) <= 1.0:
                    even_any[ck] += 1
            for b in pc[ck]:
                br_tot[b] += 1
        if any_behind_flip:
            flipped_from_behind += 1

    summary = {
        "n_games": n_games, "seed_base": seed_base, "mode": mode, "jobs": jobs,
        "checkpoints": CHECKPOINTS, "branches": BR,
        "n_win": n_win, "n_tie": n_tie, "n_loss": n_loss, "flipped_losses": flipped,
        "flip_rate_of_losses": round(flipped / max(n_loss, 1), 4),
        "flipped_from_behind": flipped_from_behind,
        "flip_rate_from_behind": round(flipped_from_behind / max(n_loss, 1), 4),
        "cp_losses_reaching": cp_lr, "cp_any_flip": cp_any, "cp_base_reproduces_loss": cp_base_loss,
        "cp_behind_lr": behind_lr, "cp_behind_any_flip": behind_any,
        "cp_even_lr": even_lr, "cp_even_any_flip": even_any,
        "branch_flip_totals": br_tot, "wall_s": round(time.time() - t0, 1),
    }
    json.dump({"summary": summary, "games": games}, open(out_path, "w"), indent=1)
    print("\n=== COUNTER-CLONE ORACLE ===")
    print(f"n={n_games} seed_base={seed_base} mode={mode}  W{n_win}/T{n_tie}/L{n_loss}  wall={summary['wall_s']}s")
    print(f"FLIP-RATE of losses (>=1 branch, any cp): {flipped}/{n_loss} = {summary['flip_rate_of_losses']:.1%}")
    print(f"FLIP-RATE from BEHIND (margin<-1 at the flipping cp): {flipped_from_behind}/{n_loss} = {summary['flip_rate_from_behind']:.1%}  <-- THE REAL SIGNAL")
    print("sanity (base re-plan should REPRODUCE the loss, i.e. base_loss == losses_reaching):")
    for ck in CHECKPOINTS:
        print(f"  t={ck}: base_loss {cp_base_loss[ck]}/{cp_lr[ck]}   any_flip {cp_any[ck]}/{cp_lr[ck]} = {cp_any[ck]/max(cp_lr[ck],1):.1%}")
    print("flip split EVEN(|m|<=1) vs BEHIND(m<-1) at checkpoint:")
    for ck in CHECKPOINTS:
        print(f"  t={ck}: EVEN {even_any[ck]}/{even_lr[ck]}={even_any[ck]/max(even_lr[ck],1):.0%}  "
              f"BEHIND {behind_any[ck]}/{behind_lr[ck]}={behind_any[ck]/max(behind_lr[ck],1):.0%}")
    print("branch flip totals (cp-instances flipped to win):")
    for b in sorted(br_tot, key=lambda x: -br_tot[x]):
        print(f"  {b:12s} {br_tot[b]}")
    print("saved", out_path)


if __name__ == "__main__":
    main()
