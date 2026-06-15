"""
Orbit Wars local self-play CV harness.

Runs head-to-head matches on the exact competition engine across many seeds,
both player-seats swapped for fairness, and reports win-rate + score margin.
Supports 2p and 4p. Agents are given as kaggle_environments-compatible specs:
a callable, a builtin name ("random"/"starter"), or a path to a .py file
exposing `agent(obs)`.

Usage:
    python harness.py                      # smoke test: starter vs random
    from harness import duel
    duel(A, B, n=50, players=2)
"""
import sys, os, time, math, argparse
import warnings
warnings.filterwarnings("ignore")

# silence the env-loader banner
import contextlib, io
with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
    from kaggle_environments import make


def _run_one(specs, seed, players):
    """Run a single game. Returns (rewards list, final_scores list, n_steps)."""
    env = make("orbit_wars", configuration={"seed": seed}, debug=False)
    env.run(specs)
    final = env.steps[-1]
    rewards = [s.reward for s in final]
    # recompute final scores from the last observation (rewards are just +1/-1)
    obs = final[0].observation
    scores = [0] * players
    for p in obs["planets"]:
        if p[1] != -1:
            scores[p[1]] += p[5]
    for f in obs["fleets"]:
        scores[f[1]] += f[6]
    return rewards, scores, len(env.steps)


def duel(A, B, n=40, players=2, verbose=True, base_seed=1000):
    """A vs B over n games (2p), seats swapped each game for fairness.
    Returns dict with A's win-rate (ties count 0.5), avg score margin, etc."""
    assert players in (2, 4)
    a_wins = a_ties = a_losses = 0.0
    margins = []
    steps_list = []
    crashes = 0
    t0 = time.perf_counter()
    for g in range(n):
        seed = base_seed + g
        # swap seats: even games A=seat0, odd games A=seat1
        a_seat = g % players
        if players == 2:
            specs = [A, B] if a_seat == 0 else [B, A]
        else:  # 4p: A in one seat, B fills the rest
            specs = [B, B, B, B]
            specs[a_seat] = A
        try:
            rewards, scores, nsteps = _run_one(specs, seed, players)
        except Exception as e:
            crashes += 1
            if verbose:
                print(f"  game {g} CRASH: {type(e).__name__}: {e}")
            continue
        steps_list.append(nsteps)
        a_r = rewards[a_seat]
        b_best = max(rewards[i] for i in range(players) if i != a_seat)
        a_score = scores[a_seat]
        b_best_score = max(scores[i] for i in range(players) if i != a_seat)
        margins.append(a_score - b_best_score)
        if a_r > b_best:
            a_wins += 1
        elif a_r == b_best:
            a_ties += 1
        else:
            a_losses += 1
    played = a_wins + a_ties + a_losses
    wr = (a_wins + 0.5 * a_ties) / played if played else float("nan")
    res = {
        "winrate": wr, "wins": a_wins, "ties": a_ties, "losses": a_losses,
        "avg_margin": sum(margins) / len(margins) if margins else float("nan"),
        "avg_steps": sum(steps_list) / len(steps_list) if steps_list else float("nan"),
        "crashes": crashes, "n": n, "players": players,
        "secs": time.perf_counter() - t0,
    }
    if verbose:
        print(f"  WR={wr:.3f}  W/T/L={a_wins:.0f}/{a_ties:.0f}/{a_losses:.0f}  "
              f"margin={res['avg_margin']:+.1f}  steps={res['avg_steps']:.0f}  "
              f"crashes={crashes}  {res['secs']:.1f}s ({res['secs']/max(1,played):.2f}s/game)")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=20)
    args = ap.parse_args()
    print("SMOKE TEST: starter vs random (2p) — starter should dominate")
    duel("starter", "random", n=args.n, players=2)
    print("SMOKE TEST: starter vs random (4p)")
    duel("starter", "random", n=args.n, players=4)
