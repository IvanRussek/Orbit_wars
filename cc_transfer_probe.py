"""Transfer/robustness probe for counter-clone flips.

Given a seed where seat0 loses the base mirror and a branch flips it at a
checkpoint, test whether the SAME branch still flips when the opponent is
PERTURBED (a near-clone, not bit-identical). If the flip survives opponent
perturbation, the edge is a genuine positional improvement; if it evaporates,
the flip was a knife-edge tie-break artifact that won't transfer to real
ladder clones (which may differ by a bit) or to the asymmetric ladder.

Perturbation = opponent seat1 runs a 1-knob-jittered config for its WHOLE game
(roi_threshold 1.5->1.49: an inert knob per memory, so a "true clone" in
strategy but a different bit-path), AND separately a real different opponent.

  .venv/bin/python cc_transfer_probe.py <seed> <checkpoint> <branch_name>
"""
import os, sys, dataclasses
os.environ["OMP_NUM_THREADS"] = "1"
import counter_clone_oracle as cc


def rollout_vs(g, snap, t0, cfg0, cfg1_opp, oneturn=True):
    import copy
    state = copy.deepcopy(snap)
    m0, m1 = g["pm"].ProducerLiteMemory(), g["pm"].ProducerLiteMemory()
    for t in range(t0, cc.MAX_STEPS):
        c0 = cfg0 if (t == t0 or not oneturn) else g["BASE"]
        a0 = cc._plan(g, state, 0, c0, m0)
        a1 = cc._plan(g, state, 1, cfg1_opp, m1)
        g["S"].step(state, [a0, a1], cc.NUM_AGENTS)
        if cc._elim(state, 0) or cc._elim(state, 1):
            break
    return cc._winner(g["S"].score(state, cc.NUM_AGENTS))


def main():
    seed = int(sys.argv[1]); ck = int(sys.argv[2]); branch = sys.argv[3]
    g = cc._load()
    sc, snaps, term, marg = cc._play_mirror(g, seed, [ck])
    print(f"base mirror: term={term} score={[round(x,1) for x in sc]} result={cc._winner(sc)} margin@{ck}={marg.get(ck)}")
    snap = snaps[ck]
    bcfg = g["VARIANTS"][branch]
    # 1. base opponent (exact clone) -- should match the study's flip
    r_clone = rollout_vs(g, snap, ck, bcfg, g["BASE"])
    # 2. opponent with inert-knob jitter (true-strategy clone, different bit-path)
    opp_jit = dataclasses.replace(g["BASE"], roi_threshold=1.49)
    r_jit = rollout_vs(g, snap, ck, bcfg, opp_jit)
    # 3. opponent = 4p-config producer (a non-identical producer variant)
    r_alt = rollout_vs(g, snap, ck, bcfg, g["VARIANTS"]["mean4p"])
    # control: base plan vs each opponent (does the loss persist?)
    b_clone = rollout_vs(g, snap, ck, g["BASE"], g["BASE"])
    b_jit = rollout_vs(g, snap, ck, g["BASE"], opp_jit)
    print(f"branch={branch} @t{ck}:")
    print(f"  vs exact-clone : base={b_clone:+d}  branch={r_clone:+d}  (flip={'YES' if r_clone==1 and b_clone==-1 else 'no'})")
    print(f"  vs inert-jitter: base={b_jit:+d}  branch={r_jit:+d}  (flip={'YES' if r_jit==1 and b_jit==-1 else 'no'})")
    print(f"  vs mean4p-opp  : branch={r_alt:+d}")


if __name__ == "__main__":
    main()
