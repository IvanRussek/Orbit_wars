"""
Coordinate-descent knob search over ProducerLiteConfig 2P defaults.

Variants = copies of the base main.py with regex-replaced dataclass defaults,
all sharing ONE orbit_lite package dir (byte-identical => sys.modules collision
across variants in the same process is harmless). Eval = parallel duels vs a
mirror-heavy pool (the actual 1200-1300 ladder distribution).

  python knob_search.py <base_dir> <work_dir> [--passes 2] [--jobs 40]
"""
import os, re, sys, json, time, shutil, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cv_tournament import tournament

# (field, [candidate values]) — base value implied by current best config
KNOBS = [
    ("roi_threshold",              [1.3, 1.7]),
    ("max_waves_per_turn",         [7, 8]),
    ("horizon",                    [14, 22]),
    ("min_ships_to_launch",        [3.0, 6.0]),
    ("max_sources_per_lane",       [16]),
    ("max_offensive_targets",      [16]),
    ("max_regroup_time",           [5.0, 9.0]),
    ("regroup_pressure_delta_min", [0.15, 0.35]),
    ("reinforce_size_beta",        [1.2, 3.2]),
    ("reinforce_eta_scale",        [8.0, 16.0]),
]
N_MIRROR = 120   # games vs vanilla producer (anti-meta weight)
N_PENG = 80      # games vs penguin069
ACCEPT = 0.04    # min combined-WR gain to move


def write_variant(base_main_text, overrides, out_path):
    txt = base_main_text
    for field, val in overrides.items():
        pat = rf"(\n    {field}: [a-z]+ = )[^#\n]+"
        rep = rf"\g<1>{val}  "
        txt, n = re.subn(pat, rep, txt, count=1)
        assert n == 1, f"field {field} not patched"
    with open(out_path, "w") as f:
        f.write(txt)


def evaluate(main_path, mirror, penguin, jobs):
    res = []
    res += tournament([(main_path, mirror)], N_MIRROR, 2, jobs, base_seed=4000)
    res += tournament([(main_path, penguin)], N_PENG, 2, jobs, base_seed=5000)
    wr_m = res[0]["wr"]; wr_p = res[1]["wr"]
    crashes = res[0]["crashes"] + res[1]["crashes"]
    combined = (wr_m * N_MIRROR + wr_p * N_PENG) / (N_MIRROR + N_PENG)
    return combined, wr_m, wr_p, crashes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base_dir")
    ap.add_argument("work_dir")
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--jobs", type=int, default=40)
    ap.add_argument("--mirror", default="kuni05_producer_1240.py")
    ap.add_argument("--penguin", default="penguin069_vk_edits.py")
    args = ap.parse_args()

    os.makedirs(args.work_dir, exist_ok=True)
    if not os.path.isdir(os.path.join(args.work_dir, "orbit_lite")):
        shutil.copytree(os.path.join(args.base_dir, "orbit_lite"),
                        os.path.join(args.work_dir, "orbit_lite"))
    base_main = open(os.path.join(args.base_dir, "main.py")).read()

    best_over = {}
    cur = os.path.join(args.work_dir, "main_best.py")
    write_variant(base_main, best_over, cur)
    print("evaluating BASE ...", flush=True)
    best_score, wm, wp, cr = evaluate(cur, args.mirror, args.penguin, args.jobs)
    print(f"BASE combined={best_score:.3f} (mirror={wm:.3f} penguin={wp:.3f} crash={cr})", flush=True)
    log = [{"overrides": {}, "combined": best_score, "mirror": wm, "penguin": wp}]

    for pas in range(args.passes):
        for field, values in KNOBS:
            for val in values:
                if best_over.get(field) == val:
                    continue
                trial = dict(best_over); trial[field] = val
                vp = os.path.join(args.work_dir, f"main_{field}_{str(val).replace('.','_')}.py")
                try:
                    write_variant(base_main, trial, vp)
                except AssertionError as e:
                    print("SKIP", e, flush=True); continue
                t0 = time.time()
                sc, wm, wp, cr = evaluate(vp, args.mirror, args.penguin, args.jobs)
                print(f"[pass{pas}] {field}={val}: combined={sc:.3f} "
                      f"(mirror={wm:.3f} penguin={wp:.3f} crash={cr}) "
                      f"best={best_score:.3f} {time.time()-t0:.0f}s", flush=True)
                log.append({"overrides": trial, "combined": sc, "mirror": wm, "penguin": wp, "crashes": cr})
                json.dump(log, open(os.path.join(args.work_dir, "search_log.json"), "w"), indent=1)
                if cr == 0 and sc >= best_score + ACCEPT:
                    best_score = sc; best_over = trial
                    write_variant(base_main, best_over, cur)
                    print(f"  ACCEPT -> {best_over} (combined {best_score:.3f})", flush=True)
    print("FINAL best:", best_over, best_score)
    json.dump({"best": best_over, "score": best_score, "log": log},
              open(os.path.join(args.work_dir, "search_result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
