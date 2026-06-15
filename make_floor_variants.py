"""Branch-B floor/shortlist knob sweep: generate patched variants of beta4p_3_2.

Each variant = submissions/<name>/ with patched main.py + copied orbit_lite/.
All variants get capture_overhead wired as a config field (default 1.0 = no-op).
2p-knob variants pin the corresponding CONFIG_4P value at base so 4p behavior
stays byte-identical to beta4p_3_2 (clean single-mode deltas).
"""
import os, re, shutil, subprocess, sys

ROOT = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.join(ROOT, "submissions", "beta4p_3_2")
OUT_ROOT = os.path.join(ROOT, "submissions")

# ---- variant specs ---------------------------------------------------------
# defaults: ProducerLiteConfig dataclass default changes (affects 2p; 4p unless pinned)
# config4p: keys to set/insert in the CONFIG_4P dataclasses.replace block
VARIANTS = {
    # --- capture_overhead (priority 1) ---
    "co2p_15": {"defaults": {"capture_overhead": "1.5"}, "config4p": {"capture_overhead": "1.0"}},
    "co2p_25": {"defaults": {"capture_overhead": "2.5"}, "config4p": {"capture_overhead": "1.0"}},
    "co2p_40": {"defaults": {"capture_overhead": "4.0"}, "config4p": {"capture_overhead": "1.0"}},
    "co4p_20": {"defaults": {}, "config4p": {"capture_overhead": "2.0"}},
    "co4p_40": {"defaults": {}, "config4p": {"capture_overhead": "4.0"}},
    # --- min_ships_to_launch (priority 1) ---
    "ms2p_6": {"defaults": {"min_ships_to_launch": "6.0"}, "config4p": {"min_ships_to_launch": "4.0"}},
    "ms2p_9": {"defaults": {"min_ships_to_launch": "9.0"}, "config4p": {"min_ships_to_launch": "4.0"}},
    # --- max_offensive_targets 2p (base 12) ---
    "ot2p_8":  {"defaults": {"max_offensive_targets": "8"},  "config4p": {"max_offensive_targets": "12"}},
    "ot2p_16": {"defaults": {"max_offensive_targets": "16"}, "config4p": {"max_offensive_targets": "12"}},
    # --- max_defensive_targets 2p (base 4); CONFIG_4P already pins 2 ---
    "dt2p_2": {"defaults": {"max_defensive_targets": "2"}, "config4p": {}},
    "dt2p_6": {"defaults": {"max_defensive_targets": "6"}, "config4p": {}},
    # --- max_defensive_targets 4p (base 2 -> 4) ---
    "dt4p_4": {"defaults": {}, "config4p": {"max_defensive_targets": "4"}},
    # --- max_sources_per_lane 2p (base 12); CONFIG_4P already pins 6 ---
    "sl2p_8":  {"defaults": {"max_sources_per_lane": "8"},  "config4p": {}},
    "sl2p_16": {"defaults": {"max_sources_per_lane": "16"}, "config4p": {}},
    # --- max_waves_per_turn (base 6, restraint) ---
    "wv2p_3": {"defaults": {"max_waves_per_turn": "3"}, "config4p": {"max_waves_per_turn": "6"}},
    "wv2p_4": {"defaults": {"max_waves_per_turn": "4"}, "config4p": {"max_waves_per_turn": "6"}},
    # --- 2p reinforce_size_beta (base 2.2); CONFIG_4P already pins 3.2 ---
    "rb2p_16": {"defaults": {"reinforce_size_beta": "1.6"}, "config4p": {}},
    "rb2p_28": {"defaults": {"reinforce_size_beta": "2.8"}, "config4p": {}},
}


def patch_main(src_text: str, spec: dict) -> str:
    txt = src_text
    # P1: add capture_overhead field after min_ships_to_launch
    anchor = "    min_ships_to_launch: float = 4.0\n"
    assert anchor in txt
    txt = txt.replace(anchor, anchor + "    capture_overhead: float = 1.0\n", 1)
    # P2: wire the field into the capture_floor call
    old_call = "        capture_overhead=1.0, player_id=pid,"
    assert old_call in txt
    txt = txt.replace(old_call, "        capture_overhead=float(config.capture_overhead), player_id=pid,", 1)
    # P3: dataclass defaults
    for field, val in spec["defaults"].items():
        pat = re.compile(rf"(?m)^(    {field}: (?:int|float) = )([0-9.]+)")
        new_txt, n = pat.subn(rf"\g<1>{val}", txt)
        assert n == 1, f"default patch {field}: {n} matches"
        txt = new_txt
    # P4: CONFIG_4P overrides (replace existing key or insert new)
    for field, val in spec["config4p"].items():
        pat = re.compile(rf"(?m)^    {field}=[0-9.]+,")
        if pat.search(txt):
            txt, n = pat.subn(f"    {field}={val},", txt)
            assert n == 1
        else:
            ins = "    ProducerLiteConfig(),\n"
            assert ins in txt
            txt = txt.replace(ins, ins + f"    {field}={val},\n", 1)
    return txt


def main():
    src_text = open(os.path.join(BASE, "main.py")).read()
    for name, spec in VARIANTS.items():
        vdir = os.path.join(OUT_ROOT, name)
        if os.path.exists(vdir):
            shutil.rmtree(vdir)
        os.makedirs(vdir)
        with open(os.path.join(vdir, "main.py"), "w") as f:
            f.write(patch_main(src_text, spec))
        shutil.copytree(
            os.path.join(BASE, "orbit_lite"), os.path.join(vdir, "orbit_lite"),
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        print(f"built {name}")
    # verification: import + print effective knob values per mode
    ver = r"""
import sys, dataclasses
vdir = sys.argv[1]
sys.path.insert(0, vdir)
import main as m
c2 = m.ProducerLiteConfig()
c4 = m.CONFIG_4P
fields = ["capture_overhead", "min_ships_to_launch", "max_offensive_targets",
          "max_defensive_targets", "max_sources_per_lane", "max_waves_per_turn",
          "reinforce_size_beta"]
print(vdir.split("/")[-1],
      "2p:", {f: getattr(c2, f) for f in fields},
      "4p:", {f: getattr(c4, f) for f in fields})
"""
    with open("/tmp/_verify_variant.py", "w") as f:
        f.write(ver)
    py = os.path.join(ROOT, ".venv", "bin", "python")
    ok = True
    for name in VARIANTS:
        r = subprocess.run([py, "/tmp/_verify_variant.py", os.path.join(OUT_ROOT, name)],
                           capture_output=True, text=True)
        if r.returncode != 0:
            ok = False
            print(f"FAIL {name}\n{r.stderr[-2000:]}")
        else:
            print(r.stdout.strip())
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
