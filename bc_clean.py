"""BC data-cleaning for strong-play demonstrations (Dmitrii's idea; R3 data-quality lever).

WHY: even strong demonstrators emit wasted launches the BC net then clones. Measured on local
demonstrator games (bc_clean_analyze): producer/pcrux 2p ~5-7% "doomed" launches (ships <= the
garrison-at-arrival -> can't capture) + ~2.5% tiny (<5 ships); a weak 800-elo bot ~18% doomed.
R3's finding: the clone ceiling is a DATA-QUALITY limit, not a method limit -> cleaning the
labels is the proven BC lever (and answers "what does the net actually learn from").

DESIGN (gentle > hard-filter): a chunk of "doomed" launches are LEGIT multi-wave STREAMING (each
single wave looks doomed but the cumulative stream captures -- Jake/estream). Hard-dropping all
"doomed" would delete streaming. So the primary lever is a CE SAMPLE-WEIGHT proportional to fleet
size (decisive launches dominate the gradient; tiny noise ~ignored), and only PURE-NOISE launches
(ships < MIN_SHIPS) are hard-converted to NOOP (they teach nothing). The optional `is_doomed`
hard-filter is provided but OFF by default -- enable only if you confirm your corpus isn't streaming.

INTEGRATION (svbc dataset / replikeit/sv): when building the per-source target label from an
episode's actions, for each launched source with `ships`:
    if bc_clean.is_noise(ships): label = NOOP          # drop pure-noise micro-launches
    weight = bc_clean.launch_weight(ships)             # per-sample CE weight (NOOP samples -> NOOP_WEIGHT)
then pass `weight` into the loss: loss = (weight * per_sample_ce).sum() / weight.sum().
Keep NOOP samples at a fixed NOOP_WEIGHT (~1.0) so the 95%-NOOP prior is preserved; only the
non-NOOP (launch) samples are re-weighted by decisiveness.
"""

MIN_SHIPS = 3          # launches below this = pure noise -> NOOP (teach nothing)
WEIGHT_CAP = 40.0      # fleet size at which the CE weight saturates to 1.0
NOOP_WEIGHT = 1.0      # weight for NOOP / no-launch samples (keep the prior intact)


def is_noise(ships):
    """Pure-noise micro-launch (Dmitrii's '2-3 ship' moves) -> should become NOOP."""
    return float(ships) < MIN_SHIPS


def launch_weight(ships):
    """CE sample weight in [0,1], proportional to fleet size: decisive launches dominate the
    gradient, tiny launches contribute ~nothing. ships<MIN_SHIPS -> 0 (it's NOOP-ified)."""
    s = float(ships)
    if s < MIN_SHIPS:
        return 0.0
    return min(s, WEIGHT_CAP) / WEIGHT_CAP


def is_doomed(ships, garrison_at_arrival, target_is_mine):
    """OPTIONAL hard-filter (default unused): a launch at an enemy/neutral it cannot capture
    (ships <= defenders at arrival). WARNING: also flags legit streaming waves -> enable only if
    your corpus has no multi-wave streaming. Prefer launch_weight (gentle) over this."""
    return (not target_is_mine) and float(ships) <= float(garrison_at_arrival)


DOOMED_PENALTY = 0.3   # multiply a can't-capture launch's weight by this (1.0=off, 0.0=hard-drop)


def combined_weight(ships, garrison_at_arrival, target_is_mine):
    """size-weight x doomed-penalty. Targets Dmitrii's wasted moves DIRECTLY (a big doomed launch
    is still down-weighted, unlike size-alone) while leaving streaming at reduced (not zero) weight
    so it survives. A/B DOOMED_PENALTY in {1.0 off, 0.5, 0.3, 0.0 hard-drop} on the real corpus.
    Needs the launch's target garrison-at-arrival (first_collision -> ships_needed) at label time."""
    w = launch_weight(ships)
    if is_doomed(ships, garrison_at_arrival, target_is_mine):
        w *= DOOMED_PENALTY
    return w


def sample_weight(ships, is_noop=False):
    """Convenience: per-sample CE weight for the BC loss. NOOP/no-launch -> NOOP_WEIGHT;
    launches -> launch_weight(ships) (0 if pure noise -> effectively NOOP)."""
    if is_noop:
        return NOOP_WEIGHT
    return launch_weight(ships)
