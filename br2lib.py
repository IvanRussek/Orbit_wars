"""
Best-response-to-safar1 rollout library.

The dominant ladder meta is safar1 clones. br_v1 failed because its rollout
opponent model was a toy greedy bot, so its evaluations were systematically
wrong. Here the rollout opponent (and our own future moves) are driven by REAL
safar1, evaluated on the bit-exact sim. This is textbook rollout policy
improvement: take safar1's move as the default floor, evaluate a few candidate
deviations with the TRUE opponent model, and override only on a margin.

safar1 keeps un-keyed module globals (commitments, idle counts, opp profile),
so we load one independent module instance PER player slot and reset its globals
at the start of each rollout to avoid cross-rollout / cross-player contamination.
"""
import importlib.util, math, copy
import sim as S

_SAFAR1_PATH = None  # set by load_policies()


def _load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# Mutable globals safar1 resets on a fresh game (obs_step==0). We replicate that
# reset so each rollout starts from a clean per-player state.
def _reset_safar1(m, sim_step):
    m._agent_step = sim_step
    m._hammer_plan = None
    m._planet_idle_counts = {}
    if hasattr(m, "_promoted_stockpiles"):
        m._promoted_stockpiles = set()
    m._pending_commitments = []
    m._game_num_players = None
    m._2p_patient_streak = 0
    m._2p_prod_share_history = []
    for attr in ("_neutral_prev_ships", "_neutral_wounded", "_enemy_prev_ships",
                 "_enemy_recently_launched", "_planet_prev_owner",
                 "_freshly_lost_planets", "_freshly_captured_planets",
                 "_planet_capture_age"):
        if hasattr(m, attr):
            obj = getattr(m, attr)
            try:
                obj.clear()
            except AttributeError:
                pass
    m._opp_profile = {}


def _obs_from_state(state, player):
    """Build an agent-observation dict from a sim state for the given player.
    Shares the obs schema, so this is a cheap shallow assembly."""
    return {
        "player": player,
        "step": state["step"],
        "planets": state["planets"],
        "fleets": state["fleets"],
        "initial_planets": state["initial_planets"],
        "comets": state["comets"],
        "comet_planet_ids": state["comet_planet_ids"],
        "angular_velocity": state["angular_velocity"],
        "remainingOverageTime": 0.0,
    }


class Safar1Policy:
    """A rollout policy backed by an independent safar1 module instance.
    One instance PER player slot. Reset before each rollout via .reset(step)."""
    def __init__(self, path, tag):
        self.mod = _load_mod("br2_oppo_%s" % tag, path)
        # config disables the soft-deadline cushion sub-search where possible;
        # we pass a tiny actTimeout so the inner agent stays cheap.
        self.config = {"actTimeout": 0.25}

    def reset(self, sim_step):
        _reset_safar1(self.mod, sim_step)

    def __call__(self, state, player, num_agents):
        obs = _obs_from_state(state, player)
        try:
            moves = self.mod.agent(obs, self.config)
        except Exception:
            return []
        return moves if isinstance(moves, list) else []
