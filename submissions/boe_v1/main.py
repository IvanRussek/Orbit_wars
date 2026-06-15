"""
Best-of-experts agent v1.

Each turn we collect move-sets from 3 strong experts (safar1, marwan, shuming)
plus 'hold', evaluate each by an EXACT-engine rollout (sim.step) against a
reactive greedy opponent model, and execute the one with the best score margin.
Ties prefer safar1 (our strongest single core), so we never deviate without
exact-sim evidence. All 3 experts are called every real turn so each maintains
valid internal state (safar1 commitments are fail-tolerant to deviation).
"""
import exp_safar1 as E_SAFAR1
import exp_marwan as E_MARWAN
import exp_shuming as E_SHUMING
import sim as S
import rollout as R

H_2P = 12
H_4P = 8


def _read(obs, k, d):
    return obs.get(k, d) if isinstance(obs, dict) else getattr(obs, k, d)


def _num_players(state):
    owners = set()
    for p in state["planets"]:
        if p[1] != -1:
            owners.add(p[1])
    for f in state["fleets"]:
        owners.add(f[1])
    return max(2, len(owners))


def _key(moves):
    return tuple(sorted((m[0], round(m[1], 4), int(m[2])) for m in moves))


def _margin(scores, player, num_agents):
    mine = scores[player]
    opp = max(scores[i] for i in range(num_agents) if i != player)
    return mine - opp


def agent(obs, config=None):
    # call all experts every turn (keeps their state valid); safar1 first = default
    m_safar1 = E_SAFAR1.agent(obs, config)
    m_marwan = E_MARWAN.agent(obs, config)
    m_shuming = E_SHUMING.agent(obs, config)

    state = S.state_from_obs(obs)
    player = _read(obs, "player", 0)
    num_agents = _num_players(state)
    horizon = H_2P if num_agents == 2 else H_4P

    # candidate list, safar1 first (default tiebreak), dedup identical move-sets
    raw = [("safar1", m_safar1), ("marwan", m_marwan),
           ("shuming", m_shuming), ("hold", [])]
    seen = set(); cands = []
    for name, mv in raw:
        k = _key(mv)
        if k in seen:
            continue
        seen.add(k)
        cands.append((name, mv))

    if len(cands) == 1:
        return m_safar1  # all experts agree -> nothing to choose

    policies = [R.greedy_policy] * num_agents
    best_mv, best_m = m_safar1, None
    for name, mv in cands:
        first = [None] * num_agents
        first[player] = mv
        scores = R.rollout(state, num_agents, policies, horizon, first_actions=first)
        m = _margin(scores, player, num_agents)
        if best_m is None or m > best_m + 1e-9:
            best_m, best_mv = m, mv
    return best_mv
