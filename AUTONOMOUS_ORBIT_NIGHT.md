# Orbit Wars — автономная ночь 2026-06-06→07

## Цель: сильнейший бот к утру (BC-на-топ-данных + RL), сабмит лучшего.

## Что построено сегодня
- Форк публиков — DEAD (клоны < бронзы 1192: safar1→1010, roman→765). Строим своё.
- `orbital.py` — interception solver + first_collision (валид. на движке). Reframe action → (src,target,size).
- `pack_policy.py` — torch policy → self-contained numpy main.py (path-load = Kaggle-ready). НЕ нужен torch/lgb на инференсе.
- Greedy bot ~600 (бьёт только бейзлайны).
- **BC pipeline (beleriand orbit-rl env):** collect_bc(локальные учителя)→featurize_bc→bc_mlp(torch MLP). bc_mlp(локальные) ~900-1000 tier.
- **Scraper episodes (`scrape_episodes.py`):** ListEpisodes(submissionId) + replay с `https://www.kaggleusercontent.com/episodes/{id}.json`. Жадный краул ВВЕРХ по рейтингу. Токен на beleriand ~/.kaggle/access_token.

## Сабмиты сегодня (4/5): safar1→1010, roman→765, greedy_v3→439(early), bc_mlp(локальный)→ждём. ELO копится часами — перепроверить утром.

## Ночные процессы на beleriand (~/orbit-wars)
1. **scraper** → `scrape_data/top.pkl` (best_seen уже 1742, 211k сэмплов 1300+). Качает топ-игроков.
2. **overnight.sh** → `logs/overnight_results.log`: каждые ~40мин снапшот скрейпа → featurize → bc_mlp на 1300+ и 1400+ → pack(thr 0.5,0.6) → CV. Кандидаты в `submissions/bc_<iter>_<tag>_t<thr>/main.py`.
3. **ppo.py** от `scrape_data/policy_top.pt` → `bc_data/ppo_top_*.pt`, лог `logs/ppo_top.log`.

## CV пока (path-load vs поле)
- bc_mlp(локальный,thr0.5): echloe 0.62, marwan 0.25, safar1 0.12.
- bc_top(scrape 1300+,thr0.5): echloe **1.00**, marwan 0.12, safar1 0.00. Крушит низ сильнее, vs мид слабее (мало данных/agg threshold).
- ВАЖНО: head-to-head vs конкретный 1100 ≠ ладдер-ранг (нетранзитивность). Решает сабмит.

## Утром
1. Прочитать `logs/overnight_results.log` → выбрать кандидата с лучшим CV (особ. vs marwan/safar1 + crush низа).
2. CV топ-кандидатов плотнее (n=12), выбрать лучший.
3. Pull main.py локально → САБМИТ (квота сбрасывается 00:00 UTC; нужно «го» юзера по правилу, но он ждёт RL-убийцу).
4. CV ppo_top чекпоинты vs BC — взял ли RL что-то.
5. Перепроверить ладдер-скоры (ELO накопился).
6. Гипотеза: больше топ-данных (до 1772) + threshold-тюнинг → бронза реальна.
