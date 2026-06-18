Competitions Master

262 of 205,085

pressman1
IsaiahP

    Machine Learning Engineer

    Cleveland, Ohio, United States

    Joined 7 years ago · last seen in the past day

Discussion Posts (120)
​

    Comment on Matchmaking Fix

    Posted 9m ago · In Orbit Wars
    0

    @bovard It would be nice to get some clarity around this 2p/4p ratio imbalance, even if the answer is just that matchmaking will remain as-is through the rest of the competition. Ideally we would know whether we should be tuning our submissions for more 2p games (as seen anecdotally for the top agents) or more 4p games. (as you've suggested we should expect)
    Comment on cli submission error [solved]

    Posted 7d ago · In Orbit Wars
    1

    Huh, that's confusing. Maybe they meant trained for 700M steps?

    Agreed, I can't find the limit stated anywhere, but remember encountering a similar error in previous simulation competitions when I exceeded it.
    Comment on cli submission error [solved]

    Posted 7d ago · In Orbit Wars
    2

    The submission file can't exceed 100MiB, but it looks like you're trying to submit a file twice that size.
    Comment on Significant CPU Performance Variance Between Submission Hosts

    Posted 21d ago · In Orbit Wars
    1

    I'll second this - I find the swings are within both 2p and 4p, but are much more noticeable in 4p, causing an agent that basically never exceeds the 1s/turn limit after startup to semi-frequently exceed that limit. (Even after controlling for the number of planets/fleets on the board) Additionally, it seems that the swings are highly correlated within an episode, as Nadhir mentioned.
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Good point! Much of the game you can't even see the opponent, so what they do can't affect your behavior.
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Thanks again! I think this environment was much easier to get RL working for than S2, since there was less emphasis on planning and more emphasis on tactical decision making under uncertainty. Additionally, I anecdotally found this environment to be much harder to reason about strategically than S1 or S2, beyond the basic inferences such as figuring out where the points are. As a result, I think it was difficult to outperform the RL/IL algorithms with hand-crafted heuristics.
    Show less
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Thank you! I'm familiar with this problem, but did not encounter it in this competition. I found my agents' internal win-rates against previous versions of themselves to be consistently predictive of their leaderboard performance.
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Thank you, I think it did too!
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Thank you!
    Comment on Frog Parade's Solution

    Posted 1y ago
    1

    Thank you! Great work to you as well on getting RL to work, and congratulations on the top-10 finish!

    I used PPO this season because it was my belief that it would be easier to get working than IMPALA had been, and I guessed that the rewritten environment wouldn't be as much of a bottleneck as it was in season 1. There, I was able to get a lot of value out of running the environment and preprocessing code in a separate process from the one responsible for training since the Python feature engineering was comparatively slow. This time though, environment simulation and feature engineering was parallelized in Rust, and so was almost instantaneous compared to the time spent on NN inference and training. That all being said, the main reason I used PPO was because I didn't want to spend the time re-implementing IMPALA, compared to the ease of implementing PPO!

    There are papers that have demonstrated per-unit value factorization. One example from DeepMind in 2017, which inspired my attempt, is titled Value-Decomposition Networks For Cooperative Multi-Agent Learning. However, they used Q-learning, and I was unsuccessful in transferring the approach to a policy gradient setting.
    Show less
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Thank you! And thank you again for organizing this competition as well!
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    I used PyTorch.
    Comment on Frog Parade's Solution

    Posted 1y ago
    1

    I was concerned that this would slow down training, and it might still, but I think the trade-off would be worth it in the end. I was able to get an agent learning quickly on the match win reward and then transitioned to the sparse win/loss reward after that. I think that, given how quickly it was able to learn a basic policy, it would not slow things down too much to allow more blind saps. (Since the unit's energy levels are visible to the value estimator, it could quickly learn that firing totally blind saps where enemy units aren't is a bad idea once it figures out that having energy is good)

    Interesting that you had the same results using a transformer! I am not confident of this, as the transformer training kept collapsing when the teacher loss got too low. Furthermore, I found that clip_fraction was unusually high for the transformer model, indicating to me that the policy was somehow updating more quickly and less stable than the CNN policy. However, I think there should be a way to stabilize training, so next time I may start there and try to figure out how to make a vision transformer work for RL once a basic agent is up and running.

    I'm glad you found this write-up useful! And thank you for all your kind words! Haha next time I'm sure you'll beat me in some matches - best of luck to you!
    Show less
    Comment on Frog Parade's Solution

    Posted 1y ago
    3

    Thank you! I wish you better luck next time getting the IMPALA agent to train properly. And congratulations on the top-10 finish!

    I've not organized the runs that I did, but here is an example of many of the metrics that I logged in an earlier run shortly after the mid-season rules change: https://api.wandb.ai/links/isaiahpressman/psohugu3

    If you have a machine with a GPU, you could also probably reproduce these results locally without too much trouble using the code in GitHub. (The package installation and compilation instructions are in the README)
    Show less
    Comment on Frog Parade's Solution

    Posted 1y ago
    3

    Thank you for your kind words! I hope you're able to continue learning reinforcement learning and get a working agent going next time!

    For self-play, I used the most basic form where the same model plays for both players at once for N steps (I set N to 32) across many games simultaneously before pausing to update the weights, and then continuing where it left off with the updated model.

    Separately, I kept a record of the previous best version of the agent that I used to measure the winrate improvement over time, but these games were run in a separate process and were not used as training data.
    Show less
    Comment on Frog Parade's Solution

    Posted 1y ago
    0

    Thank you! Unfortunately, I don't have many thoughts except that I couldn't get it to work. It feels like it should be possible to break the value into per-unit components that you could then use to optimize each units' policy directly instead of optimizing the joint policy, but I wasn't able to find or figure out a good implementation.
    Comment on Gymnasium env

    Posted 1y ago · In NeurIPS 2024 - Lux AI Season 3
    5

    For sure! I plan to open-source everything once the competition ends.
    Comment on Gymnasium env

    Posted 1y ago · In NeurIPS 2024 - Lux AI Season 3
    8

    I've not tried to use Gymnasium, but instead wrote a customized API and RL implementation.

    The environment (and associated feature engineering) is fast enough that the bottleneck is the model on the GPU. I can get upwards of 115,000 steps per second on a 16-core/32-thread CPU running 64 environments in parallel. This includes feature engineering, but doesn't count time spent on model inference and training, which is much slower.

    I rewrote the environment, as I thought it might speed it up and would make development easier. It's unclear if it's faster, since now data has to be moved back and forth from the GPU more than it would in a pure JAX implementation, but it's definitely made my life easier not having to write everything in JAX. An additional unexpected benefit of rewriting the simulation was that I became intimately familiar with the rules and edge-cases, which was super helpful when it came time to write feature engineering code.
    Show less
    Comment on What hapenned to frog prade team?

    Posted 1y ago · In NeurIPS 2024 - Lux AI Season 3
    1

    The rules update caused the bot to be "Invalidated due to high error rate". It'll be back once the code is up to date with the latest changes!
    Comment on Duplicate Relic Nodes

    Posted 1y ago · In NeurIPS 2024 - Lux AI Season 3
    2

    This can happen if a relic node is placed along the central diagonal from [0, 23] - [23, 0]. In that case, its reflected counterpart will also be on that diagonal and will show up as a "second" relic node in the same location.
