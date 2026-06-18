sinkingpoint
Billy Bradley

    Joined 6 months ago · last seen in the past day

Discussion Posts (36)
​

    Comment on New submission bots are not running

    Posted 4h ago · In Orbit Wars
    0

    Just try again. Sometimes they still manage to go through.
    Comment on Why did the scores drop so much today?

    Posted 8h ago · In Orbit Wars
    0

    That's more compute than I am using even now! Good luck, I'll meet you in the Pokemon competition when Orbit Wars is done.
    Comment on Why did the scores drop so much today?

    Posted 9h ago · In Orbit Wars
    0

    That's a crazy drop! Don't know if I can explain that.
    Comment on Why did the scores drop so much today?

    Posted 9h ago · In Orbit Wars
    0

    More is better, but up until a few days ago I was training purely on my 3080 10GB. A 5060 Ti has more VRAM and the compute isn't far off.
    Comment on Why did the scores drop so much today?

    Posted 9h ago · In Orbit Wars
    0

    Thanks, you too. You have a respectable rank for a rule-based solution.

    FYI you can get a 5060 Ti on vast.ai for <$3/day, and that can get you pretty far.
    Comment on Why did the scores drop so much today?

    Posted 9h ago · In Orbit Wars
    1

    Every one of my new submissions has to climb through the ranks first, and that's where I've been seeing a different ratio today. Could be just random chance though.
    Comment on Why did the scores drop so much today?

    Posted 9h ago · In Orbit Wars
    1

    I use RL. I'm afraid I'm not brave enough to share more before the competition ends!
    Comment on Why did the scores drop so much today?

    Posted 10h ago · In Orbit Wars
    0

    What about leaderboard rank?
    Comment on Why did the scores drop so much today?

    Posted 10h ago · In Orbit Wars
    0

    Some submissions are getting stuck in pending, and most of my ones that didn't get stuck had 2p validation episodes. Perhaps there's some problem with the 4p runner?
    Comment on Why did the scores drop so much today?

    Posted 10h ago · In Orbit Wars
    0

    I am seeing more 2p games and less 4p games
    Comment on Is this going to pinwheel forever?

    Posted 1d ago · In Orbit Wars
    1

    Actually, two of mine have also got stuck like this today.
    Comment on Is this going to pinwheel forever?

    Posted 1d ago · In Orbit Wars
    1

    The system only runs games on your last 2 submissions. I'm guessing that means even the validation episode will never run because you have 2 newer submissions.
    Comment on Why does the submission finish after only a few episodes?

    Posted 2d ago · In Orbit Wars
    0

    Those are the logs for each seat in your validation episode for that submission, which was a 2-player match. You can access your agent's logs for other episodes in your game history like this:

    Show less
    Comment on Why does the submission finish after only a few episodes?

    Posted 2d ago · In Orbit Wars
    0

    Only your latest 2 submissions run games and show on the leaderboard.
    Comment on Struggling with RL? Something that helped me.

    Posted 5d ago · In Orbit Wars
    3

    This is a fundamental limitation of imitation learning. It can never surpass the demonstrator. The solution is to use reinforcement learning. However, you may have collapsed the entropy too much during the IL phase for it to learn effectively in RL. Also, if you're using an actor-critic method, you'd be starting the RL with a trained policy but untrained critic, which could result in 'unlearning' of useful behaviour before the critic catches up.
    Comment on RL Model Scaling vs Stability

    Posted 6d ago · In Orbit Wars
    0

    I have seen a fair few "breakthrough moments" in my RL experiments. Though not with Orbit Wars to be fair.
    Comment on RL Model Scaling vs Stability

    Posted 6d ago · In Orbit Wars
    2

        top 1 used 8x H100 gpus to train his enormous network

    Jesus. And here I am with my own RTX 3080 😅
    Comment on cli submission error [solved]

    Posted 7d ago · In Orbit Wars
    1

    Probably a typo and supposed to say max submission size.
    Comment on Agent Selection: What Am I Missing ?

    Posted 8d ago · In Orbit Wars
    0

    My approach is to just submit them and use the ELO as the performance metric. It's noisy, but it's the only way to get an unbiased estimate.
    Comment on Critical issues heading into the final period of the tournament.

    Posted 9d ago · In Orbit Wars
    1

    Is there some kind of hard-coded ELO range within which opponents get picked, and it defaults to random if there's no one within that range? Seems odd that the system wouldn't just pick whoever's closest.