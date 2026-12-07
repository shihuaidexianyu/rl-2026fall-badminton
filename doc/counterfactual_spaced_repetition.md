# V3 counterfactual spaced repetition

## Goal

The failure library is a long-term curriculum, not a FIFO cache. New failures enter
active learning, independently verified successes move to spaced review, and a later
review failure immediately returns the case to active learning. Complete-rally PFSP
remains the source of new cases and the anti-forgetting training distribution.

A high training-pool recovery rate alone is not acceptance evidence. Held-out cases,
complete rallies, stability, and opponent-group evaluation remain necessary.

## Acquisition and splits

PFSP captures complete event-anchored windows on stratified opponent courts. Source
replay validation is still mandatory before any branch evaluation or update. New
cases start as `split=train`, `review_state=active`, with no independent score.

`--failure_held_out_fraction` reserves a deterministic fraction of source
court/iteration groups as `split=held_out`. Grouping by source court and iteration
avoids splitting nearby failures from the same rollout across train and evaluation.
Held-out cases receive periodic independent audits, but never enter baseline
learning, active PPO, or the spaced-review state machine—even after failure.

The v4 pool defaults to `capacity=0` (unlimited retention). A positive capacity is an
admission cap: once full, new cases are rejected rather than evicting old cases.
Loading always restores every existing case before applying the stored cap. Legacy
v3 pools migrate to unlimited retention and default active/train scheduling fields.

## Independent evaluation phases

Normal specialist iterations use three train-case phases plus held-out audits:

1. `review`: evaluate due cases before selecting the active PPO batch.
2. `baseline`: evaluate new active cases before they can enter PPO. An already-solved
   case goes directly to review; a failed baseline stays active.
3. `post_train`: after the optimizer update, restore the original case and evaluate
   fresh branches. Only this independent result can schedule the case.
4. `held_out`: evaluate without changing its split or review schedule.

Training rollouts never call `record_evaluation`. The CLI `--eval_only` mode remains
a controlled measurement tool and does not advance the spaced-review schedule or UCB
statistics. Review evaluation uses the current unscaled exploration std; directed
exploration scales apply only to training branches.

With `--exploration_policy balanced`, branch zero through three use `base`, amplified
upper body, amplified legs, and amplified both, repeating if more branches are
configured. Four branches per case therefore give every intervention equal weight.
Balanced mode records outcomes for audit but does not adapt arm proportions or update
UCB statistics.

With `--exploration_policy ucb`, each training case has four intervention arms:
`base`, amplified upper body, amplified legs, and amplified both. Every arm is tried
once before UCB selection. Arm rewards are binary branch recoveries, with a UCB
uncertainty bonus and per-branch exponential decay so outdated outcomes do not
permanently dominate a changing policy. Counts and discounted successes are stored
per case in the persistent pool; held-out cases never use this mechanism.

PPO does not average these noise distributions. Each branch stores its behavior
scale and behavior std, and the new-policy log-probability applies the same scale to
the current std. Mixed-arm minibatches therefore keep the correct old/new Gaussian
ratio for every sequence. UCB affects future branch allocation, not the neural-network
gradient or independent evaluation distribution. See `exploration_events` and the
`Counterfactual/exploration/*` metrics in `counterfactual_summary.json`.

Each case persists `review_attempts`, lifetime evaluation branches/successes, latest
recovery rate, last review step, consecutive successful reviews, and lifetime lapses.

## Scheduling rule

Let `r = successes / review_branches`, `p = --review_pass_rate`, and
`s = --review_strong_rate`, with `0 <= p <= s <= 1`.

- **Any active-case failure:** remain active, `due_step=now`, interval zero. This is
  not a new review lapse.
- **First pass after active learning:** move to review and use
  `I = --review_initial_interval`.
- **Strong due-review pass (`r >= s`):** increase the interval to
  `min(Imax, max(I + 1, ceil(I * --review_growth)))`.
- **Borderline due-review pass (`p <= r < s`):** stay in review without increasing
  the interval.
- **Due-review failure (`r < p`):** move to active immediately, reset consecutive
  successes and interval, increment lifetime lapses, and become eligible for the
  current iteration's active PPO batch.

The next due step is `now + I`. Defaults are initial interval 1, growth 2, maximum
32, pass rate 0.75, strong rate 1.0, and four independent review branches. A maximum
interval prevents permanent graduation. These are starting parameters, not tuned
long-term optima.

`train_joint.py` passes the joint cycle as `--schedule_step`, so intervals mean joint
cycles rather than wall-clock minutes or the number of PFSP iterations inside a
cycle. Standalone specialist runs advance it once per specialist iteration.

## Selection and backlog

Due reviews are ordered by earliest due step, then higher lapse count and fewer
review attempts. Active sampling round-robins failure categories and prioritizes low
latest recovery, more lapses, and fewer training uses. New baselines have a separate
budget so they cannot silently bypass evaluation and enter PPO.

Pool metrics include active/review/held-out counts, new unscored cases, due and
overdue cases, lifetime lapses, and evaluation outcomes. `review_events` and
`iteration_history` in `counterfactual_summary.json` audit every scheduling decision.

The current active sampler is stratified by failure kind. Richer incoming-ball and
robot-state scenario signatures, semantic deduplication, and per-scenario review
quotas are still an extension; spaced repetition alone does not prove scene coverage.
If due cases exceed the review budget, the backlog remains visible and must be
handled with more evaluation throughput or slower admission—not by deleting old cases.

## Real PhysX checks

`logs/be2e_v3/cf_spaced_review_smoke1/` exercised the actual restore/branch/PPO path:

```text
baseline 0/2     -> active
post_train 2/2   -> review, interval=1, due=1
review 0/2       -> active, lapses=1
post_train 0/2   -> remains active
```

The saved v4 pool preserved four independent evaluations, eight evaluation branches,
two successes, and one lapse. `logs/be2e_v3/cf_spaced_heldout_smoke1/` verified that
a failed held-out case produced no active batch and no actor update.

These checks validate scheduling and integration, not long-term mastery or
generalization. Interval growth and its cap are covered by simulator-free unit tests.
