# 00 — Problem Framing: Why Powerlifting Attempt Selection Is Harder Than It Looks

Every powerlifter knows the meet-day math: you get three squats, three benches, and three deadlifts. Your best successful attempt on each lift sums to your total; miss all three on any lift and you bomb out with zero.

Most lifters pick attempts using gym heuristics—open around 90–92%, take a 5–7% jump to a second, then chase a PR or a podium number on a third. On paper, turning OpenPowerlifting's 3.5M+ competition rows into an "attempt recommender" sounds like a routine supervised learning task: predict `made ~ weight + jump + history`, then pick the highest-expected-value weight.

If you actually train that naive classifier, it fails immediately—and for a genuinely interesting reason.

## The Selection-Bias Trap

OpenPowerlifting records **what weight was loaded** and **whether it passed**, but it never records **how fast the bar moved** (RPE / velocity).

When a lifter smokes their opener at RPE 7, they jump 12.5 kg or 15 kg to their second attempt. When an opener turns into a max-effort grinder at RPE 9.5, they chip 2.5 kg or 5 kg—or repeat the weight if they missed.

To an unconstrained classifier, large jumps correlate with **fresh, under-loaded lifters**, while tiny jumps correlate with **fatigued lifters near their ceiling**. Without conditioning on latent strength and enforcing structural constraints, a naive model happily concludes that jumping +12.5% is *safer* than jumping +2.5%—and an optimizer wrapped around that model will recommend absurd jumps.

## Prediction Is Not Decision

Even with a calibrated, monotonic make-probability curve $p_k(w)$, picking the single "most likely" weight is wrong. Attempt selection is a **sequential decision problem under uncertainty**:

1. **Irreversible commitments & legal constraints:** Under IPF rules, you can never lower the bar, and after a make you must increase by at least 2.5 kg. An aggressive second attempt narrows your third-attempt escape hatch if you miss.
2. **Asymmetric downside:** Missing an opener doesn't just cost 10 kg—it collapses your remaining margin to avoid a bomb-out.
3. **Dynamic information revelation:** Making or missing Attempt 1 updates your posterior belief about how strong you are *today*.
4. **Adversarial endings:** On third deadlifts, your optimal pull isn't independent—it depends on your rivals' live subtotals, remaining attempts, and bodyweight tiebreakers.

## What We're Building

We'll tackle this in three coupled stages:

1. **Stage 1 — Longitudinal Latent Strength Prior:** Estimate each lifter's entering 1RM distribution $(\mu_\ell, \sigma_\ell)$ for Squat, Bench, and Deadlift from strictly prior competition history.
2. **Stage 2 — Calibrated Monotonic Make-Probability Model:** Combine a Bayesian latent-capacity update with monotonic gradient boosting, audited rigorously on Expected Calibration Error (ECE) and Brier score.
3. **Stage 3 — Exact MDP & 3rd-Deadlift Game Engine:** Solve the 3-attempt decision tree via exact dynamic programming over 2.5 kg increments, then extend to multi-lifter podium simulation and historical Nationals/Worlds backtests.

Before touching a single model, Milestone 1 builds a reproducible ETL pipeline over the full OpenPowerlifting snapshot and measures how badly raw data quirks and selection bias show up in practice.
