# Gating strength at high noise (scripts/analyze_overgating.py)

Question: at σ = 3, do networks gate *more* strongly than the Bayesian observer?
An earlier patching reference suggested they did (GRU −0.17 vs Bayes −0.09 for
high-hazard donors). That reference combined the recipient's belief with the
donor's E[h] as a plug-in hazard, ignoring the correlation between state and
hazard in the joint posterior. With the correct reference (the donor's joint
posterior, i.e. its predictive log-odds for s_K) Bayes gives +0.38 / −0.25 at
σ = 3, so the "over-gating" was an artefact of the reference.
`scripts/causal_patch.py` now uses the correct reference (`--bayes-only`
recomputes it); σ = 1 and 2 references barely change (+0.42/−0.35, +0.49/−0.35).

## Behavioural retention profile (final, joint, median of 10 seeds)

| σ | GRU q1 / q4 | LSTM q1 / q4 | RNN q1 / q4 | Bayes q1 / q4 | sign-flip-rate observer |
|---|---|---|---|---|---|
| 1 | +0.29 / −0.34 | +0.29 / −0.34 | +0.27 / −0.31 | +0.38 / −0.34 | +0.21 / −0.23 |
| 2 | +0.30 / −0.33 | +0.29 / −0.33 | +0.18 / −0.16 | +0.47 / −0.35 | +0.18 / −0.21 |
| 3 | +0.11 / −0.16 | +0.09 / −0.16 | +0.01 / −0.11 | +0.40 / −0.24 | +0.16 / −0.18 |

At σ = 3 networks **under**-gate: both ends are weaker than Bayes, the
low-hazard end most.

## Which observer fits? (median SSE over the 4 quartiles, per seed)

Observers that update the Bayes belief L_{K−1} with a plug-in hazard:
- κ-family: h = 0.5 + κ(E[h] − 0.5); κ = 1 is certainty-equivalent Bayes,
  κ > 1 over-confident, κ < 1 shrunk toward 0.5.
- sign-flip rate: h = fraction of sign changes among e_1..e_{K−1}.

| σ | arch | best κ (median) | SSE best κ | SSE κ = 1 | SSE flip-rate |
|---|---|---|---|---|---|
| 1 | GRU | 0.90 | 0.007 | 0.012 | 0.028 |
| 1 | LSTM | 0.95 | 0.013 | 0.018 | 0.037 |
| 1 | RNN | 0.88 | 0.006 | 0.022 | 0.023 |
| 2 | GRU | 1.00 | 0.016 | 0.018 | 0.047 |
| 2 | LSTM | 0.95 | 0.012 | 0.014 | 0.037 |
| 2 | RNN | 0.55 | 0.007 | 0.063 | 0.021 |
| 3 | GRU | 0.65 | 0.025 | 0.029 | **0.007** |
| 3 | LSTM | 0.58 | 0.020 | 0.031 | **0.009** |
| 3 | RNN | 0.10 | 0.012 | 0.057 | 0.049 |

- No architecture is fitted by κ > 1 at any σ (at most 3/10 seeds at σ = 2,
  1/10 at σ = 3): there is no over-confident-hazard over-gating.
- σ = 1–2 (GRU, LSTM): close to the Bayes posterior mean (κ ≈ 0.9–1.0).
- σ = 3 (GRU, LSTM): the sign-flip-rate observer fits 3× better than any κ.
  When hazard is hard to infer, networks behave as if they count switches.
- RNN at σ = 3 barely gates at all (κ ≈ 0.1).

Caveat: these are behavioural fits of 4 numbers per seed; they show which
summary of the evidence the gate behaves like, not that the state holds a
switch count. Figure: `overgating_profiles.png`.
