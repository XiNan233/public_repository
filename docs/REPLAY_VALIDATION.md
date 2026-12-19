# Historical-feature replay validation

The released principal runner was executed on one existing seed and delay 4 in each domain, at base ridge 0.001, using exact replay, correction-matched exact replay and RFD. All nine trajectories completed. Their 135 endpoint comparisons matched the recorded `core_endpoints.csv` references: the nine primary fractions matched exactly, and all secondary values matched within absolute tolerance 1e-12. No dataset test arrays, feature extraction, new seeds or parameter search were used.

- Image seed: 64511; Audio seed: 64611; Text seed: 64611.
- Numerical-library threads: one; GPU use: zero.
- Full comparisons: [replay_validation.csv](replay_validation.csv).
- Actual operation counts and per-domain process windows: [replay_computation.csv](replay_computation.csv).

The check contains 9 fits/trajectories and 240 episodes, with 213 head solves and 7,042 RFD SVDs (including the matched exact control's shadow sketch). The aggregate observed driver window was 43.125 seconds. These are additional reproduction costs, separate from the historical measurements reported in the article. The full five/six-candidate grids and auxiliary studies were not rerun by this check.

The expanded feature loader also passed array-equivalence, invalid-value, incomplete-directory and unused-test-member checks. At that validation stage, 45 distinct software tests passed. On the Windows host, the synthetic CLI test used a short temporary output path to accommodate the normal path-length limit.

Two further synthetic extraction-route cases check audio batch metadata (requested 16 maps to effective 4; requested 3 maps to effective 1). They use encoder stubs and do not encode historical data.
