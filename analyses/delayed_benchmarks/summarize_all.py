"""Summarize JSON outputs produced by run_deep_and_baselines.py and run_sensor_stats_and_realism.py."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE
deep = json.loads((OUT / "deep_clean_benchmarks.json").read_text(encoding="utf-8"))
sens = json.loads((OUT / "sensor_stats_and_realism.json").read_text(encoding="utf-8"))

print("=== CLEAN DEEP BENCHMARKS: FRIEDMAN + HOLM + WEAK IQ ===")
for k, d in deep.items():
    if k == "multirank_ablation_20ng":
        continue
    fhq = d["friedman_holm_q"]
    fho = d["friedman_holm_old"]
    fhq_ex = d["friedman_holm_q_vs_exact"]
    iq = d["iq_weak_held"]
    comp_n, comp_d = d["arr_compressed_ep19"]
    print(
        f"\n[{k}] clean={d['clean_counts']} frob_err={d['frob_id_max_err']:.2e} "
        f"dual_dom={d['strict_dual_dom']} | G={d['realized_G_mean_pct']:.2f}% "
        f"Exact_AH={d['methods']['exact']['held_ah_implied']:.1f}% | arr_comp@ep19={comp_n}/{comp_d} "
        f"| IQ_weak={iq['mean_diff']:+.2f} CI={np.round(iq['bca_ci95'],2).tolist()} p={iq['wilcoxon_p']:.4g}"
    )
    print(f"   Friedman Q: stat={fhq['friedman_stat']:.2f}, p={fhq['friedman_p']:.3e} | Old: stat={fho['friedman_stat']:.2f}, p={fho['friedman_p']:.3e}")
    for m, row in d["methods"].items():
        if m in ("signal_opt", "global_rfd", "exact_beta", "ranpac_la_25", "ranpac_la_50", "ranpac_la_75", "ranpac_la_100"):
            continue
        dq_r = fhq["holm_vs_ref"].get(m)
        dq_e = fhq_ex["holm_vs_ref"].get(m)
        r_str = f"vsRFD={dq_r['mean_diff']:+.2f}(pH={dq_r['holm_p']:.3g})" if dq_r else "REF_RFD"
        e_str = f"vsEx={dq_e['mean_diff']:+.2f}(pH={dq_e['holm_p']:.3g})" if dq_e else "REF_EX"
        print(f"   {m:15s} lam={str(row['locked_lam']):14s} | Q={row['held_q_mean']:5.2f}±{row['held_q_sd']:4.2f} Old={row['held_old_mean']:5.2f} | {r_str:24s} | {e_str}")

if "multirank_ablation_20ng" in deep:
    print("\n=== MULTI-RANK COMPRESSION ABLATION (20NEWSGROUPS q_cap=64, d=4) ===")
    for rk, d in deep["multirank_ablation_20ng"].items():
        cn, cd = d["arr_compressed_ep19"]
        ms = d["methods"]
        print(
            f"  {rk:3s}: comp={100*cn/max(cd,1):5.1f}% ({cn}/{cd}) | "
            f"Exact={ms['exact']['held_q_mean']:.2f}/{ms['exact']['held_old_mean']:.2f}, "
            f"Frob={ms['frob_rfd']['held_q_mean']:.2f}/{ms['frob_rfd']['held_old_mean']:.2f}, "
            f"P25={ms['pareto_25']['held_q_mean']:.2f}/{ms['pareto_25']['held_old_mean']:.2f}, "
            f"RFD={ms['rfd']['held_q_mean']:.2f}/{ms['rfd']['held_old_mean']:.2f}, "
            f"RanPAC-LA={ms['ranpac_la']['held_q_mean']:.2f}/{ms['ranpac_la']['held_old_mean']:.2f}, "
            f"SLDA={ms['slda']['held_q_mean']:.2f}/{ms['slda']['held_old_mean']:.2f}"
        )

print("\n=== HAPT CONFIRMATION FORMAL STATS (n=15) ===")
for v, d in sens["hapt"]["views"].items():
    iq = d["iq_contrast_stats"]
    print(f"\n[HAPT {v}] IQ={iq['mean_diff']:+.2f} BCa={np.round(iq['bca_ci95'],2).tolist()} perm_p={iq['perm_p']:.2e} dz={iq['cohen_dz']:.2f}")
    for tk in ("tost_rfd_vs_exactbeta_q_001", "tost_rfd_vs_exactbeta_old_001", "tost_rfd_vs_exactbeta_q_10", "tost_rfd_vs_exactbeta_old_10"):
        t = d[tk]
        print(f"   {tk}: diff={t['mean_diff']:+.3f}, t_p={t['tost_p']:.3g}(eq={t['equivalent']}), W_p={t['wilcoxon_tost_p']:.3g}(np_eq={t['nonparam_equiv']}), shapiro_p={t['shapiro_p']:.3g}")

print("\n=== STOCHASTIC & BURSTY DELAYS (n=100) ===")
for rn, r in sens["stochastic_delays"]["regimes"].items():
    print(
        f"  {rn:11s}: n+={r['n_pos_G']}/{r['n_seeds']} G={r['G_mean']:.2f}±{r['G_se']:.2f}% "
        f"A_H={r['AH_mean']:.2f}% Q={r['Q_exact_mean']:.2f}% | "
        f"post-enq mean={r['queue_mean']:.1f} peak={r['queue_peak_mean']:.1f} ({r['peak_to_mean_ratio']:.2f}x) | "
        f"SS peak={r['queue_ss_peak_mean']:.1f} ({r['ss_peak_to_mean_ratio']:.2f}x)"
    )
