"""Summarize the HAPT gyroscope development widths on their common schedules."""
from pathlib import Path
import argparse
import csv
from decimal import Decimal
from statistics import mean

ARMS = ("exact", "exact_plus_beta", "fd", "fd_plus_beta")
RIDGES = (Decimal(".001"), Decimal("10"))
SCHEDULES = {(s,d) for s in (81241,81247,81257) for d in (4,8)}
CAP = 2359296


def rows_at_width(file, width):
    with file.open(encoding="utf-8", newline="") as stream:
        return [r for r in csv.DictReader(stream)
                if r["phase"]=="development" and r["modality"]=="gyroscope" and r["arm"] in ARMS
                and Decimal(r["base"]) in RIDGES and int(r.get("width",width))==width]


def write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarize(reference, wide, output):
    summaries, effects = [], []
    for width, path in ((128,reference),(1024,wide)):
        rows = rows_at_width(path,width)
        if len(rows)!=48:
            raise ValueError(f"Width {width} requires 48 development rows")
        for ridge in RIDGES:
            q={}
            for arm in ARMS:
                condition=[r for r in rows if r["arm"]==arm and Decimal(r["base"])==ridge]
                if len(condition)!=6 or {(int(r["seed"]),int(r["delay"])) for r in condition}!=SCHEDULES:
                    raise ValueError(f"Missing, extra or duplicate conditions at {width}/{ridge}/{arm}")
                avg_q, avg_old, avg_charge = [mean(Decimal(r[k]) for r in condition) for k in
                                               ("Q_percent","old_closed_percent","avg_scheduled_charge_bytes")]
                q[arm]=avg_q
                peak=max(int(r["all_charged_peak_bytes"]) for r in condition)
                events=sum(int(r["charged_cap_violations"]) for r in condition)
                if (peak>CAP)!=(events>0):
                    raise ValueError("Inconsistent state peak and exceedance counts")
                summaries.append({"width":width,"rank":4,"base":ridge,"arm":arm,"schedule_delay_pairs":6,
                                  "Q_percent":f"{avg_q:.6f}","old_closed_percent":f"{avg_old:.6f}",
                                  "mean_scheduled_bytes":f"{avg_charge:.3f}","maximum_charge_bytes":peak,
                                  "conditions_over_cap":sum(int(r["all_charged_peak_bytes"])>CAP for r in condition),
                                  "cap_exceedances":events})
            sketch_gain=q["fd_plus_beta"]-q["fd"]
            exact_gain=q["exact_plus_beta"]-q["exact"]
            effects.append({"width":width,"rank":4,"base":ridge,"correction_with_sketch_pp":f"{sketch_gain:.6f}",
                            "correction_with_full_moments_pp":f"{exact_gain:.6f}",
                            "interaction_pp":f"{sketch_gain-exact_gain:.6f}"})
    output.mkdir(parents=True,exist_ok=True)
    write(output/"width_summary.csv",summaries)
    write(output/"interaction_summary.csv",effects)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True,help="Published HAPT condition_endpoints.csv")
    parser.add_argument("--wide",type=Path,required=True,help="Width-1024 conditions.csv")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    summarize(args.reference,args.wide,args.output)

