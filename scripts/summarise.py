"""Prints the README tables from results/*.csv."""
import csv, glob, statistics as st
from collections import defaultdict

def table(path, keys):
    g = defaultdict(list)
    for r in csv.DictReader(open(path)):
        g[tuple(r[k] for k in keys)].append(r)
    return g

for path in sorted(glob.glob("results/guard_*.csv")):
    print("\n" + path)
    print("| Fault | Falls, no guard | Falls, C++ guard | Falls, Rust guard | Torque demand over limit, no guard -> guard |\n|---|---|---|---|---|")
    g = table(path, ["fault", "guard"])
    for fault in dict.fromkeys(k[0] for k in g):
        falls = [f"{sum(int(x['fell']) for x in g[fault, n])}/{len(g[fault, n])}" for n in ("off", "cpp", "rust")]
        tau = [st.mean(float(x["over_torque_pct"]) for x in g[fault, n]) for n in ("off", "cpp")]
        print(f"| {fault} | {' | '.join(falls)} | {tau[0]:.2f}% -> {tau[1]:.2f}% |")
    print("distance without faults [m]:", {n: round(st.mean(float(x["distance_m"]) for x in g["none", n]), 2) for n in ("off", "cpp")})
print("\n| Estimator model | Push | Mean error | Direction error | Detected | Median detection time | Runs with a false alarm | Falls |\n|---|---|---|---|---|---|---|---|")
for (model, push), v in table("results/force.csv", ["model", "push_N"]).items():
    ok = [x for x in v if x["mean_error_N"] not in ("nan", "-nan")]
    m = lambda k: st.mean(float(x[k]) for x in ok)
    det = [float(x["detect_ms"]) for x in v if float(x["detect_ms"]) >= 0]
    false = sum(float(x["max_force_without_push_N"]) > 10 for x in v)
    print(f"| {model} | {push} N | {m('mean_error_N'):.1f} N | {m('angle_error_deg'):.0f} deg | {len(det)}/{len(v)} | {f'{st.median(det):.0f} ms' if det else '-'} | {false}/{len(v)} | {sum(int(x['fell']) for x in v)}/{len(v)} |")
print("\n" + open("results/timing.csv").read())
