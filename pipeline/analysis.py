"""Breakdowns, significance tests and plots from the test-set predictions."""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "..", "results")
TABLES = os.path.join(HERE, "tables")
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

df = pd.read_parquet(os.path.join(RESULTS, "test_predictions.parquet"))
y = df.delay_min.values
M = {"Timetable": "pred: Timetable (assume on time)", "MTD estimate": "pred: MTD live estimate",
     "Lookup": "pred: Historical average lookup", "Linear reg.": "pred: Linear regression (baseline)",
     "LightGBM": "pred: LightGBM (all features)"}
COL = {"Timetable": "#9e9e9e", "MTD estimate": "#e07b39", "Lookup": "#c9b037",
       "Linear reg.": "#5b8bd0", "LightGBM": "#2a7f62"}
out = []


def mae(p, idx=slice(None)):
    return np.mean(np.abs(df[p].values[idx] - y[idx]))


# MAE by horizon
byh = pd.DataFrame({k: df.groupby("horizon").apply(lambda g: np.mean(np.abs(g[v] - g.delay_min)))
                    for k, v in M.items()})
byh.to_csv(os.path.join(RESULTS, "mae_by_horizon.csv"))
out.append("MAE by horizon (min)\n" + byh.round(3).to_string())

# MAE by whether MTD had live GPS for this trip at prediction time
df["live"] = np.where(df.mtd_monitored == 1, "MTD tracking the bus", "MTD showing schedule only")
bym = pd.DataFrame({k: df.groupby("live").apply(lambda g: np.mean(np.abs(g[v] - g.delay_min))) for k, v in M.items()})
bym["n"] = df.groupby("live").size()
bym.to_csv(os.path.join(RESULTS, "mae_by_monitored.csv"))
out.append("MAE by MTD tracking status\n" + bym.round(3).to_string())

# paired bootstrap, resampling whole bus blocks per day (examples on one block are correlated)
rng = np.random.default_rng(0)
cl = (df.svc_day + "|" + df.block_id.astype(str)).values
codes, inv = np.unique(cl, return_inverse=True)
errs = {k: np.abs(df[v].values - y) for k, v in M.items()}
sums = {k: np.bincount(inv, weights=e) for k, e in errs.items()}
cnt = np.bincount(inv)
B = 2000
lines = []
for other in ["MTD estimate", "Linear reg.", "Lookup", "Timetable"]:
    diffs = []
    for _ in range(B):
        s = rng.integers(0, len(codes), len(codes))
        w = np.bincount(s, minlength=len(codes))
        n = (w * cnt).sum()
        diffs.append(((w * sums[other]).sum() - (w * sums["LightGBM"]).sum()) / n)
    diffs = np.array(diffs)
    point = errs[other].mean() - errs["LightGBM"].mean()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = np.mean(diffs <= 0)
    lines.append(f"LightGBM vs {other}: MAE gain {point:.3f} min, 95% CI [{lo:.3f}, {hi:.3f}], "
                 f"one-sided p = {max(p, 1 / B):.4f} ({len(codes)} block-day clusters)")
out.append("Paired cluster bootstrap\n" + "\n".join(lines))

# using the 10th percentile as a 'leave by' time
lo_rule = {
    "LightGBM median": df["pred: LightGBM (all features)"].values,
    "LightGBM 10th pct": df.lgb_lo.values,
    "MTD estimate": df["pred: MTD live estimate"].values,
    "Timetable": np.zeros(len(df)),
}
rule = pd.DataFrame({k: {"missed bus (%)": 100 * np.mean(y < p - 2),
                         "avg wait at stop (min)": np.mean(np.clip(y - p, 0, None))}
                     for k, p in lo_rule.items()}).T
rule.to_csv(os.path.join(RESULTS, "leave_by_rule.csv"))
out.append("Planning rule: arrive at the predicted time\n" + rule.round(3).to_string())

# coverage by horizon
cov = df.groupby("horizon").apply(lambda g: 100 * np.mean((g.delay_min >= g.lgb_lo) & (g.delay_min <= g.lgb_hi)))
out.append("80% range coverage by horizon (%)\n" + cov.round(1).to_string())

# per route (routes with enough test examples)
rt = df.groupby("route_short").apply(lambda g: pd.Series({
    "n": len(g), "mean delay": g.delay_min.mean(),
    "MTD MAE": np.mean(np.abs(g["pred: MTD live estimate"] - g.delay_min)),
    "LightGBM MAE": np.mean(np.abs(g["pred: LightGBM (all features)"] - g.delay_min))}))
rt = rt[rt.n >= 300].sort_values("n", ascending=False)
rt.to_csv(os.path.join(RESULTS, "mae_by_route.csv"))
out.append("By route (n >= 300)\n" + rt.round(2).to_string())

# worst cases
e = np.abs(df["pred: LightGBM (all features)"] - y)
df["abs_err"] = e
big = df[e > 6]
out.append(f"Errors over 6 min: {len(big)} of {len(df)} ({100*len(big)/len(df):.1f}%), "
           f"mean actual delay of those {big.delay_min.mean():.1f} min, "
           f"share where MTD was tracking {100*(big.mtd_monitored==1).mean():.0f}%")
hr = df.groupby("hour").apply(lambda g: pd.Series({"n": len(g), "LightGBM MAE": g.abs_err.mean(),
                                                  "mean delay": g.delay_min.mean()}))
hr.to_csv(os.path.join(RESULTS, "mae_by_hour.csv"))

open(os.path.join(RESULTS, "analysis.txt"), "w").write("\n\n".join(out) + "\n")
print("\n\n".join(out))

# ---------- plots ----------
# 1. MAE by horizon
fig, ax = plt.subplots(figsize=(8, 5))
x = np.arange(3)
wd = 0.16
for i, k in enumerate(M):
    ax.bar(x + (i - 2) * wd, byh[k].values, wd, label=k, color=COL[k])
ax.set_xticks(x, ["15 min ahead", "30 min ahead", "45 min ahead"])
ax.set_ylabel("Mean absolute error (minutes)")
ax.set_title("Test days (Dec 8 and 9): error by how far ahead we predict")
ax.legend(frameon=False, ncol=3, fontsize=11, loc="upper left")
ax.set_ylim(0, byh.values.max() * 1.25)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_mae_by_horizon.png"), dpi=200)

# 2. ablation
tt = pd.read_csv(os.path.join(RESULTS, "test_results.csv"), index_col=0)
ab = tt.loc[[i for i in tt.index if i.startswith("LightGBM") or i.startswith("  without")], "MAE"]
fig, ax = plt.subplots(figsize=(8, 4))
names = [i.strip() for i in ab.index]
ax.barh(names[::-1], ab.values[::-1], color=["#9ccbb7"] * (len(ab) - 1) + ["#2a7f62"])
for i, v in enumerate(ab.values[::-1]):
    ax.text(v + 0.005, i, f"{v:.2f}", va="center")
ax.set_xlim(1.7, ab.max() + 0.08)
ax.set_xlabel("Test MAE (minutes)")
ax.set_title("Ablation: which feature groups matter")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_ablation.png"), dpi=200)

# 3. error distribution
fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(-10, 10, 81)
for k in ["Timetable", "MTD estimate", "LightGBM"]:
    ax.hist(df[M[k]] - y, bins=bins, histtype="step", lw=2.2, label=k, color=COL[k])
ax.axvline(0, color="k", lw=0.8)
ax.set_xlabel("Predicted minus actual delay (minutes); right of 0 = bus came earlier than predicted")
ax.set_ylabel("Number of predictions")
ax.set_title("Prediction errors on the test days")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_error_hist.png"), dpi=200)

# 4. one example day at one stop: actual vs predicted (30 min ahead)
d30 = df[(df.horizon == 30)].copy()
top = d30.groupby(["svc_day", "stop_id", "route_short"]).size().sort_values().index[-1]
s = d30[(d30.svc_day == top[0]) & (d30.stop_id == top[1]) & (d30.route_short == top[2])].sort_values("scheduled")
tloc = s.scheduled.dt.tz_convert("America/Chicago")
fig, ax = plt.subplots(figsize=(9, 5))
ax.fill_between(tloc, s.lgb_lo, s.lgb_hi, color="#2a7f62", alpha=0.18, label="LightGBM 80% range")
ax.plot(tloc, s.delay_min, "o-", color="k", ms=4, lw=1, label="Actual delay")
ax.plot(tloc, s["pred: LightGBM (all features)"], "-", color="#2a7f62", lw=2, label="LightGBM")
ax.plot(tloc, s["pred: MTD live estimate"], "--", color="#e07b39", lw=2, label="MTD estimate")
ax.set_ylabel("Delay (minutes)")
names = pd.read_csv(os.path.join(HERE, "..", "gtfs", "stops.txt"), usecols=["stop_id", "stop_name"]).set_index("stop_id").stop_name
ax.set_title(f"Route {top[2]} at {names.get(top[1], top[1])}, {pd.Timestamp(top[0]):%b %-d}, 30 min ahead", fontsize=13)
import matplotlib.dates as mdates
ax.xaxis.set_major_formatter(mdates.DateFormatter("%-I %p", tz="America/Chicago"))
ax.legend(frameon=False, fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_example_day.png"), dpi=200)

# 5. feature importance
fi = pd.read_csv(os.path.join(RESULTS, "feature_importance.csv"), index_col=0).iloc[:, 0].head(10)
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(fi.index[::-1], fi.values[::-1], color="#2a7f62")
ax.set_xlabel("Share of total gain (%)")
ax.set_title("LightGBM: top 10 features")
fig.tight_layout()
fig.savefig(os.path.join(RESULTS, "fig_feature_importance.png"), dpi=200)
print("plots saved")
