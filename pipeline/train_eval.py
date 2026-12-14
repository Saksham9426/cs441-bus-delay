"""Train the reference methods, the linear baseline and LightGBM, tune on the
validation day, then evaluate once on the test days."""
import os
import json
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline

HERE = os.path.dirname(os.path.abspath(__file__))
TABLES = os.path.join(HERE, "tables")
RESULTS = os.path.join(HERE, "..", "results")
os.makedirs(RESULTS, exist_ok=True)

TRAIN = ["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04", "2026-12-05", "2026-12-06"]
VAL = ["2026-12-07"]
TEST = ["2026-12-08", "2026-12-09"]

CAT = ["route_short", "stop_id", "direction"]
MTD = ["mtd_delay", "mtd_monitored"]
VEH = ["veh_dist_km", "veh_on_trip", "veh_seen"]
PREV = ["prev_same_stop", "prev3_same_stop", "prev_same_stop_age", "prev5_route", "prev10_all"]
WX = ["temperature_2m", "precipitation", "snowfall", "snow_depth", "wind_speed_10m"]
TIME = ["horizon", "hour", "minute_of_day", "dow", "weekend"]
ALL = CAT + MTD + VEH + PREV + WX + TIME

ABLATIONS = {
    "LightGBM (all features)": ALL,
    "  without MTD estimate": [f for f in ALL if f not in MTD],
    "  without earlier-bus delays": [f for f in ALL if f not in PREV],
    "  without bus location": [f for f in ALL if f not in VEH],
    "  without weather": [f for f in ALL if f not in WX],
}


def metrics(y, p, lo=None, hi=None):
    e = p - y
    out = {
        "MAE": np.mean(np.abs(e)),
        "RMSE": np.sqrt(np.mean(e ** 2)),
        "within 2 min (%)": 100 * np.mean(np.abs(e) <= 2),
        "missed bus (%)": 100 * np.mean(y < p - 2),
    }
    if lo is not None:
        out["80% range coverage (%)"] = 100 * np.mean((y >= lo) & (y <= hi))
        out["range width (min)"] = np.mean(hi - lo)
    return out


def lgb_data(df, feats):
    X = df[feats].copy()
    for c in CAT:
        if c in X:
            X[c] = X[c].astype("category")
    return X


def fit_lgb(tr, feats, params, objective="l1", alpha=None, rounds=None, va=None):
    cats = [c for c in CAT if c in feats]
    Xtr = lgb_data(tr, feats)
    p = dict(objective=objective, verbose=-1, seed=0, **params)
    if alpha is not None:
        p["alpha"] = alpha
    dtr = lgb.Dataset(Xtr, tr.delay_min, categorical_feature=cats)
    if va is not None:
        Xva = lgb_data(va, feats)
        for c in cats:
            Xva[c] = pd.Categorical(Xva[c], categories=Xtr[c].cat.categories)
        dva = lgb.Dataset(Xva, va.delay_min, categorical_feature=cats, reference=dtr)
        m = lgb.train(p, dtr, 3000, valid_sets=[dva],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
        return m, m.best_iteration
    m = lgb.train(p, dtr, rounds)
    return m, rounds


def pred_lgb(m, df, feats, ref):
    X = lgb_data(df, feats)
    Xr = lgb_data(ref, feats)
    for c in CAT:
        if c in X:
            X[c] = pd.Categorical(X[c], categories=Xr[c].cat.categories)
    return m.predict(X)


def lookup_fit(tr):
    keys = [["route_short", "stop_id", "hour", "weekend"], ["route_short", "stop_id"], ["route_short"]]
    tabs = [tr.groupby(k).delay_min.mean().rename(f"m{i}") for i, k in enumerate(keys)]
    return keys, tabs, tr.delay_min.mean()


def lookup_pred(model, df):
    keys, tabs, glob = model
    p = pd.Series(np.nan, index=df.index)
    for k, t in zip(keys, tabs):
        v = df[k].merge(t, left_on=k, right_index=True, how="left")[t.name]
        p = p.fillna(pd.Series(v.values, index=df.index))
    return p.fillna(glob).values


def linear_fit(tr, feats):
    num = [f for f in feats if f not in CAT + ["hour", "dow"]]
    cat = [f for f in feats if f in CAT] + ["hour", "dow"]

    def prep(df):
        X = df[num + cat].copy()
        for c in num:
            X[c + "_missing"] = X[c].isna().astype(float)
            X[c] = X[c].fillna(0)
        for c in cat:
            X[c] = X[c].astype(str)
        return X

    Xtr = prep(tr)
    numc = [c for c in Xtr.columns if c not in cat]
    ct = ColumnTransformer([("num", StandardScaler(), numc),
                            ("cat", OneHotEncoder(handle_unknown="ignore"), cat)])
    m = make_pipeline(ct, Ridge(alpha=1.0)).fit(Xtr, tr.delay_min)
    return m, prep


def evaluate_all(tr, te, params, rounds, quant_rounds):
    """Fit everything on `tr` and return predictions on `te`."""
    preds = {}
    preds["Timetable (assume on time)"] = np.zeros(len(te))
    preds["MTD live estimate"] = te.mtd_delay.fillna(0).values
    preds["Historical average lookup"] = lookup_pred(lookup_fit(tr), te)
    lin, prep = linear_fit(tr, ALL)
    preds["Linear regression (baseline)"] = lin.predict(prep(te))
    models = {}
    for name, feats in ABLATIONS.items():
        m, _ = fit_lgb(tr, feats, params, rounds=rounds[name])
        preds[name] = pred_lgb(m, te, feats, tr)
        models[name] = m
    lo_m, _ = fit_lgb(tr, ALL, params, "quantile", 0.1, rounds=quant_rounds)
    hi_m, _ = fit_lgb(tr, ALL, params, "quantile", 0.9, rounds=quant_rounds)
    lo = pred_lgb(lo_m, te, ALL, tr)
    hi = pred_lgb(hi_m, te, ALL, tr)
    p = preds["LightGBM (all features)"]
    lo, hi = np.minimum(lo, p), np.maximum(hi, p)
    return preds, lo, hi, models["LightGBM (all features)"]


def table(te, preds, lo, hi):
    rows = {}
    for name, p in preds.items():
        if name == "LightGBM (all features)":
            rows[name] = metrics(te.delay_min.values, p, lo, hi)
        else:
            rows[name] = metrics(te.delay_min.values, p)
    return pd.DataFrame(rows).T


def main():
    ex = pd.read_parquet(os.path.join(TABLES, "examples.parquet"))
    ex["route_short"] = ex.route_short.astype(str)
    tr = ex[ex.svc_day.isin(TRAIN)].reset_index(drop=True)
    va = ex[ex.svc_day.isin(VAL)].reset_index(drop=True)
    te = ex[ex.svc_day.isin(TEST)].reset_index(drop=True)
    print("train/val/test examples:", len(tr), len(va), len(te))

    # tune on the validation day
    grid = [dict(learning_rate=0.03, num_leaves=nl, min_data_in_leaf=md, feature_fraction=0.8,
                 bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0)
            for nl in [15, 31, 63] for md in [20, 50, 100]]
    tuning = []
    for g in grid:
        m, it = fit_lgb(tr, ALL, g, va=va)
        mae = np.mean(np.abs(pred_lgb(m, va, ALL, tr) - va.delay_min))
        tuning.append({**g, "best_rounds": it, "val_MAE": mae})
        print(g["num_leaves"], g["min_data_in_leaf"], it, round(mae, 4))
    tuning = pd.DataFrame(tuning).sort_values("val_MAE")
    tuning.to_csv(os.path.join(RESULTS, "tuning.csv"), index=False)
    best = tuning.iloc[0]
    params = {k: best[k] for k in grid[0]}
    params["num_leaves"] = int(params["num_leaves"])
    params["min_data_in_leaf"] = int(params["min_data_in_leaf"])
    params["bagging_freq"] = int(params["bagging_freq"])

    rounds = {}
    for name, feats in ABLATIONS.items():
        _, it = fit_lgb(tr, feats, params, va=va)
        rounds[name] = max(it, 50)
    _, qit = fit_lgb(tr, ALL, params, "quantile", 0.5, va=va)

    # validation table (models trained on Dec 1-6)
    vp, vlo, vhi, _ = evaluate_all(tr, va, params, rounds, max(qit, 50))
    vt = table(va, vp, vlo, vhi)
    vt.to_csv(os.path.join(RESULTS, "validation_results.csv"))
    print("\nVALIDATION (Dec 7)\n", vt.round(3).to_string())

    # final: retrain on Dec 1-7 with the chosen settings, test once on Dec 8-9
    trva = pd.concat([tr, va], ignore_index=True)
    scale = len(trva) / len(tr)
    rounds_f = {k: int(v * scale) for k, v in rounds.items()}
    tp, lo, hi, final = evaluate_all(trva, te, params, rounds_f, int(max(qit, 50) * scale))
    tt = table(te, tp, lo, hi)
    tt.to_csv(os.path.join(RESULTS, "test_results.csv"))
    print("\nTEST (Dec 8-9)\n", tt.round(3).to_string())

    out = te[["trip_id", "stop_id", "route_short", "scheduled", "actual", "svc_day", "horizon",
              "delay_min", "mtd_delay", "mtd_monitored", "ever_monitored", "hour", "block_id"]].copy()
    for name, p in tp.items():
        out["pred: " + name.strip()] = p
    out["lgb_lo"], out["lgb_hi"] = lo, hi
    out.to_parquet(os.path.join(RESULTS, "test_predictions.parquet"))

    imp = pd.Series(final.feature_importance("gain"), index=final.feature_name())
    (imp / imp.sum() * 100).sort_values(ascending=False).to_csv(os.path.join(RESULTS, "feature_importance.csv"))
    json.dump({"params": params, "rounds_final": rounds_f}, open(os.path.join(RESULTS, "chosen_settings.json"), "w"),
              indent=1, default=float)


if __name__ == "__main__":
    main()
