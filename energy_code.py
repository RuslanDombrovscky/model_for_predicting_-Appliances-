
# -*- coding: utf-8 -*-
# Прогнозирование Appliances и lights — датасет UCI "Appliances Energy Prediction"
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

sns.set_style("whitegrid")

# ---------- 1. Загрузка ----------
URL = ("https://archive.ics.uci.edu/ml/machine-learning-databases/00374/"
       "energydata_complete.csv")
df = pd.read_csv(URL, parse_dates=["date"])
print(df.shape)                       # (19735, 29)
print(df.isnull().sum().sum())        # пропусков нет

# ---------- 2. Временные признаки ----------
df["hour"] = df["date"].dt.hour + df["date"].dt.minute / 60
df["dow"] = df["date"].dt.day_of_week
df["month"] = df["date"].dt.month
df["is_weekend"] = (df["dow"] >= 5).astype(int)

base_feats = [c for c in df.columns if c not in
              ("date", "Appliances", "lights")]
time_feats = base_feats + ["hour", "dow", "month", "is_weekend"]

def run(X, y, tag):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "LinearRegression": LinearRegression(),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, max_depth=6, learning_rate=0.08, random_state=42),
        "RandomForest": RandomForestRegressor(
            n_estimators=200, min_samples_leaf=3, random_state=42, n_jobs=-1),
    }
    rows, preds = [], {}
    for name, m in models.items():
        m.fit(Xtr, ytr)
        p = m.predict(Xte)
        rows.append({"Цель": tag, "Модель": name,
                     "R2": round(r2_score(yte, p), 3),
                     "RMSE": round(np.sqrt(mean_squared_error(yte, p)), 2),
                     "MAE": round(mean_absolute_error(yte, p), 2)})
        preds[name] = (yte, p)
        if name == "RandomForest":
            imp = pd.Series(m.feature_importances_, index=X.columns)
            print(f"\n[{tag}] важность признаков RF (top-10):\n",
                  imp.sort_values(ascending=False).head(10).round(3))
    return pd.DataFrame(rows), preds

res_A, preds_A = run(df[time_feats], df["Appliances"], "Appliances")
res_L, preds_L = run(df[time_feats], df["lights"], "lights")
print("\n=== Сводка ===")
print(pd.concat([res_A, res_L]).to_string(index=False))

# ---------- 3. Диагностика ----------
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, (tag, preds) in zip(axes, [("Appliances", preds_A), ("lights", preds_L)]):
    yte, p = preds["RandomForest"]
    idx = np.random.choice(len(yte), 800, replace=False)
    ax.scatter(yte[idx], p[idx], s=18, alpha=0.4)
    lim = max(yte.max(), p.max())
    ax.plot([0, lim], [0, lim], "k--")
    ax.set_xlabel("Факт, Wh"); ax.set_ylabel("Прогноз, Wh")
    ax.set_title(f"RandomForest: {tag}")
plt.savefig("pred_scatter.png", dpi=140, bbox_inches="tight"); plt.close()

prof = df.assign(h=df["hour"].round()).groupby("h")[["Appliances", "lights"]].mean()
fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(prof.index, prof["Appliances"], label="Appliances, Wh")
ax.plot(prof.index, prof["lights"] * 8, label="lights × 8, Wh")  # разные масштабы
ax.set_xlabel("Час суток"); ax.legend()
plt.savefig("daily_profile.png", dpi=140, bbox_inches="tight"); plt.close()