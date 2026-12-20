import pandas as pd, mlflow

df = pd.read_csv("ml/data/openaq_maroc.csv", parse_dates=["datetime"])
df = df.drop(columns=["um003"], errors="ignore").sort_values(["location_id", "datetime"])
lignes_brutes = len(df)

# Nettoyage : valeurs impossibles -> manquantes, puis petits trous combles (max 3 h)
for c in ["pm1", "pm10", "pm25"]:
    df.loc[(df[c] < 0) | (df[c] > 1000), c] = None
num = ["pm1", "pm10", "pm25", "relativehumidity", "temperature"]
df[num] = df.groupby("location_id")[num].transform(lambda s: s.interpolate(limit=3))

# Features temporelles et historiques
df["heure"] = df["datetime"].dt.hour
df["jour_semaine"] = df["datetime"].dt.dayofweek
df["mois"] = df["datetime"].dt.month
g = df.groupby("location_id")["pm25"]
for k in [1, 3, 24]:
    df[f"pm25_lag{k}"] = g.shift(k)
df["pm25_moy24h"] = g.transform(lambda s: s.rolling(24, min_periods=12).mean())

# Cible : PM2.5 de l'heure suivante + classe de qualite
df["cible_pm25"] = g.shift(-1)
df["classe"] = pd.cut(df["cible_pm25"], [-1, 12, 35.4, 10000], labels=["bon", "moyen", "mauvais"])
df = df.dropna(subset=["pm25", "pm25_lag1", "pm25_lag24", "cible_pm25"])

# Decoupage chronologique 80 / 20
coupure = df["datetime"].quantile(0.8)
train, test = df[df["datetime"] <= coupure], df[df["datetime"] > coupure]
train.to_csv("ml/data/train.csv", index=False)
test.to_csv("ml/data/test.csv", index=False)
print("Lignes brutes :", lignes_brutes, "| apres nettoyage :", len(df))
print("Train :", len(train), "| Test :", len(test), "| coupure :", coupure)
print(df["classe"].value_counts())

mlflow.set_tracking_uri("http://localhost:5000")
mlflow.set_experiment("kan25-preparation-donnees")
with mlflow.start_run(run_name="prep-openaq-maroc"):
    mlflow.log_params({"source": "OpenAQ", "stations": 3, "cible": "pm25 h+1", "split": "chronologique 80/20"})
    mlflow.log_metrics({"lignes_brutes": lignes_brutes, "lignes_propres": len(df), "train": len(train), "test": len(test)})
    try:
        mlflow.log_artifact("ml/data/train.csv"); mlflow.log_artifact("ml/data/test.csv")
    except Exception as e:
        print("Artefacts non envoyes :", e)
print("OK - run enregistre dans MLflow")
