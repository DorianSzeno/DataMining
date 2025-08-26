# cluster_analysis.py

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import umap.umap_ as umap  
import os

# 📥 Daten laden
DATA_PATH = "data/cleaned/merged_happiness.csv"
df = pd.read_csv(DATA_PATH)

# 🌍 Nur Länder ohne fehlende Werte
features = [
    "GDP per Capita", "Social Support", "Life Expectancy",
    "Freedom", "Generosity", "Perceptions of Corruption"
]

df_filtered = df.dropna(subset=features + ["Country", "Year", "Happiness Score"])


X = StandardScaler().fit_transform(df_filtered[features])

kmeans = KMeans(n_clusters=3, random_state=42)
df_filtered["Cluster"] = kmeans.fit_predict(X)

reducer = umap.UMAP(random_state=42)
embedding = reducer.fit_transform(X)

df_filtered["UMAP-1"] = embedding[:, 0]
df_filtered["UMAP-2"] = embedding[:, 1]

os.makedirs("cluster_output", exist_ok=True)
plt.figure(figsize=(10, 6))
scatter = plt.scatter(
    df_filtered["UMAP-1"], df_filtered["UMAP-2"],
    c=df_filtered["Cluster"], cmap="viridis", alpha=0.7
)
plt.title("Ländercluster nach sozioökonomischen Faktoren (UMAP + KMeans)")
plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.colorbar(scatter, label="Cluster-ID")
plt.savefig("cluster_output/cluster_umap.png", dpi=300)
plt.close()

df_filtered.to_csv("cluster_output/clustered_happiness.csv", index=False)
print("✅ Cluster-Analyse abgeschlossen. Ergebnisse gespeichert unter /cluster_output")