import pandas as pd

df = pd.read_csv("cluster_output/clustered_happiness.csv")

cluster_colors = {
    0: "🔴 Cluster 0 – Low Happiness",
    1: "🟢 Cluster 1 – High Happiness",
    2: "🔵 Cluster 2 – Medium Happiness"
}

for cluster_id in sorted(df["Cluster"].unique()):
    print(f"\n{cluster_colors[cluster_id]}")
    countries = df[df["Cluster"] == cluster_id]["Country"].tolist()
    for country in countries:
        print(f" - {country}")