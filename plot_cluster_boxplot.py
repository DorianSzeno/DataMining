import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# CSV-Datei laden
df = pd.read_csv("cluster_output/clustered_happiness.csv")

# Verfügbare Spalten ausgeben (optional für Debugging)
print("Spaltennamen:", df.columns)

# Boxplot erstellen
plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x="Cluster", y="Happiness Score", palette="viridis")
plt.title("Verteilung der Happiness Scores pro Cluster", fontsize=14)
plt.xlabel("Cluster-ID")
plt.ylabel("Happiness Score")
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()

# Plot anzeigen und speichern
plt.savefig("cluster_output/boxplot_cluster_happiness.png")
plt.show()