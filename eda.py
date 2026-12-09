from pathlib import Path

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

# 1. Sonuc klasorlerinin olusturulmasi
Path("data").mkdir(exist_ok=True)
Path("results/eda").mkdir(parents=True, exist_ok=True)

# 2. Veri setinin yuklenmesi
dataset = load_breast_cancer(as_frame=True)
df = dataset.data.copy()

# 0 = Benign, 1 = Malign
df["diagnosis"] = (dataset.target == 0).astype(int)

df.to_csv("data/breast_cancer.csv", index=False)

# 3. Veri setinin genel ozellikleri
print("\n=== VERI SETININ GENEL OZELLIKLERI ===")
print("Ornek sayisi:", df.shape[0])
print("Bagimsiz degisken sayisi:", dataset.data.shape[1])
print("Eksik veri sayisi:", df.isnull().sum().sum())
print("Tekrarlanan gozlem sayisi:", df.duplicated().sum())
print("Tekrarlanan ozellik satiri:", dataset.data.duplicated().sum())

# 4. Sinif dagilimi
print("\n=== SINIF DAGILIMI ===")
counts = df["diagnosis"].value_counts().sort_index()
print("Benign:", counts[0])
print("Malign:", counts[1])

print("\nYuzdelik dagilim:")
print(df["diagnosis"].value_counts(normalize=True).sort_index() * 100)

# 5. Egitim ve test verilerinin ayrilmasi
train, test = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["diagnosis"]
)

train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)

print("\n=== EGITIM VE TEST VERILERI ===")
print("Egitim ornek sayisi:", len(train))
print("Test ornek sayisi:", len(test))

# 6. Tanimlayici istatistikler
X_train = train.drop(columns="diagnosis")
statistics = X_train.describe().T
statistics.to_csv("results/eda/descriptive_statistics.csv")

print("\n=== TANIMLAYICI ISTATISTIKLER ===")
print(statistics.round(3).to_string())

# 7. Sinif dagilimi grafigi
sns.set_theme(style="whitegrid")

plt.figure(figsize=(7, 5))
plt.bar(
    ["Benign", "Malign"],
    [counts[0], counts[1]],
    color=["#2A9D8F", "#E76F51"]
)
plt.title("Class Distribution")
plt.ylabel("Number of Samples")

for i, value in enumerate([counts[0], counts[1]]):
    plt.text(i, value + 5, str(value), ha="center")

plt.ylim(0, max(counts) * 1.15)
plt.tight_layout()
plt.savefig("results/eda/class_distribution.png", dpi=300)
plt.close()

# 8. Korelasyon matrisi
correlation = X_train.corr()
correlation.to_csv("results/eda/correlation_matrix.csv")

plt.figure(figsize=(20, 17))
sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    vmin=-1,
    vmax=1
)
plt.title("Feature Correlation Matrix - Training Data")
plt.tight_layout()
plt.savefig("results/eda/correlation_matrix.png", dpi=300)
plt.close()

# 9. Degiskenlerin tani ile korelasyonu
target_corr = train.corr()["diagnosis"].drop("diagnosis")
target_corr = target_corr.reindex(
    target_corr.abs().sort_values(ascending=False).index
)

target_corr.to_csv("results/eda/target_correlation.csv")

print("\n=== TANI ILE EN GUCLU KORELASYONLAR ===")
print(target_corr.head(10).round(4))

plt.figure(figsize=(10, 7))
target_corr.head(10).sort_values().plot(
    kind="barh", color="#457B9D"
)
plt.title("Top 10 Features by Absolute Target Correlation")
plt.xlabel("Pearson Correlation")
plt.tight_layout()
plt.savefig("results/eda/target_correlation.png", dpi=300)
plt.close()

# 10. Ozelliklerin dagilimlari
X_train.hist(figsize=(20, 18), bins=25, color="#457B9D")
plt.suptitle("Feature Distributions - Training Data")
plt.tight_layout(rect=(0, 0, 1, 0.97))
plt.savefig("results/eda/feature_distributions.png", dpi=300)
plt.close()

# 11. Benign ve malign siniflarinin karsilastirilmasi
plot_data = train.copy()
plot_data["diagnosis"] = plot_data["diagnosis"].map({
    0: "Benign",
    1: "Malign"
})

features = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean concavity",
    "worst concave points"
]

fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for feature, ax in zip(features, axes.flatten()):
    sns.boxplot(
        data=plot_data,
        x="diagnosis",
        y=feature,
        order=["Benign", "Malign"],
        ax=ax
    )
    ax.set_title(feature)
    ax.set_xlabel("Diagnosis")

plt.suptitle("Feature Comparison by Diagnosis")
plt.tight_layout(rect=(0, 0, 1, 0.96))
plt.savefig("results/eda/feature_comparison.png", dpi=300)
plt.close()

print("\n=== ANALIZ TAMAMLANDI ===")
print("Veri dosyalari: data/")
print("Grafikler ve istatistikler: results/eda/")
