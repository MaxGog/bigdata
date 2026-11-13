import numpy as np
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

iris = load_iris()
X = iris.data
y = iris.target

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42)
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

labels = kmeans.labels_

print("Центры кластеров:")
for i, center in enumerate(kmeans.cluster_centers_):
    print(f"\nКластер {i}:")
    print(f"Длина чашелистика: {center[0]:.2f}")
    print(f"Ширина чашелистика: {center[1]:.2f}")
    print(f"Длина лепестка: {center[2]:.2f}")
    print(f"Ширина лепестка: {center[3]:.2f}")
    print("\nОценка качества кластеризации:")
    print(f"Коэффициент силуэта (Silhouette index) — внутренний показатель оценки кластеризации: {kmeans.score(X_scaled):.3f}")

plt.figure(figsize=(10, 6))
scatter = plt.scatter(X_scaled[:, 0], X_scaled[:, 1], c=labels,
cmap='viridis')
plt.colorbar(scatter)
plt.title('Кластеризация датасета Iris методом k-средних')
plt.xlabel('Масштабированная длина чашелистика')
plt.ylabel('Масштабированная ширина чашелистика')
plt.show()
plt.close()