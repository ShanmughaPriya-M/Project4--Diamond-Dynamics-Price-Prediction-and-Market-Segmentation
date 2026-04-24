import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
df = pd.read_csv('diamonds.csv')

# Preprocessing: Handle invalid dimensions
df[['x', 'y', 'z']] = df[['x', 'y', 'z']].replace(0, np.nan)
df.dropna(inplace=True)

# Feature Selection for Clustering
# We use carat, dimensions, and encoded categorical features
cluster_df = df[['carat', 'x', 'y', 'z', 'cut', 'color', 'clarity']].copy()

# Define the precise order for each category from worst to best
cut_order = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']
color_order = ['J', 'I', 'H', 'G', 'F', 'E', 'D']
clarity_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

# Initialize the encoder with specific categories
encoder = OrdinalEncoder(categories=[cut_order, color_order, clarity_order])

# Apply to dataframe
cluster_df[['cut', 'color', 'clarity']] = encoder.fit_transform(cluster_df[['cut', 'color', 'clarity']])

# Scaling: Essential for K-Means as it is distance-based
scaler = StandardScaler()
scaled_data = scaler.fit_transform(cluster_df)

#K-means Clustering
inertia = []
K_range = range(1, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(scaled_data)
    inertia.append(kmeans.inertia_)

plt.figure(figsize=(8, 4))
plt.plot(K_range, inertia, 'bx-')
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal K')
plt.show()

# Assuming optimal K=3 based on the elbow
kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(scaled_data)
df['Cluster'] = cluster_labels

# PCA for Visualization
pca = PCA(n_components=2)
pca_data = pca.fit_transform(scaled_data)
df['pca1'] = pca_data[:, 0]
df['pca2'] = pca_data[:, 1]

plt.figure(figsize=(10, 6))
sns.scatterplot(x='pca1', y='pca2', hue='Cluster', data=df, palette='viridis')
plt.title('Diamond Market Segments (PCA Projection)')
plt.show()

# Analyze characteristics
analysis = df.groupby('Cluster')[['carat', 'price', 'x', 'y', 'z']].mean()
print(analysis)

# Mapping names based on characteristics
cluster_map = {
    0: "Affordable Small Diamonds",
    1: "Mid-range Balanced Diamonds",
    2: "Premium Heavy Diamonds"
}
df['Cluster_Name'] = df['Cluster'].map(cluster_map)

import pickle

with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

with open('cluster_model.pkl', 'wb') as f:
    pickle.dump(kmeans, f)

with open('encoder_model.pkl', 'wb') as f:
    pickle.dump(encoder, f)