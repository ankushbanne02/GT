import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import pairwise_distances_argmin
from sklearn.preprocessing import StandardScaler

# --- Load dataset ---
df = pd.read_csv("SCOA_A7.csv")

# Select only numerical columns
X = df[['Age', 'Annual Income (k$)', 'Spending Score (1-100)']].values

# --- Normalize features for better optimization ---
scaler = StandardScaler()
X = scaler.fit_transform(X)

# --- PSO Setup ---
K = 3                     # Number of clusters
N_PARTICLES = 30          # Number of particles
N_ITER = 50               # Iterations
W = 0.7                   # Inertia weight
C1 = 1.5                  # Cognitive (personal) weight
C2 = 1.5                  # Social (global) weight

# Each particle = flattened centroids
n_dims = K * X.shape[1]

# Initialize positions and velocities
min_vals, max_vals = X.min(axis=0), X.max(axis=0)
positions = np.random.uniform(min_vals.min(), max_vals.max(), size=(N_PARTICLES, n_dims))
velocities = np.zeros((N_PARTICLES, n_dims))

# Initialize personal and global bests
pbest_positions = positions.copy()
pbest_scores = np.full(N_PARTICLES, -np.inf)

gbest_position = None
gbest_score = -np.inf

# --- Fitness function ---
def fitness(position):
    centroids = position.reshape(K, X.shape[1])
    labels = pairwise_distances_argmin(X, centroids)
    total_within = 0
    for k in range(K):
        cluster_points = X[labels == k]
        if len(cluster_points) > 0:
            total_within += np.sum(np.square(cluster_points - centroids[k]))
    return -total_within  # maximize negative WCSS

# --- PSO Main Loop ---
for iteration in range(N_ITER):
    for i in range(N_PARTICLES):
        score = fitness(positions[i])

        # Update personal best
        if score > pbest_scores[i]:
            pbest_scores[i] = score
            pbest_positions[i] = positions[i].copy()

        # Update global best
        if score > gbest_score:
            gbest_score = score
            gbest_position = positions[i].copy()

    # Update velocities and positions
    for i in range(N_PARTICLES):
        r1, r2 = np.random.rand(n_dims), np.random.rand(n_dims)
        velocities[i] = (W * velocities[i]
                         + C1 * r1 * (pbest_positions[i] - positions[i])
                         + C2 * r2 * (gbest_position - positions[i]))
        positions[i] += velocities[i]

    print(f"Iteration {iteration+1}/{N_ITER} - Best Fitness: {gbest_score:.2f}")

# --- Best centroids and labels ---
best_centroids = gbest_position.reshape(K, X.shape[1])
labels = pairwise_distances_argmin(X, best_centroids)

print("\nOptimized Cluster Centroids (scaled):")
print(best_centroids)

# --- Inverse transform centroids to original scale ---
centroids_original = scaler.inverse_transform(best_centroids)
print("\nCluster Centroids (original scale):")
print(centroids_original)

# --- Visualization (2D only) ---
plt.figure(figsize=(8,6))
plt.scatter(X[:,0], X[:,1], c=labels, cmap='rainbow', s=50, alpha=0.6)
plt.scatter(best_centroids[:,0], best_centroids[:,1], color='black', marker='x', s=150, label='Centroids')
plt.title("Customer Clustering using Particle Swarm Optimization (PSO)")
plt.xlabel("Normalized Age")
plt.ylabel("Normalized Annual Income")
plt.legend()
plt.show()
