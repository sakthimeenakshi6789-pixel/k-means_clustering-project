import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans as SKLearnKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score
import time


class KMeans:
    """
    K-Means clustering implementation from scratch using only NumPy.
    
    Parameters:
    -----------
    n_clusters : int, default=3
        The number of clusters to form
    max_iterations : int, default=100
        Maximum number of iterations of the k-means algorithm
    init : str, default='k-means++'
        Method for initialization ('random' or 'k-means++')
    tol : float, default=1e-4
        Relative tolerance for convergence
    random_state : int, default=None
        Random seed for reproducibility
    """
    
    def __init__(self, n_clusters=3, max_iterations=100, init='k-means++', 
                 tol=1e-4, random_state=None):
        self.n_clusters = n_clusters
        self.max_iterations = max_iterations
        self.init = init
        self.tol = tol
        self.random_state = random_state
        self.centroids = None
        self.labels_ = None
        self.inertia_ = None
        self.n_iter_ = 0
        
    def _initialize_centroids(self, X):
        """Initialize centroids using random or k-means++ method."""
        np.random.seed(self.random_state)
        n_samples = X.shape[0]
        
        if self.init == 'random':
            # Random initialization
            indices = np.random.choice(n_samples, self.n_clusters, replace=False)
            centroids = X[indices]
            
        elif self.init == 'k-means++':
            # K-means++ initialization
            centroids = np.zeros((self.n_clusters, X.shape[1]))
            
            # Choose first centroid randomly
            centroids[0] = X[np.random.randint(n_samples)]
            
            # Choose remaining centroids
            for i in range(1, self.n_clusters):
                # Compute distances from points to nearest centroid
                distances = np.array([min([np.linalg.norm(x - c)**2 
                                          for c in centroids[:i]]) 
                                     for x in X])
                
                # Choose next centroid with probability proportional to distance squared
                probabilities = distances / distances.sum()
                cumulative_probs = probabilities.cumsum()
                r = np.random.rand()
                
                for j, prob in enumerate(cumulative_probs):
                    if r < prob:
                        centroids[i] = X[j]
                        break
        else:
            raise ValueError("init must be 'random' or 'k-means++'")
            
        return centroids
    
    def _compute_distances(self, X, centroids):
        """Compute Euclidean distances between data points and centroids."""
        # Vectorized distance computation
        distances = np.zeros((X.shape[0], self.n_clusters))
        
        for i, centroid in enumerate(centroids):
            distances[:, i] = np.linalg.norm(X - centroid, axis=1)
            
        return distances
    
    def _assign_clusters(self, distances):
        """Assign each point to the nearest centroid."""
        return np.argmin(distances, axis=1)
    
    def _update_centroids(self, X, labels):
        """Update centroids as the mean of assigned points."""
        centroids = np.zeros((self.n_clusters, X.shape[1]))
        
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                centroids[i] = cluster_points.mean(axis=0)
            else:
                # If cluster is empty, reinitialize randomly
                centroids[i] = X[np.random.randint(X.shape[0])]
                
        return centroids
    
    def _compute_inertia(self, X, labels, centroids):
        """Compute within-cluster sum of squares (inertia)."""
        inertia = 0
        for i in range(self.n_clusters):
            cluster_points = X[labels == i]
            if len(cluster_points) > 0:
                inertia += np.sum((cluster_points - centroids[i])**2)
        return inertia
    
    def fit(self, X):
        """
        Fit K-Means clustering model.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Training data
            
        Returns:
        --------
        self : object
            Returns the instance itself
        """
        # Initialize centroids
        self.centroids = self._initialize_centroids(X)
        
        # Iterative optimization
        for iteration in range(self.max_iterations):
            # Store old centroids for convergence check
            old_centroids = self.centroids.copy()
            
            # Assign points to nearest centroid
            distances = self._compute_distances(X, self.centroids)
            self.labels_ = self._assign_clusters(distances)
            
            # Update centroids
            self.centroids = self._update_centroids(X, self.labels_)
            
            # Check for convergence
            centroid_shift = np.linalg.norm(self.centroids - old_centroids)
            
            self.n_iter_ = iteration + 1
            
            if centroid_shift < self.tol:
                break
        
        # Compute final inertia
        self.inertia_ = self._compute_inertia(X, self.labels_, self.centroids)
        
        return self
    
    def predict(self, X):
        """
        Predict cluster labels for new data.
        
        Parameters:
        -----------
        X : array-like, shape (n_samples, n_features)
            Data to predict
            
        Returns:
        --------
        labels : array, shape (n_samples,)
            Cluster labels
        """
        distances = self._compute_distances(X, self.centroids)
        return self._assign_clusters(distances)
    
    def fit_predict(self, X):
        """Fit model and predict cluster labels."""
        self.fit(X)
        return self.labels_


def generate_synthetic_dataset(n_samples=1000, n_features=2, n_clusters=4, 
                               random_state=42):
    """Generate synthetic dataset for clustering evaluation."""
    X, y_true = make_blobs(n_samples=n_samples, 
                          n_features=n_features,
                          centers=n_clusters,
                          cluster_std=1.0,
                          random_state=random_state)
    return X, y_true


def evaluate_clustering(X, labels, name="Model"):
    """Evaluate clustering performance using multiple metrics."""
    silhouette = silhouette_score(X, labels)
    davies_bouldin = davies_bouldin_score(X, labels)
    
    print(f"\n{name} Performance Metrics:")
    print(f"  Silhouette Score: {silhouette:.4f} (higher is better, range [-1, 1])")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f} (lower is better)")
    
    return silhouette, davies_bouldin


def visualize_clusters(X, labels, centroids, title="K-Means Clustering"):
    """Visualize clustering results in 2D."""
    plt.figure(figsize=(10, 6))
    
    # Plot data points
    scatter = plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', 
                         alpha=0.6, edgecolors='black', linewidth=0.5)
    
    # Plot centroids
    plt.scatter(centroids[:, 0], centroids[:, 1], 
               c='red', marker='X', s=300, edgecolors='black', 
               linewidth=2, label='Centroids')
    
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel('Feature 1')
    plt.ylabel('Feature 2')
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


def compare_implementations(X, n_clusters=4, random_state=42):
    """Compare custom K-Means with scikit-learn implementation."""
    print("\n" + "="*70)
    print("COMPARING IMPLEMENTATIONS")
    print("="*70)
    
    # Custom implementation
    print("\n[1] Training Custom K-Means...")
    start_time = time.time()
    custom_kmeans = KMeans(n_clusters=n_clusters, 
                          init='k-means++',
                          max_iterations=100,
                          random_state=random_state)
    custom_labels = custom_kmeans.fit_predict(X)
    custom_time = time.time() - start_time
    
    print(f"  Converged in {custom_kmeans.n_iter_} iterations")
    print(f"  Inertia: {custom_kmeans.inertia_:.2f}")
    print(f"  Time: {custom_time:.4f} seconds")
    
    # Scikit-learn implementation
    print("\n[2] Training Scikit-Learn K-Means...")
    start_time = time.time()
    sklearn_kmeans = SKLearnKMeans(n_clusters=n_clusters,
                                   init='k-means++',
                                   max_iter=100,
                                   random_state=random_state)
    sklearn_labels = sklearn_kmeans.fit_predict(X)
    sklearn_time = time.time() - start_time
    
    print(f"  Converged in {sklearn_kmeans.n_iter_} iterations")
    print(f"  Inertia: {sklearn_kmeans.inertia_:.2f}")
    print(f"  Time: {sklearn_time:.4f} seconds")
    
    # Evaluate both
    custom_metrics = evaluate_clustering(X, custom_labels, "Custom K-Means")
    sklearn_metrics = evaluate_clustering(X, sklearn_labels, "Scikit-Learn K-Means")
    
    # Visualize results
    print("\nGenerating visualizations...")
    visualize_clusters(X, custom_labels, custom_kmeans.centroids, 
                      "Custom K-Means Implementation")
    visualize_clusters(X, sklearn_labels, sklearn_kmeans.cluster_centers_, 
                      "Scikit-Learn K-Means Implementation")
    
    # Summary comparison
    print("\n" + "="*70)
    print("SUMMARY COMPARISON")
    print("="*70)
    print(f"{'Metric':<30} {'Custom':<20} {'Scikit-Learn':<20}")
    print("-"*70)
    print(f"{'Iterations':<30} {custom_kmeans.n_iter_:<20} {sklearn_kmeans.n_iter_:<20}")
    print(f"{'Inertia':<30} {custom_kmeans.inertia_:<20.2f} {sklearn_kmeans.inertia_:<20.2f}")
    print(f"{'Silhouette Score':<30} {custom_metrics[0]:<20.4f} {sklearn_metrics[0]:<20.4f}")
    print(f"{'Davies-Bouldin Index':<30} {custom_metrics[1]:<20.4f} {sklearn_metrics[1]:<20.4f}")
    print(f"{'Time (seconds)':<30} {custom_time:<20.4f} {sklearn_time:<20.4f}")
    print("="*70)


def main():
    """Main execution function."""
    print("K-MEANS CLUSTERING FROM SCRATCH")
    print("="*70)
    
    # Generate synthetic dataset
    print("\nGenerating synthetic dataset...")
    n_samples = 1000
    n_clusters = 4
    X, y_true = generate_synthetic_dataset(n_samples=n_samples, 
                                           n_clusters=n_clusters,
                                           random_state=42)
    print(f"Dataset shape: {X.shape}")
    print(f"Number of clusters: {n_clusters}")
    
    # Compare implementations
    compare_implementations(X, n_clusters=n_clusters, random_state=42)
    
    print("\n✓ Project completed successfully!")


if __name__ == "__main__":
    main()
