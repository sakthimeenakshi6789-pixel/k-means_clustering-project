PS C:\Users\alagar\Desktop\K-means clustering> python k-means_clustering.py
K-MEANS CLUSTERING FROM SCRATCH
======================================================================

Generating synthetic dataset...
Dataset shape: (1000, 2)
Number of clusters: 4

======================================================================
COMPARING IMPLEMENTATIONS
======================================================================

[1] Training Custom K-Means...
  Converged in 3 iterations
  Inertia: 1948.73
  Time: 0.1220 seconds

[2] Training Scikit-Learn K-Means...
  Converged in 2 iterations
  Inertia: 1948.73    
  Time: 4.2342 seconds

Custom K-Means Performance Metrics:
  Silhouette Score: 0.7916 (higher is better, range [-1, 1])
  Davies-Bouldin Index: 0.2923 (lower is better)

Scikit-Learn K-Means Performance Metrics:
  Silhouette Score: 0.7916 (higher is better, range [-1, 1])
  Davies-Bouldin Index: 0.2923 (lower is better)

Generating visualizations...

======================================================================
SUMMARY COMPARISON
======================================================================  
Metric                         Custom               Scikit-Learn        
----------------------------------------------------------------------
Iterations                     3                    2
Inertia                        1948.73              1948.73
Silhouette Score               0.7916               0.7916
Davies-Bouldin Index           0.2923               0.2923
Time (seconds)                 0.1220               4.2342
======================================================================

✓ Project completed successfully!
PS C:\Users\alagar\Desktop\K-means clustering> 
