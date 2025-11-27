Algorithm Used: K-Means Clustering

In this project, we use the K-Means Clustering algorithm to group user reviews based on similarity.
K-Means helps identify natural clusters (groups) in the text data by converting the reviews into numerical features (using TF-IDF) and then separating them into clusters such as Positive, Negative, and Neutral.

 Why K-Means?

Simple and fast

Works well for large text datasets

Automatically detects hidden patterns

Helps visualize sentiment groups

 How It Works:

Convert user reviews into numerical vectors (TF-IDF).

Choose a value for K (number of clusters).

Randomly initialize K centroids.

Assign each review to the nearest centroid.

Update the centroid based on cluster averages.

Repeat until clusters stabilize.

