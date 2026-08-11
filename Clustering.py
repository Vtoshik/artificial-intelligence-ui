import random
import time
import plotly.graph_objects as go

#Program uses PyPy

# Limits of the plot
X_min, X_max = -5000, 5000
Y_min, Y_max = -5000, 5000

# Function that generates starting points
def GenerateUniquePoints(number_of_points):
    points = set()

    # Generate unique points
    while len(points) < number_of_points:
        x = random.randint(X_min, X_max)
        y = random.randint(Y_min, Y_max)
        points.add((x, y))

    return list(points)

# Function that generates the remaining points using the starting points
def GenerateAllPoints(number_of_points, points):
    for _ in range(number_of_points):
        # Select a random starting point
        start_x, start_y = random.choice(points)

        # Generate a random offset for the x and y coordinates
        X_offset = random.randint(-100, 100)
        Y_offset = random.randint(-100, 100)

        # Calculate the new x and y coordinates
        new_x = max(X_min, min(X_max, start_x + X_offset))
        new_y = max(Y_min, min(Y_max, start_y + Y_offset))

        points.append((new_x, new_y))
    return points

# Function that plots the points
def plot_points(points, labels=None, centroids=None):
    # Get the x and y coordinates of the points
    x_coords = [point[0] for point in points]
    y_coords = [point[1] for point in points]

    fig = go.Figure()

    # Palette of colors for the clusters
    color_palette = [
        'blue', 'red', 'green', 'orange', 'purple',
        'cyan', 'magenta', 'yellow', 'brown', 'lime', 
        'pink', 'teal', 'palegoldenrod', 'violet', 'grey', 'seashell',
        'darkred', 'darkgreen', 'darkorange', 'rosybrown'
    ]

    unique_labels = set(labels)
    # Add a scatter plot for each cluster
    for label in unique_labels:
        cluster_x = [x_coords[i] for i, l in enumerate(labels) if l == label]
        cluster_y = [y_coords[i] for i, l in enumerate(labels) if l == label]
        color = color_palette[label % len(color_palette)]
        
        fig.add_trace(go.Scatter(
            x=cluster_x,
            y=cluster_y,
            mode='markers',
            name=f'Cluster {label + 1}',
            marker=dict(size=5, color=color)
        ))
    # If centroids are provided, add a scatter plot for them
    if centroids is not None:
        centroid_x = [c[0] for c in centroids]
        centroid_y = [c[1] for c in centroids]
        
        fig.add_trace(go.Scatter(
            x=centroid_x,
            y=centroid_y,
            mode='markers+text',
            marker=dict(color='black', size=10, symbol='x'),
            text=[f'{i + 1}' for i in range(len(centroids))],
            textposition='top center',
            textfont=dict(size=14, color='black', family="Arial", weight="bold"),
            name='Centroids'
        ))
    # Add a title and axis labels
    fig.update_layout(
        title="Distribution of generated points",
        xaxis_title='X',
        yaxis_title='Y',
        legend_title='Cluster',
    )
    fig.show()

# Simple function that calculates the distance between two points
def distance(p1, p2):
    return ((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2) ** 0.5 

def k_means_centroids(points, k):
    max_iterations = 50 # Number of iterations
    points_movement = 1e-4 # The number indicating the limit of movement of points
    centroids = [random.choice(points)] # Select the first centroid randomly

    # Loop that selects the rest of the centroids by finding the farthest point from the existing centroids
    for _ in range(1, k):
        max_distance_point = None
        max_distance = -1
        # Loop that finds the farthest point from the existing centroids
        for point in points:
            min_distance = min(distance(point, c) for c in centroids)
            # Check if the distance is greater than the current max distance
            if min_distance > max_distance:
                max_distance = min_distance
                max_distance_point = point

        centroids.append(max_distance_point)

    # The main loop that calculates the new centroids and classifies the points
    for _ in range(max_iterations):
        labels = [] # Array that stores the labels of each point
        # Loop that classifies each point
        for x, y in points:
            distances = [((x - c_x) ** 2 + (y - c_y) ** 2) ** 0.5 for c_x, c_y in centroids]
            closest_centroid = distances.index(min(distances))
            labels.append(closest_centroid)

        new_centroids = [] # Array for the new centroids

        # Loop that calculates the new centroids and the average distance
        for j in range(k):
            cluster_points = [] # Array for the points in the cluster
            # Loop that finds the points that belong to the cluster and store them in the array
            for m in range(len(points)):
                if labels[m] == j:
                    cluster_points.append(points[m])
            # If the cluster is not empty, calculate the new centroid
            if cluster_points:
                new_x = sum(point[0] for point in cluster_points) / len(cluster_points)
                new_y = sum(point[1] for point in cluster_points) / len(cluster_points)
                new_centroids.append((new_x, new_y))
            # If the cluster is empty, add the old centroid
            else:
                new_centroids.append(centroids[j])
        # Check if the new centroids are close enough to the old ones to stop the loop
        shift = sum(((old[0] - new[0]) ** 2 + (old[1] - new[1]) ** 2) ** 0.5 for old, new in zip(centroids, new_centroids))
        
        # If the new centroids are close enough to the old ones, stop the loop
        if shift < points_movement:
            break
        # Update the centroids
        centroids = new_centroids

    return centroids, labels

def k_means_medoids(points, k):
    max_iterations = 50 # Number of iterations
    points_movement = 1e-4 # The number indicating the limit of movement of points
    medoids = [random.choice(points)] # Select the first medoid randomly
    
    # Loop that selects the rest of the medoids by finding the farthest point from the existing medoids
    for _ in range(1, k):
        max_distance_point = None
        max_distance = -1
        # Loop that finds the farthest point from the existing medoids
        for point in points:
            min_distance_to_medoids = min((point[0] - m[0]) ** 2 + (point[1] - m[1]) ** 2 for m in medoids)
            # Check if the distance is greater than the current max distance
            if min_distance_to_medoids > max_distance:
                max_distance = min_distance_to_medoids
                max_distance_point = point

        medoids.append(max_distance_point)

    # The main loop that calculates the new medoids and classifies the points
    for _ in range(max_iterations):
        labels = [] # Array that stores the labels of each point
        # Loop that classifies each point
        for x, y in points:
            distances = [(x - m_x) ** 2 + (y - m_y) ** 2 for m_x, m_y in medoids]
            closest_medoid = distances.index(min(distances))
            labels.append(closest_medoid)

        new_medoids = [] # Array for the new medoids
        # Loop that calculates the new medoids and the average distance
        for j in range(k):
            cluster_points = [] # Array for the points in the cluster
            # Loop that finds the points that belong to the cluster and store them in the array
            for m in range(len(points)):
                # Check if the point belongs to the cluster
                if labels[m] == j:
                    cluster_points.append(points[m])
            # If the cluster is not empty, calculate the new medoid
            if cluster_points:
                # Select a sample of points from the cluster and find the closest medoid
                sample_points = random.sample(cluster_points, max(1, len(cluster_points) // 2))
                medoid = min(sample_points, key=lambda point: sum((point[0] - q[0]) ** 2 + (point[1] - q[1]) ** 2 for q in cluster_points))
                new_medoids.append(medoid)
                # If the cluster is empty, add the old medoid
            else:
                new_medoids.append(medoids[j])
        # Check if the new medoids are close enough to the old ones to stop the loop
        shift = 0
        for old, new in zip(medoids, new_medoids):
            dx = old[0] - new[0]
            dy = old[1] - new[1]
            distance = (dx ** 2 + dy ** 2) ** 0.5
            shift += distance
        # If the new medoids are close enough to the old ones, stop the loop
        if shift < points_movement:
            break

        medoids = new_medoids

    return medoids, labels

def DivisiveClustering(points, k):
    clusters = [list(points)] # Array for the clusters

    # The main loop that divides the points into clusters until the desired number of clusters is reached
    while len(clusters) < k:
        max_distance = 0
        the_biggest_cluster = None

        # Loop that finds the biggest cluster 
        for cluster in clusters:
            if len(cluster) > 1:
                centroid_x = sum(point[0] for point in cluster) / len(cluster)
                centroid_y = sum(point[1] for point in cluster) / len(cluster)
                distance = 0
                # Loop that calculates the distance to the centroid
                for point in cluster:
                    dist_to_centroid = ((point[0] - centroid_x) ** 2 + (point[1] - centroid_y) ** 2) ** 0.5
                    distance += dist_to_centroid
                # Check if the distance is greater than the current max distance
                if distance > max_distance:
                    max_distance = distance
                    the_biggest_cluster = cluster
        # If the biggest cluster is not found, break the loop
        if the_biggest_cluster is None:
            break
        # Calculate the centroid coordinates of the biggest cluster
        centroid_x = sum(point[0] for point in the_biggest_cluster) / len(the_biggest_cluster)
        centroid_y = sum(point[1] for point in the_biggest_cluster) / len(the_biggest_cluster)
        # Find the farthest point from the centroid
        farthest_point = max(the_biggest_cluster, key=lambda point: ((point[0] - centroid_x) ** 2 + (point[1] - centroid_y) ** 2) ** 0.5)
        # Two arrays for the two clusters that will be created from the biggest cluster
        cluster1 = [] 
        cluster2 = []
        # Loop that creates two clusters from the biggest cluster
        for point in the_biggest_cluster:
            distance_to_centroid = ((point[0] - centroid_x) ** 2 + (point[1] - centroid_y) ** 2) ** 0.5
            distance_to_farthest = ((point[0] - farthest_point[0]) ** 2 + (point[1] - farthest_point[1]) ** 2) ** 0.5
            # Add the point to the appropriate cluster
            if distance_to_centroid <= distance_to_farthest:
                cluster1.append(point)
            else:
                cluster2.append(point)
        # If one of the clusters is empty, break the loop
        if not cluster1 or not cluster2:
            break
        # Remove the biggest cluster and add the two clusters
        clusters.remove(the_biggest_cluster)
        clusters.append(cluster1)
        clusters.append(cluster2)
    # Find the centroids coordinates of the clusters
    centroids = [] # Array for the centroids
    for cluster in clusters:
        centroid_x = sum(point[0] for point in cluster) / len(cluster)
        centroid_y = sum(point[1] for point in cluster) / len(cluster)
        centroids.append((centroid_x, centroid_y))
    # Assign each point to the closest centroid
    labels = [] # Array for the labels of each point
    for x, y in points:
        distances = [((x - m_x) ** 2 + (y - m_y) ** 2) ** 0.5 for m_x, m_y in centroids]
        closest_centroid = distances.index(min(distances))
        labels.append(closest_centroid)

    return centroids, labels

# Function to evaluate clusters based on average distance
def evaluate_clusters(points, labels, algorithm):
    k = max(labels) + 1
    valid_clusters = 0
    # Loop in each cluster and check if the average distance is greater than 500
    for j in range(k):
        cluster_points = [points[m] for m in range(len(points)) if labels[m] == j]
        # Calculate average distance and check if it is greater than 500
        if cluster_points:
            centroid_x = sum(point[0] for point in cluster_points) / len(cluster_points)
            centroid_y = sum(point[1] for point in cluster_points) / len(cluster_points)
            avg_distance = sum(((point[0] - centroid_x) ** 2 + (point[1] - centroid_y) ** 2) ** 0.5 for point in cluster_points) / len(cluster_points)
            if avg_distance > 500:
                print(f"In {algorithm.__name__}: cluster {j+1} average distance exceeds 500: {avg_distance:.2f}")
            else:
                valid_clusters += 1
    valid_percentage = (valid_clusters / k) * 100
    print(f"{valid_percentage:.2f}% of clusters have an average distance less than 500.")
    return True

# Function that calculates the execution time for each algorithm
# calls the algorithms 
# and plots the points
def calculate_time(algorithm, points, k):
    start_time = time.time()
    centroids, labels = algorithm(points, k)
    end_time = time.time()
    execution_time = end_time - start_time
    print(f"{algorithm.__name__}: Time: {execution_time:.2f} seconds")
    evaluate_clusters(points, labels, algorithm)
    plot_points(points, labels=labels, centroids=centroids)

# The main function that executes the program,
# creates a list of points,
# calls the function to calculate the execution time for each algorithm
def Clustering(start_points=20, all_of_points=40000):
    points = GenerateUniquePoints(start_points) # Creating of 20 starting points
    points = GenerateAllPoints(all_of_points, points) # Creating of 40000 points

    number_of_clusters = 20 # Number of clusters (k)
    calculate_time(k_means_centroids, points, number_of_clusters)
    calculate_time(k_means_medoids, points, number_of_clusters)
    calculate_time(DivisiveClustering, points, number_of_clusters)

Clustering()