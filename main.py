import os
from feature_extraction import extract_features
from similarity import find_most_similar

# dataset folder path
dataset_path = "dataset"

# read all images automatically
dataset = []
for file in os.listdir(dataset_path):
    if file.endswith(".jpg") or file.endswith(".png"):
        dataset.append(os.path.join(dataset_path, file))

# extract dataset features
dataset_features = []
for img in dataset:
    features = extract_features(img)
    dataset_features.append(features)

# query image
query_path = "query.jpg"
query_features = extract_features(query_path)

# find similar image
index, similarities = find_most_similar(query_features, dataset_features)

# output
print("Most similar image:", dataset[index])
print("Similarity scores:", similarities)