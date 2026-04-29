import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def find_most_similar(query_features, dataset_features):
    similarities = cosine_similarity([query_features], dataset_features)[0]
    best_index = np.argmax(similarities)
    return best_index, similarities