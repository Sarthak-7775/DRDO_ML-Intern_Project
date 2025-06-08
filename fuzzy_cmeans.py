"""
fuzzy_cmeans.py
----------------
Fuzzy C-Means (FCM) clustering for skill profiles using scikit-fuzzy.
This module provides functions to cluster members or candidates based on their skill vectors.

Requirements:
    pip install scikit-fuzzy numpy pandas

Usage:
    from fuzzy_cmeans import fcm_cluster, assign_clusters
    cluster_centers, u, labels = fcm_cluster(data, n_clusters=3)
    # data: numpy array (samples x features)

    # To assign hard cluster labels:
    labels = assign_clusters(u)

    # See __main__ for a demo.
"""
import numpy as np
import pandas as pd
import skfuzzy as fuzz

def fcm_cluster(data, n_clusters=3, m=2.0, error=1e-5, maxiter=1000, seed=42):
    """
    Perform Fuzzy C-Means clustering on the given data.
    Args:
        data: numpy array of shape (n_samples, n_features)
        n_clusters: number of clusters
        m: fuzziness parameter (default 2.0)
        error: stopping criterion
        maxiter: max iterations
        seed: random seed
    Returns:
        centers: cluster centers (n_clusters x n_features)
        u: fuzzy membership matrix (n_clusters x n_samples)
        labels: hard cluster labels (n_samples,)
    """
    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
        data.T, n_clusters, m, error=error, maxiter=maxiter, seed=seed, init=None
    )
    labels = assign_clusters(u)
    return cntr, u, labels

def assign_clusters(u):
    """
    Assign hard cluster labels from fuzzy membership matrix.
    Args:
        u: fuzzy membership matrix (n_clusters x n_samples)
    Returns:
        labels: array of cluster indices (n_samples,)
    """
    return np.argmax(u, axis=0)

def candidate_vs_all_members(candidate_idx, n_clusters=3):
    """
    Cluster a single candidate's skill vector with all members and show fuzzy memberships.
    Args:
        candidate_idx: index of candidate in candidates_df
        n_clusters: number of clusters
    Returns:
        dict with candidate index, memberships, and cluster assignment
    """
    from tf_idf import TFIDFMatcher
    from data import members_df, candidates_df
    tfidf_matcher = TFIDFMatcher()
    # Fit on all members and all candidates for consistent vocab
    member_vectors, candidate_vectors = tfidf_matcher.fit_transform(
        members_df['Refined_Description'],
        candidates_df['Refined_Profile_Tokens']
    )
    # Stack candidate vector with member vectors
    member_array = member_vectors.toarray()
    candidate_vec = candidate_vectors[candidate_idx].toarray()
    data = np.vstack([member_array, candidate_vec])
    centers, u, labels = fcm_cluster(data, n_clusters=n_clusters)
    memberships = u[:, -1]  # Fuzzy memberships for the candidate
    hard_label = np.argmax(memberships)
    return {
        'candidate_idx': candidate_idx,
        'memberships': memberships,
        'hard_label': hard_label,
        'cluster_centers': centers
    }

def all_candidates_vs_all_members(n_clusters=3):
    """
    Cluster all candidates and members together, return fuzzy memberships for each candidate.
    Args:
        n_clusters: number of clusters
    Returns:
        List of dicts for each candidate (see candidate_vs_all_members)
    """
    from tf_idf import TFIDFMatcher
    from data import members_df, candidates_df
    tfidf_matcher = TFIDFMatcher()
    member_vectors, candidate_vectors = tfidf_matcher.fit_transform(
        members_df['Refined_Description'],
        candidates_df['Refined_Profile_Tokens']
    )
    member_array = member_vectors.toarray()
    candidate_array = candidate_vectors.toarray()
    data = np.vstack([member_array, candidate_array])
    centers, u, labels = fcm_cluster(data, n_clusters=n_clusters)
    n_members = len(members_df)
    n_candidates = len(candidates_df)
    # Compute FCM similarity as dot product of member and candidate memberships
    member_memberships = u[:, :n_members].T  # (n_members, n_clusters)
    candidate_memberships = u[:, n_members:].T  # (n_candidates, n_clusters)
    fcm_similarity = np.dot(member_memberships, candidate_memberships.T)
    # Normalize FCM similarity to [0, 1]
    if fcm_similarity.max() > 0:
        fcm_similarity = fcm_similarity / fcm_similarity.max()
    # Return a dict for each candidate with their similarity vector to all members
    results = []
    for cand_idx in range(n_candidates):
        results.append({
            'candidate_idx': cand_idx,
            'similarity_vector': fcm_similarity[:, cand_idx],
            'memberships': candidate_memberships[cand_idx],
            'hard_label': np.argmax(candidate_memberships[cand_idx]),
            'cluster_centers': centers
        })
    return results

if __name__ == "__main__":
    print("\n--- Fuzzy C-Means Demo (on toy skill vectors) ---")
    # Example: cluster 6 skill vectors (3 features each)
    data = np.array([
        [1, 0.9, 0.1],   # member 0
        [0.8, 1, 0.2],   # member 1
        [0.05, 0.1, 1],  # member 2
        [0.1, 0.2, 0.9], # member 3
        [0.9, 0.8, 0.15],# member 4
        [0.2, 0.1, 0.95] # member 5
    ])
    n_clusters = 2
    centers, u, labels = fcm_cluster(data, n_clusters=n_clusters)
    print(f"\nCluster centers (shape {centers.shape}):\n{centers}")
    print(f"\nFuzzy membership matrix u (shape {u.shape}):\n{u}")
    print(f"\nHard cluster labels: {labels}")
    for i in range(n_clusters):
        members = np.where(labels == i)[0]
        print(f"Cluster {i}: Members {members}")

    # --- Integration Demo: Cluster real member skill vectors from TF-IDF ---
    try:
        from tf_idf import TFIDFMatcher
        from data import members_df
        print("\n--- FCM on real member skill vectors (TF-IDF) ---")
        tfidf_matcher = TFIDFMatcher()
        member_vectors, _ = tfidf_matcher.fit_transform(
            members_df['Refined_Description'],
            members_df['Refined_Description']  # dummy, just to fit vocab
        )
        member_array = member_vectors.toarray()
        n_clusters = min(4, len(member_array))
        centers, u, labels = fcm_cluster(member_array, n_clusters=n_clusters)
        print(f"\nCluster centers (shape {centers.shape}):\n{centers}")
        print(f"\nHard cluster labels for members:")
        for i in range(n_clusters):
            members = np.where(labels == i)[0]
            print(f"Cluster {i}: Members {members}")
        # Show fuzzy memberships for first 5 members
        print("\nFuzzy memberships for first 5 members:")
        for idx in range(min(5, len(members_df))):
            print(f"Member {idx}: {u[:, idx]}")
    except Exception as e:
        print(f"[Integration Demo] Could not run FCM on real data: {e}")

    print("\n--- How to use these clusters ---")
    print("You can use cluster labels as soft groups for members/candidates, or use fuzzy memberships for hybrid/soft matching.")
    print("For example, recommend candidates from the same or similar clusters, or use membership values as part of the hybrid score.")
