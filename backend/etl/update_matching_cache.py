"""
update_matching_cache.py

Forces recomputation of all static similarity/result files for the matching system.
Use this script when your data changes and you want to refresh all caches.
"""
import pandas as pd
from fuzzy_enhancement import get_or_compute_fuzzy_matrix
from skill_dicts import skill_weights

if __name__ == "__main__":
    print("Forcing update of all matching system caches...")
    members_df = pd.read_csv('../../data/processed/member_dataset_refined.csv')
    candidates_df = pd.read_csv('../../data/processed/candidate_dataset_refined.csv')
    # Force recompute and update fuzzy similarity matrix
    get_or_compute_fuzzy_matrix(members_df, candidates_df, skill_weights=skill_weights, force_recompute=True)
    print("All caches updated!")
