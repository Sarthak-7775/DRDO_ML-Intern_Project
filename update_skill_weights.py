import numpy as np
from tf_idf import TFIDFMatcher
from data import members_df, candidates_df
import skill_dicts

def update_skill_weights_with_idf(skill_weights, idf_dict, min_weight=0.8, max_weight=2.5, idf_clip=(1.0, 4.0)):
    """
    Update skill_weights dict using IDF values from TF-IDF analysis.
    Rare (high-IDF) skills get higher weights, common (low-IDF) skills get lower weights.
    Args:
        skill_weights: dict of {skill: weight} (will be updated in-place)
        idf_dict: dict of {skill: idf}
        min_weight: minimum allowed weight
        max_weight: maximum allowed weight
        idf_clip: tuple (min_idf, max_idf) for normalization
    Returns:
        new_skill_weights: updated dict (also updates input dict in-place)
    """
    min_idf, max_idf = idf_clip
    for skill, idf in idf_dict.items():
        # Normalize IDF to [0, 1]
        norm = (np.clip(idf, min_idf, max_idf) - min_idf) / (max_idf - min_idf)
        weight = min_weight + norm * (max_weight - min_weight)
        skill_weights[skill] = weight
    return skill_weights

if __name__ == "__main__":
    # Run TF-IDF analysis on the current data
    tfidf_matcher = TFIDFMatcher()
    member_vectors, candidate_vectors = tfidf_matcher.fit_transform(
        members_df['Refined_Description'],
        candidates_df['Refined_Profile_Tokens']
    )
    idf_dict = tfidf_matcher.get_idf_dict()
    # Use the skill_weights from skill_dicts.py
    print("\n--- Before update: Sample skill weights ---")
    for k in list(skill_dicts.skill_weights.keys())[:10]:
        print(f"{k}: {skill_dicts.skill_weights[k]:.2f}")
    # Update skill weights using IDF
    updated_weights = update_skill_weights_with_idf(skill_dicts.skill_weights, idf_dict)
    print("\n--- After update: Sample skill weights (now reflect rarity in data) ---")
    for k in list(updated_weights.keys())[:10]:
        print(f"{k}: {updated_weights[k]:.2f}")
    # Show a few rare and common skills by weight
    print("\nTop 10 rarest skills by new weight:")
    for k, w in sorted(updated_weights.items(), key=lambda x: -x[1])[:10]:
        print(f"{k}: {w:.2f}")
    print("\nTop 10 most common skills by new weight:")
    for k, w in sorted(updated_weights.items(), key=lambda x: x[1])[:10]:
        print(f"{k}: {w:.2f}")
    print("\nYou can now use these updated weights in fuzzy_enhancement.py for more data-driven, dynamic skill weighting.")
