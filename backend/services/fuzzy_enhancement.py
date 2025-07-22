from backend.services.data import members_df, candidates_df
from tf_idf import TFIDFMatcher
from fuzzywuzzy import fuzz, process
import numpy as np
from backend.services.skill_dicts import synonym_dict, skill_weights
import os
import pickle
from tqdm import tqdm

class FuzzyMatcher:
    """
    Fuzzy string matching for handling skill name variations
    Supports skill weighting and synonym expansion.
    """
    def __init__(self, threshold=70, synonym_dict=None):
        self.threshold = threshold
        self.synonym_dict = synonym_dict or {}

    def expand_skills(self, skills):
        """
        Expand a list of skills using the synonym dictionary.
        Returns a set of skills including synonyms (all lowercased).
        """
        expanded = set()
        for skill in skills:
            skill_lc = skill.lower()
            expanded.add(skill_lc)
            for syn in self.synonym_dict.get(skill_lc, []):
                expanded.add(syn.lower())
        return expanded

    def calculate_fuzzy_score(self, member_skills, candidate_skills, skill_weights=None):
        """
        Calculate fuzzy matching score between two skill strings, with optional skill weights.
        Returns a float between 0 and 1 (weighted average fuzzy match for candidate skills).
        All skills are lowercased for robust matching.
        """
        # Ensure flat, unique list of strings for member and candidate skills
        member_list = list(set([skill.lower().strip() for skill in member_skills.split() if skill and isinstance(skill, str)]))
        candidate_list = list(set([skill.lower().strip() for skill in candidate_skills.split() if skill and isinstance(skill, str)]))
        # Synonym expansion (still flat list)
        member_list = list(self.expand_skills(member_list))
        candidate_list = list(self.expand_skills(candidate_list))
        # Ensure member_list and candidate_list are lists of unique strings only
        member_list = [str(skill) for skill in set(member_list) if isinstance(skill, str) or skill is not None]
        candidate_list = [str(skill) for skill in set(candidate_list) if isinstance(skill, str) or skill is not None]
        if not candidate_list or not member_list:
            return 0.0
        total_score = 0
        total_weight = 0
        for candidate_skill in candidate_list:
            weight = 1.0
            if skill_weights and candidate_skill in skill_weights:
                weight = skill_weights[candidate_skill]
            # extractOne expects a list of strings
            best_match = process.extractOne(candidate_skill, member_list)
            if best_match and best_match[1] >= self.threshold:
                total_score += (best_match[1] / 100) * weight
            total_weight += weight
        return total_score / total_weight if total_weight > 0 else 0.0

    def enhance_similarity_matrix(self, base_similarity, members_df, candidates_df, skill_weights=None):
        """
        Enhance TF-IDF similarity with fuzzy matching bonuses (with skill weights and synonyms).
        Returns a new matrix with fuzzy bonuses added (capped at 1.0).
        Shows a progress bar for computation.
        """
        enhanced_matrix = base_similarity.copy()
        total = len(members_df) * len(candidates_df)
        print(f"Enhancing similarity matrix with fuzzy scores ({len(members_df)} members x {len(candidates_df)} candidates)...")
        with tqdm(total=total, desc="Fuzzy Enhancement", ncols=80) as pbar:
            for i, member_row in members_df.iterrows():
                for j, candidate_row in candidates_df.iterrows():
                    fuzzy_score = self.calculate_fuzzy_score(
                        str(member_row.get('Refined_Description', '')),
                        str(candidate_row.get('Refined_Profile_Tokens', '')),
                        skill_weights=skill_weights
                    )
                    fuzzy_bonus = fuzzy_score * 0.125
                    enhanced_matrix[i, j] = min(base_similarity[i, j] + fuzzy_bonus, 1.0)
                    pbar.update(1)
        print("Fuzzy enhancement complete.")
        return enhanced_matrix

    def candidate_vs_all_members(self, candidate_skills, members_df, skill_col='Refined_Description', skill_weights=None):
        """
        Compute fuzzy scores for a single candidate against all members.
        Returns a list of (member_index, score) tuples.
        """
        scores = []
        for i, member_row in members_df.iterrows():
            member_skills = str(member_row.get(skill_col, ''))
            score = self.calculate_fuzzy_score(member_skills, candidate_skills, skill_weights=skill_weights)
            scores.append((i, score))
        return scores

    def all_members_vs_candidate(self, member_skills, candidates_df, skill_col='Refined_Profile_Tokens', skill_weights=None):
        """
        Compute fuzzy scores for a single member against all candidates.
        Returns a list of (candidate_index, score) tuples.
        """
        scores = []
        for j, candidate_row in candidates_df.iterrows():
            candidate_skills = str(candidate_row.get(skill_col, ''))
            score = self.calculate_fuzzy_score(member_skills, candidate_skills, skill_weights=skill_weights)
            scores.append((j, score))
        return scores

def save_fuzzy_matrix_to_file(matrix, filename="fuzzy_similarity_matrix.pkl"):
    print(f"[DEBUG] About to save fuzzy matrix to {filename} (shape: {matrix.shape})")
    with open(filename, "wb") as f:
        pickle.dump(matrix, f)
    print(f"[DEBUG] Finished saving fuzzy matrix to {filename}")

def load_fuzzy_matrix_from_file(filename="fuzzy_similarity_matrix.pkl"):
    if not os.path.exists(filename):
        raise FileNotFoundError(f"Fuzzy similarity file '{filename}' not found. Run the update script to generate it.")
    with open(filename, "rb") as f:
        return pickle.load(f)

def compute_and_save_fuzzy_matrix(members_df, candidates_df, skill_weights=None, filename="fuzzy_similarity_matrix.pkl"):
    matcher = FuzzyMatcher(threshold=75, synonym_dict=synonym_dict)
    base = np.zeros((len(members_df), len(candidates_df)))
    fuzzy_matrix = matcher.enhance_similarity_matrix(base, members_df, candidates_df, skill_weights=skill_weights)
    print(f"[DEBUG] About to call save_fuzzy_matrix_to_file with shape {fuzzy_matrix.shape}")
    save_fuzzy_matrix_to_file(fuzzy_matrix, filename)
    print(f"Fuzzy similarity matrix computed and saved to {filename}")

def get_or_compute_fuzzy_matrix(members_df, candidates_df, skill_weights=None, filename="fuzzy_similarity_matrix.pkl", force_recompute=False):
    """
    Loads the fuzzy similarity matrix from file if it exists (and force_recompute is False),
    otherwise computes and saves it.
    Returns the fuzzy similarity matrix.
    """
    if not force_recompute and os.path.exists(filename):
        print(f"Loading cached fuzzy similarity matrix from {filename}...")
        with open(filename, "rb") as f:
            return pickle.load(f)
    print("Computing fuzzy similarity matrix (this may take a while)...")
    matcher = FuzzyMatcher(threshold=75, synonym_dict=synonym_dict)
    base = np.zeros((len(members_df), len(candidates_df)))
    fuzzy_matrix = matcher.enhance_similarity_matrix(base, members_df, candidates_df, skill_weights=skill_weights)
    print(f"[DEBUG] About to call save_fuzzy_matrix_to_file with shape {fuzzy_matrix.shape}")
    save_fuzzy_matrix_to_file(fuzzy_matrix, filename)
    print(f"Fuzzy similarity matrix computed and saved to {filename}")
    return fuzzy_matrix

if __name__ == "__main__":
    print("\n--- FuzzyWuzzy Demo ---")
    skill1 = "Machine Learning"
    skill2 = "ML"
    print(f"Ratio: {fuzz.ratio(skill1, skill2)}")
    print(f"Partial Ratio: {fuzz.partial_ratio(skill1, skill2)}")
    print(f"Token Set Ratio: {fuzz.token_set_ratio(skill1, skill2)}\n")

    # Use imported synonym_dict and skill_weights
    fuzzy_matcher = FuzzyMatcher(threshold=75, synonym_dict=synonym_dict)
    member_skills = "machine learning python data science"
    candidate_skills = "ML Python statistics"
    fuzzy_score = fuzzy_matcher.calculate_fuzzy_score(member_skills, candidate_skills, skill_weights=skill_weights)
    print(f"Fuzzy similarity (with weights & synonyms) between member and candidate skills: {fuzzy_score:.2f}")

    print("\n--- Matrix Enhancement Demo ---")
    import pandas as pd
    members_df = pd.DataFrame({
        'Refined_Description': ["machine learning python data science", "deep learning AI"]
    })
    candidates_df = pd.DataFrame({
        'Refined_Profile_Tokens': ["ML Python statistics", "AI deep learning"]
    })
    base_similarity = np.array([[0.5, 0.2], [0.1, 0.7]])
    print("Base similarity matrix:\n", base_similarity)
    enhanced = fuzzy_matcher.enhance_similarity_matrix(base_similarity, members_df, candidates_df, skill_weights=skill_weights)
    print("Enhanced similarity matrix:\n", enhanced)

    # Show detailed fuzzy scores for each pair
    print("\n--- Detailed Fuzzy Scores (with weights & synonyms) ---")
    for i, member_row in members_df.iterrows():
        for j, candidate_row in candidates_df.iterrows():
            score = fuzzy_matcher.calculate_fuzzy_score(
                str(member_row['Refined_Description']),
                str(candidate_row['Refined_Profile_Tokens']),
                skill_weights=skill_weights
            )
            print(f"Member {i} vs Candidate {j}: Fuzzy Score = {score:.2f}")

    # Demo: Candidate vs all members
    print("\n--- Candidate vs All Members (Fuzzy Scores, weights & synonyms) ---")
    candidate_skills = "ML Python statistics"
    scores = fuzzy_matcher.candidate_vs_all_members(candidate_skills, members_df, skill_weights=skill_weights)
    for idx, score in scores:
        print(f"Candidate vs Member {idx}: Fuzzy Score = {score:.2f}")

    # Demo: All members vs a candidate
    print("\n--- All Members vs Candidate (Fuzzy Scores, weights & synonyms) ---")
    member_skills = "machine learning python data science"
    scores = fuzzy_matcher.all_members_vs_candidate(member_skills, candidates_df, skill_weights=skill_weights)
    for idx, score in scores:
        print(f"Member vs Candidate {idx}: Fuzzy Score = {score:.2f}")

    # Example usage: compute and save fuzzy matrix for the real datasets
    import pandas as pd
    members_df = pd.read_csv("member_dataset_refined.csv")
    candidates_df = pd.read_csv("candidate_dataset_refined.csv")
    compute_and_save_fuzzy_matrix(members_df, candidates_df, skill_weights=skill_weights)
    # To load later:
    # fuzzy_matrix = load_fuzzy_matrix_from_file()





