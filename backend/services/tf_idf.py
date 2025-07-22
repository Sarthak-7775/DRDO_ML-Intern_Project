import pandas as pd
import numpy as np
from backend.services.data import members_df, candidates_df
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from tqdm import tqdm

class TFIDFMatcher:
    """
    TF-IDF based skill matching system
    Purpose: Calculates similarity based on keyword frequency and importance
    """
    # n_gram -> vectorizer considers both unigram(single) words and bigram(word pairs)
    def __init__(self, max_features=1000, ngram_range=(1, 2)):
       
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            stop_words='english'
        )
        
        # Convertt text skills into numerical vectors
    def fit_transform(self, members_skills, candidates_skills):
        
        # Combine all skills for vocabulary building
        all_skills = list(members_skills) + list(candidates_skills)
        
        # Fit the vectorizer
        self.vectorizer.fit(all_skills)
        
        # Transform member and candidate skills
        member_vectors = self.vectorizer.transform(members_skills)
        candidate_vectors = self.vectorizer.transform(candidates_skills)
        
        return member_vectors, candidate_vectors
    
    # measures cosine angle btw two vectors to determine similarity in a multidimensional space
    # regardless of their magnitude 
    # 1 -> identical, 0 -> no similarity, -1 -> based on tfidf values
    def calculate_similarity(self, member_vectors, candidate_vectors, show_progress=False):
        """
        Calculate cosine similarity between member and candidate vectors
        
        Purpose: Measures how similar skill sets are based on keyword overlap
        If show_progress is True, show a tqdm progress bar.
        """
        if not show_progress:
            return cosine_similarity(member_vectors, candidate_vectors)
        n_members = member_vectors.shape[0]
        n_candidates = candidate_vectors.shape[0]
        similarity_matrix = np.zeros((n_members, n_candidates))
        print(f"Calculating TF-IDF similarity ({n_members} members x {n_candidates} candidates)...")
        with tqdm(total=n_members * n_candidates, desc="TF-IDF Similarity", ncols=80) as pbar:
            for i in range(n_members):
                for j in range(n_candidates):
                    similarity_matrix[i, j] = cosine_similarity(
                        member_vectors[i], candidate_vectors[j]
                    )[0, 0]
                    pbar.update(1)
        print("TF-IDF similarity computation complete.")
        return similarity_matrix
    
    def get_idf_dict(self):
        """
        Return a dictionary mapping skill terms to their IDF values.
        Useful for dynamic skill weighting in fuzzy/hybrid matching.
        """
        if not hasattr(self.vectorizer, 'idf_'):
            raise ValueError("TFIDF vectorizer is not fitted yet. Call fit_transform first.")
        return dict(zip(self.vectorizer.get_feature_names_out(), self.vectorizer.idf_))

    def get_feature_names(self):
        """
        Return the list of feature names (skills/terms) in the TF-IDF vocabulary.
        """
        if not hasattr(self.vectorizer, 'vocabulary_'):
            raise ValueError("TFIDF vectorizer is not fitted yet. Call fit_transform first.")
        return list(self.vectorizer.get_feature_names_out())

    def get_member_skill_matrix(self):
        """
        Return the TF-IDF matrix for all members (n_members x n_features).
        Useful for clustering, visualization, or advanced matching.
        """
        if not hasattr(self.vectorizer, 'vocabulary_'):
            raise ValueError("TFIDF vectorizer is not fitted yet. Call fit_transform first.")
        # Use the same data as was fit for the member matrix
        return self.vectorizer.transform(members_df['Refined_Description'])

    def get_candidate_skill_matrix(self):
        """
        Return the TF-IDF matrix for all candidates (n_candidates x n_features).
        Useful for clustering, visualization, or advanced matching.
        """
        if not hasattr(self.vectorizer, 'vocabulary_'):
            raise ValueError("TFIDF vectorizer is not fitted yet. Call fit_transform first.")
        # Use the same data as was fit for the candidate matrix
        return self.vectorizer.transform(candidates_df['Refined_Profile_Tokens'])

    def get_skill_vector(self, text):
        """
        Return the TF-IDF vector for a single skill string (as 1D array).
        """
        if not hasattr(self.vectorizer, 'vocabulary_'):
            raise ValueError("TFIDF vectorizer is not fitted yet. Call fit_transform first.")
        return self.vectorizer.transform([text]).toarray()[0]

if __name__ == "__main__":
    # Example usage to check its functionality:
    # Initialize the TF-IDF matcher
    tfidf_matcher = TFIDFMatcher()

    # Generate vectors for member and candidate skills
    member_vectors, candidate_vectors = tfidf_matcher.fit_transform(
        members_df['Refined_Description'],
        candidates_df['Refined_Profile_Tokens']
    )

    # Calculate similarity matrix
    tfidf_similarity = tfidf_matcher.calculate_similarity(member_vectors, candidate_vectors)

    # Get similarity between first member and second candidate
    print(f"Similarity: {tfidf_similarity[0, 1]:.2f}")

    # Get similarity between fifth member and seventh candidate
    print(f"Similarity: {tfidf_similarity[4, 6]:.2f}")

    # Finding best member for candidate1
    max_sim = -1
    best_member_idx = -1
    for i in range(tfidf_similarity.shape[0]):
        sim = tfidf_similarity[i, 0] 
        if sim > max_sim:
            max_sim = sim
            best_member_idx = i

    print(f"Member {best_member_idx+1} has the highest similarity ({max_sim:.2f}) with Candidate 1.")

    # Print IDF values for all skills in the vocabulary
    idf_dict = tfidf_matcher.get_idf_dict()
    print("\nTF-IDF IDF values (skill: idf):")
    for skill, idf in sorted(idf_dict.items(), key=lambda x: -x[1]):
        print(f"{skill}: {idf:.3f}")

    # Example: get IDF for a specific skill (case-insensitive lookup)
    skill_query = "python"
    idf_val = idf_dict.get(skill_query.lower())
    if idf_val:
        print(f"\nIDF for '{skill_query}': {idf_val:.3f}")
    else:
        print(f"\nSkill '{skill_query}' not found in TF-IDF vocabulary.")

    # Show top 10 most important skills (highest IDF, i.e., rarest/most distinctive)
    print("\nTop 10 most distinctive skills (by IDF):")
    for skill, idf in sorted(idf_dict.items(), key=lambda x: -x[1])[:10]:
        print(f"{skill}: {idf:.3f}")

    # Show top 10 most common skills (lowest IDF)
    print("\nTop 10 most common skills (by IDF):")
    for skill, idf in sorted(idf_dict.items(), key=lambda x: x[1])[:10]:
        print(f"{skill}: {idf:.3f}")

    # Show a member's and a candidate's skill vector (first row)
    print("\nFirst member's skill vector (sparse):")
    print(member_vectors[0])
    print("\nFirst candidate's skill vector (sparse):")
    print(candidate_vectors[0])

    # Show feature names for the first 10 features
    print("\nFirst 10 skill features:")
    print(tfidf_matcher.get_feature_names()[:10])

    # Example: get the TF-IDF vector for a custom skill string
    custom_skill_str = "python machine learning ai"
    print(f"\nTF-IDF vector for custom skill string '{custom_skill_str}':")
    print(tfidf_matcher.get_skill_vector(custom_skill_str))


    # --- Summary Table ---
    print("\n--- Summary Table: Member vs Candidate Similarity (first 5x5) ---")
    import pandas as pd
    member_names = getattr(members_df, 'Name', None)
    candidate_names = getattr(candidates_df, 'Name', None)
    sim_df = pd.DataFrame(tfidf_similarity[:5, :5])
    if member_names is not None:
        sim_df.index = member_names[:5]
    else:
        sim_df.index = [f"Member {i+1}" for i in range(5)]
    if candidate_names is not None:
        sim_df.columns = candidate_names[:5]
    else:
        sim_df.columns = [f"Candidate {j+1}" for j in range(5)]
    print(sim_df)
