import pandas as pd
import numpy as np
from data import members_df, candidates_df
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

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
    def calculate_similarity(self, member_vectors, candidate_vectors):
        """
        Calculate cosine similarity between member and candidate vectors
        
        Purpose: Measures how similar skill sets are based on keyword overlap
        """
        return cosine_similarity(member_vectors, candidate_vectors)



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

    # Check if any other things you can use like cosine similarity to improve it
