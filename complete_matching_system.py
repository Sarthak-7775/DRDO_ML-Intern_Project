# File names and columns correct only , check for node2vec usage
# import all files here

from tf_idf import TFIDFMatcher
from fuzzy_enhancement import FuzzyMatcher
from graph_vectorization import GraphVectorizer
from hybrid_scoring import HybridScorer
from fuzzy_cmeans import all_candidates_vs_all_members

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from fuzzywuzzy import fuzz, process
import networkx as nx
from node2vec import Node2Vec
import warnings
warnings.filterwarnings('ignore')

# Include all previous classes here or import them
# from tfidf_implementation import TFIDFMatcher
# from fuzzy_implementation import FuzzyMatcher
# from graph_implementation import GraphVectorizer
# from hybrid_scoring import HybridScorer

class MemberCandidateMatchingSystem:
    """
    Complete member-candidate matching system
    
    Purpose: Orchestrates all components to find optimal matches
    """
    
    def __init__(self, tfidf_weight=0.3, fuzzy_weight=0.3, graph_weight=0.4):
        """
        Initialize the complete matching system
        
        Parameters:
        - tfidf_weight: Weight for TF-IDF similarity (0.3 = 30%)
        - fuzzy_weight: Weight for fuzzy matching (0.3 = 30%)
        - graph_weight: Weight for graph vectorization (0.4 = 40%)
        """
        self.tfidf_matcher = TFIDFMatcher()
        self.fuzzy_matcher = FuzzyMatcher()
        self.graph_vectorizer = GraphVectorizer()
        self.hybrid_scorer = HybridScorer(tfidf_weight, fuzzy_weight, graph_weight)
        
        self.members_df = None
        self.candidates_df = None
        self.results = None
    
    def load_data(self, members_df, candidates_df):
        """
        Load and store member and candidate data
        
        Purpose: Prepares data for processing
        """
        self.members_df = members_df.copy()
        self.candidates_df = candidates_df.copy()
        
        # Preprocess skills
        self.members_df['Refined_Description'] = self.members_df['Expertise_Areas'].apply(self.preprocess_skills)
        # Use the correct column name 'Skills' for candidate skills
        self.candidates_df['Refined_Profile_Tokens'] = self.candidates_df['Skills'].apply(self.preprocess_skills)
        
        print(f"Loaded {len(self.members_df)} members and {len(self.candidates_df)} candidates")
    
    def preprocess_skills(self, text):
        """
        Clean and standardize skill text data
        
        Purpose: Normalizes skill names for better matching
        """
        if pd.isna(text):
            return ""
        # Convert to lowercase and clean
        cleaned = text.lower().replace(',', ' ').replace('/', ' ').replace('-', ' ')
        # Remove extra spaces
        return ' '.join(cleaned.split())
    
    def get_or_compute_fcm_matrix(self, member_matrix, candidate_matrix, n_clusters=4, filename="fcm_similarity_matrix.pkl", force_recompute=False):
        import pickle, os
        if not force_recompute and os.path.exists(filename):
            print(f"Loading cached FCM similarity matrix from {filename}...")
            with open(filename, "rb") as f:
                return pickle.load(f)
        print("Computing FCM similarity matrix (this may take a while)...")
        from fuzzy_cmeans import all_candidates_vs_all_members
        n_members = member_matrix.shape[0]
        n_candidates = candidate_matrix.shape[0]
        fcm_results = all_candidates_vs_all_members(n_clusters=n_clusters)
        fcm_similarity = np.zeros((n_members, n_candidates))
        for cand in fcm_results:
            fcm_similarity[:, cand['candidate_idx']] = cand['similarity_vector']
        with open(filename, "wb") as f:
            pickle.dump(fcm_similarity, f)
        print(f"FCM similarity matrix computed and saved to {filename}")
        return fcm_similarity

    def get_or_compute_graph_matrix(self, n_members, n_candidates, filename="graph_similarity_matrix.pkl", force_recompute=False):
        import pickle, os
        if not force_recompute and os.path.exists(filename):
            print(f"Loading cached graph similarity matrix from {filename}...")
            with open(filename, "rb") as f:
                return pickle.load(f)
        print("Computing/loading graph similarity matrix...")
        from graph_similarity_store import load_graph_similarity
        graph_similarity, _ = load_graph_similarity()
        if graph_similarity.shape != (n_members, n_candidates):
            raise RuntimeError(f"Graph similarity shape mismatch: {graph_similarity.shape} vs ({n_members},{n_candidates})")
        with open(filename, "wb") as f:
            pickle.dump(graph_similarity, f)
        print(f"Graph similarity matrix saved to {filename}")
        return graph_similarity

    def find_matches(self, force_recompute=False):
        """
        Execute the complete matching process
        
        Purpose: Runs all matching algorithms and produces results
        """
        import os, pickle
        results_cache_file = "matching_results.pkl"
        if not force_recompute and os.path.exists(results_cache_file):
            print(f"Loading cached matching results from {results_cache_file}...")
            with open(results_cache_file, "rb") as f:
                self.results = pickle.load(f)
            print(f"✓ Loaded {len(self.results)} member-candidate pairs from cache.")
            return self.results

        print("Starting member-candidate matching process...")
        print("="*60)
        # Step 1: TF-IDF Similarity
        print("Step 1/6: Calculating TF-IDF similarity...")
        member_vectors, candidate_vectors = self.tfidf_matcher.fit_transform(
            self.members_df['Refined_Description'],
            self.candidates_df['Refined_Profile_Tokens']
        )
        tfidf_similarity = self.tfidf_matcher.calculate_similarity(member_vectors, candidate_vectors)
        print(f"✓ TF-IDF completed. Max similarity: {tfidf_similarity.max():.3f}")
        def print_stats(name, mat):
            print(f"{name}: min={mat.min():.3f}, max={mat.max():.3f}, mean={mat.mean():.3f}, shape={mat.shape}")
        print_stats('TF-IDF', tfidf_similarity)
        # Show a few sample preprocessed skills for sanity check
        print("Sample member Refined_Description:", self.members_df['Refined_Description'].head(3).tolist())
        print("Sample candidate Refined_Profile_Tokens:", self.candidates_df['Refined_Profile_Tokens'].head(3).tolist())

        # Step 2: Fuzzy Enhanced Similarity (load from static file if available)
        print("\nStep 2/6: Applying fuzzy matching enhancements...")
        from fuzzy_enhancement import get_or_compute_fuzzy_matrix
        fuzzy_similarity = get_or_compute_fuzzy_matrix(self.members_df, self.candidates_df, force_recompute=force_recompute)
        print(f"✓ Fuzzy similarity ready. Max similarity: {fuzzy_similarity.max():.3f}")
        print_stats('Fuzzy', fuzzy_similarity)

        # Step 3: Fuzzy C-Means Clustering (improved: use dot product of memberships)
        print("\nStep 3/6: Fuzzy C-Means clustering on skill vectors (improved)...")
        member_matrix = self.tfidf_matcher.get_member_skill_matrix().toarray()
        candidate_matrix = self.tfidf_matcher.get_candidate_skill_matrix().toarray()
        fcm_similarity = self.get_or_compute_fcm_matrix(member_matrix, candidate_matrix, force_recompute=force_recompute)
        print(f"✓ FCM completed. Max similarity: {fcm_similarity.max():.3f}")
        print_stats('FCM', fcm_similarity)

        # Step 4: Graph Vectorization
        print("\nStep 4/6: Loading graph similarity matrix from static files...")
        n_members = len(self.members_df)
        n_candidates = len(self.candidates_df)
        graph_similarity = self.get_or_compute_graph_matrix(n_members, n_candidates, force_recompute=force_recompute)
        print(f"✓ Graph vectorization loaded. Max similarity: {graph_similarity.max():.3f}")
        print_stats('Graph', graph_similarity)

        # Step 5: Final Hybrid Scores (weighted sum)
        print("\nStep 5/6: Calculating final hybrid scores...")
        def norm(mat):
            return (mat - mat.min()) / (mat.max() - mat.min()) if mat.max() > mat.min() else mat
        tfidf_similarity_n = norm(tfidf_similarity)
        fuzzy_similarity_n = norm(fuzzy_similarity)
        graph_similarity_n = norm(graph_similarity)
        fcm_similarity_n = norm(fcm_similarity)
        # You can tune these weights as needed
        final_scores = (
            0.55 * graph_similarity_n +
            0.20 * fcm_similarity_n +
            0.15 * (fuzzy_similarity_n - tfidf_similarity_n) +
            0.10 * tfidf_similarity_n
        )
        final_scores = np.clip(final_scores, 0, 1)
        print(f"✓ Hybrid scoring completed. Max score: {final_scores.max():.3f}")

        # Step 6: Generate Results DataFrame
        print("\nStep 6/6: Generating results...")
        results = []
        for i, member_row in self.members_df.iterrows():
            for j, candidate_row in self.candidates_df.iterrows():
                results.append({
                    'Member_ID': member_row.get('EmpID', ''),
                    'Member_Name': member_row.get('Name', ''),
                    'Member_Experience': member_row.get('Years_of_Experience', ''),
                    'Member_Available': member_row.get('Availability_Status', ''),
                    'Candidate_ID': candidate_row.get('Candidate_ID', ''),
                    'Position': candidate_row.get('Job_Level_Applied', ''),
                    'Min_Experience': candidate_row.get('Years_Of_Work_Experience', ''),
                    'TF_IDF_Score': tfidf_similarity[i, j],
                    'Fuzzy_Score': fuzzy_similarity[i, j],
                    'FCM_Score': fcm_similarity[i, j],
                    'Graph_Score': graph_similarity[i, j],
                    'Final_Score': final_scores[i, j],
                    'Suitability_Percentage': final_scores[i, j] * 100
                })
        self.results = pd.DataFrame(results)
        self.results = self.results.sort_values('Final_Score', ascending=False)
        with open(results_cache_file, "wb") as f:
            pickle.dump(self.results, f)
        print(f"✓ Results generated, sorted, and cached to {results_cache_file}\n{'='*60}")
        print(f"🎯 Matching process completed! Found {len(self.results)} member-candidate pairs.")
        return self.results
    
    def print_detailed_results(self, top_n=10):
        """
        Print detailed matching results
        
        Purpose: Displays top matches with score breakdowns
        """
        if self.results is None:
            print("No results available. Run find_matches() first.")
            return
        
        print(f"\n📊 TOP {top_n} MEMBER-CANDIDATE MATCHES (Minimal View)")
        print("="*80)
        
        for idx, row in self.results.head(top_n).iterrows():
            print(f"{idx+1}. {row['Member_Name']} → {row['Position']} | Suitability: {row['Suitability_Percentage']:.1f}% | Graph: {row['Graph_Score']:.3f} | FCM: {row['FCM_Score']:.3f} | Fuzzy: {row['Fuzzy_Score']:.3f} | TF-IDF: {row['TF_IDF_Score']:.3f}")
        print("-"*70)
    
    def get_best_matches_by_candidate(self):
        """
        Get the best member match for each candidate position
        
        Purpose: Provides a summary of optimal assignments
        """
        if self.results is None:
            print("No results available. Run find_matches() first.")
            return None
        
        best_matches = self.results.groupby('Candidate_ID').first().reset_index()
        
        print("\n🏆 BEST MEMBER FOR EACH CANDIDATE POSITION")
        print("="*60)
        for _, row in best_matches.iterrows():
            print(f"{row['Position']} → {row['Member_Name']} ({row['Suitability_Percentage']:.1f}%)")
        
        return best_matches
    
    def export_results(self, filename='matching_results.csv'):
        """
        Export results to CSV file
        
        Purpose: Saves results for further analysis or record keeping
        """
        if self.results is None:
            print("No results available. Run find_matches() first.")
            return
        
        self.results.to_csv(filename, index=False)
        print(f"✓ Results exported to {filename}")


# Remove any top-level test/demo code from graph_vectorization.py and tf_idf.py
# Only keep class/function definitions and wrap any test/demo code in if __name__ == "__main__":
# This prevents recomputation and unwanted output when importing these modules.
#
# No changes needed in this file, but you must update graph_vectorization.py and tf_idf.py as described.
#
# For example, in graph_vectorization.py:
# if __name__ == "__main__":
#     # Example/test/demo code here
#     pass
#
# In tf_idf.py:
# if __name__ == "__main__":
#     # Example/test/demo code here
#     pass
#
# This will ensure that only the main script controls computation and output.

if __name__ == "__main__":
    # Load your data (adjust column names to match your CSV files)
    members_df = pd.read_csv('member_dataset_refined.csv')
    candidates_df = pd.read_csv('candidate_dataset_refined.csv')

    # Initialize the matching system with default weights
    matching_system = MemberCandidateMatchingSystem(
        tfidf_weight=0.15,     # 15% weight to TF-IDF
        fuzzy_weight=0.15,     # 15% weight to fuzzy matching
        graph_weight=0.7       # 70% weight to graph embeddings (dominant)
    )

    # Load data and run matching
    matching_system.load_data(members_df, candidates_df)
    results = matching_system.find_matches()

    # Display detailed results
    matching_system.print_detailed_results(top_n=10)

    # Get best match for each candidate
    best_matches = matching_system.get_best_matches_by_candidate()

    # Export results
    matching_system.export_results('matching_results.csv')

    # Custom Configuration example
    # Configuration for exact keyword matching priority
    exact_matching_system = MemberCandidateMatchingSystem(
        tfidf_weight=0.2,
        fuzzy_weight=0.1,
        graph_weight=0.7
    )

    # Configuration for semantic relationship priority (graph still dominant)
    semantic_matching_system = MemberCandidateMatchingSystem(
        tfidf_weight=0.1,
        fuzzy_weight=0.2,
        graph_weight=0.7
    )

    # Configuration for balanced approach with fuzzy emphasis (graph still dominant)
    fuzzy_emphasis_system = MemberCandidateMatchingSystem(
        tfidf_weight=0.1,
        fuzzy_weight=0.2,
        graph_weight=0.7
    )
