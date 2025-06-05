# File names and columns correct only , check for node2vec usage
# import all files here

from tf_idf import TFIDFMatcher
from fuzzy_enhancement import FuzzyMatcher
from graph_vectorization import GraphVectorizer
from hybrid_scoring import HybridScorer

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
    
    def find_matches(self):
        """
        Execute the complete matching process
        
        Purpose: Runs all matching algorithms and produces results
        """
        print("Starting member-candidate matching process...")
        print("="*60)
        
        # Step 1: TF-IDF Similarity
        print("Step 1/5: Calculating TF-IDF similarity...")
        member_vectors, candidate_vectors = self.tfidf_matcher.fit_transform(
            self.members_df['Refined_Description'],
            self.candidates_df['Refined_Profile_Tokens']
        )
        tfidf_similarity = self.tfidf_matcher.calculate_similarity(member_vectors, candidate_vectors)
        print(f"✓ TF-IDF completed. Max similarity: {tfidf_similarity.max():.3f}")
        print(f"TF-IDF similarity matrix shape: {tfidf_similarity.shape}")
        
        # Step 2: Fuzzy Enhanced Similarity
        print("\nStep 2/5: Applying fuzzy matching enhancements...")
        fuzzy_similarity = self.fuzzy_matcher.enhance_similarity_matrix(
            tfidf_similarity, self.members_df, self.candidates_df
        )
        print(f"✓ Fuzzy matching completed. Max similarity: {fuzzy_similarity.max():.3f}")
        print(f"Fuzzy similarity matrix shape: {fuzzy_similarity.shape}")
        
        # Step 3: Graph Vectorization
        print("\nStep 3/5: Loading graph similarity matrix from static files...")
        from graph_similarity_store import load_graph_similarity
        try:
            graph_similarity, sim_df = load_graph_similarity()
            print("Loaded stored graph similarity matrix and DataFrame from .npy and .csv files.")
            print("Graph similarity matrix (sample):\n", graph_similarity[:3, :3])
            print("Graph similarity DataFrame (head):\n", sim_df.head())
            # Check for shape mismatch
            if graph_similarity.shape != (len(self.members_df), len(self.candidates_df)):
                print(f"Warning: Shape mismatch!\n  Loaded graph_similarity shape: {graph_similarity.shape}\n  Members: {len(self.members_df)}, Candidates: {len(self.candidates_df)}")
                print("If this is not expected, regenerate the graph similarity files with the current data.")
        except Exception as e:
            print("Error: Stored graph similarity data not found or failed to load.\nPlease ensure 'graph_similarity.npy' and 'graph_similarity.csv' exist.\nGenerate them using the graph_similarity_store.ipynb or the appropriate script OUTSIDE this file.")
            raise RuntimeError("Graph similarity data not available. Aborting matching process.")
        print(f"\u2713 Graph vectorization loaded. Max similarity: {graph_similarity.max():.3f}")
        print(f"Graph similarity matrix shape: {graph_similarity.shape}")
        
        # Show contribution weights
        print("\nModel contribution weights (to final score):")
        print(f"  TF-IDF: {self.hybrid_scorer.tfidf_weight*100:.1f}%")
        print(f"  Fuzzy:  {self.hybrid_scorer.fuzzy_weight*100:.1f}%")
        print(f"  Graph:  {self.hybrid_scorer.graph_weight*100:.1f}% (dominant)")
        
        # Step 4: Final Hybrid Scores
        print("\nStep 4/5: Calculating final hybrid scores...")
        final_scores = self.hybrid_scorer.calculate_final_scores(
            tfidf_similarity, fuzzy_similarity, graph_similarity,
            self.members_df, self.candidates_df
        )
        print(f"✓ Hybrid scoring completed. Max score: {final_scores.max():.3f}")
        
        # Step 5: Generate Results DataFrame
        print("\nStep 5/5: Generating results...")
        results = []
        for i, member_row in self.members_df.iterrows():
            for j, candidate_row in self.candidates_df.iterrows():
                results.append({
                    'Member_ID': member_row['MemberID'],
                    'Member_Name': member_row['Name'],
                    'Member_Experience': member_row['Years_of_Experience'],
                    'Member_Available': member_row['Is_Available'],
                    'Candidate_ID': candidate_row['CandidateID'],
                    'Position': candidate_row['Position'],
                    'Min_Experience': candidate_row['Min_Experience'],
                    'TF_IDF_Score': tfidf_similarity[i, j],
                    'Fuzzy_Score': fuzzy_similarity[i, j],
                    'Graph_Score': graph_similarity[i, j],
                    'Final_Score': final_scores[i, j],
                    'Suitability_Percentage': final_scores[i, j] * 100
                })
        
        self.results = pd.DataFrame(results)
        self.results = self.results.sort_values('Final_Score', ascending=False)
        
        print("✓ Results generated and sorted by final score")
        print("="*60)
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
        
        print(f"\n📊 TOP {top_n} MEMBER-CANDIDATE MATCHES")
        print("="*80)
        
        for idx, row in self.results.head(top_n).iterrows():
            print(f"\n{idx+1}. 👤 {row['Member_Name']} → 💼 {row['Position']}")
            print(f"   🎯 Suitability: {row['Suitability_Percentage']:.1f}%")
            print(f"   📈 Score Breakdown:")
            print(f"     • TF-IDF:     {row['TF_IDF_Score']:.3f} (keyword matching)")
            print(f"     • Fuzzy:      {row['Fuzzy_Score']:.3f} (variation handling)")
            print(f"     • Graph:      {row['Graph_Score']:.3f} (semantic relationships)")
            print(f"     • Final:      {row['Final_Score']:.3f}")
            
            # Add experience and availability info
            exp_status = "✓" if row['Member_Experience'] >= row['Min_Experience'] else "✗"
            avail_status = "✓" if row['Member_Available'] else "✗"
            print(f"   📋 Experience: {row['Member_Experience']}y (req: {row['Min_Experience']}y) {exp_status}")
            print(f"   📅 Available: {row['Member_Available']} {avail_status}")
            print("-" * 70)
    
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
    matching_system.export_results('my_matching_results.csv')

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
