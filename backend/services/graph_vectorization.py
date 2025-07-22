# using Word2Vec instead of Node2Vec as it is not getting installed properly
# The main difference is that you will need to generate random walks yourself, as Word2Vec does not handle graphs directly.
from backend.services.data import members_df, candidates_df
from node2vec import Node2Vec
import networkx as nx
# from gensim.models import Word2Vec
import numpy as np
import random
from tqdm import tqdm


# Nodes are skills.
# Edges connect skills that appear together in at least one skill set.
# Edge weights represent how often two skills co-occur.

class GraphVectorizer:
    """
    Graph-based skill embedding system using Node2Vec
    
    Purpose: Captures semantic relationships between skills
    """
    
    def __init__(self, dimensions=64, walk_length=30, num_walks=200):
        """
        Initialize graph vectorizer parameters
        
        Parameters:
        - dimensions: Size of embedding vectors
        - walk_length: Length of random walks
        - num_walks: Number of walks per node
        """
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.graph = nx.Graph()
        self.node2vec_model = None
    
    def build_skill_graph(self, members_df, candidates_df):
        
        all_skill_sets = []

        # strip -> skip whitespaces , split -> split by space
        #  may also add experience thing, etc later here or add it in hybrid file
        
        for skills in members_df['Refined_Description']:
            skill_set = [skill.strip() for skill in skills.split() if skill.strip()]
            all_skill_sets.append(skill_set)
        
        for skills in candidates_df['Refined_Profile_Tokens']:
            skill_set = [skill.strip() for skill in skills.split() if skill.strip()]
            all_skill_sets.append(skill_set)
        
        # Add nodes for all skills
        all_skills = set()
        for skill_set in all_skill_sets:
            all_skills.update(skill_set)
        
        for skill in all_skills:
            self.graph.add_node(skill)
        
        # Add edges for co-occurring skills
        for skill_set in all_skill_sets:
            for i, skill1 in enumerate(skill_set):
                for j, skill2 in enumerate(skill_set):
                    if i != j:
                        if self.graph.has_edge(skill1, skill2):
                            self.graph[skill1][skill2]['weight'] += 1
                        else:
                            self.graph.add_edge(skill1, skill2, weight=1)
        
        print(f"Graph created with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")
    
    def train_embeddings(self):
        """
        Train Node2Vec embeddings on the skill graph
        
        Purpose: Learns dense vector representations of skills
        """
        if self.graph.number_of_nodes() == 0:
            raise ValueError("Graph is empty. Build graph first.")
        
        # Create Node2Vec model
        node2vec = Node2Vec(
            self.graph,
            dimensions=self.dimensions,
            walk_length=self.walk_length,
            num_walks=self.num_walks,
            workers=1  # Set to 1 to avoid multiprocessing issues
        )
        
        # Train the model
        self.node2vec_model = node2vec.fit(window=10, min_count=1, batch_words=4)
        
        print("Node2Vec embeddings trained successfully")
    
    def calculate_graph_similarity(self, members_df, candidates_df):
        """
        graph embeddings
        semantic relationships to compute skill similarity
        """
        if self.node2vec_model is None:
            raise ValueError("Model not trained. Train embeddings first.")
        similarity_matrix = np.zeros((len(members_df), len(candidates_df)))
        total = len(members_df) * len(candidates_df)
        print(f"Calculating graph-based similarity ({len(members_df)} members x {len(candidates_df)} candidates)...")
        with tqdm(total=total, desc="Graph Similarity", ncols=80) as pbar:
            for i, member_row in members_df.iterrows():
                member_skills = [skill.strip() for skill in member_row['Refined_Description'].split() if skill.strip()]
                for j, candidate_row in candidates_df.iterrows():
                    candidate_skills = [skill.strip() for skill in candidate_row['Refined_Profile_Tokens'].split() if skill.strip()]
                    similarities = []
                    for member_skill in member_skills:
                        for candidate_skill in candidate_skills:
                            try:
                                member_vec = self.node2vec_model.wv[member_skill]
                                candidate_vec = self.node2vec_model.wv[candidate_skill]
                                sim = np.dot(member_vec, candidate_vec) / (
                                    np.linalg.norm(member_vec) * np.linalg.norm(candidate_vec)
                                )
                                similarities.append(sim)
                            except KeyError:
                                continue
                    if similarities:
                        similarity_matrix[i, j] = np.mean(similarities)
                    else:
                        similarity_matrix[i, j] = 0
                    pbar.update(1)
        print("Graph similarity computation complete.")
        return similarity_matrix
    


if __name__ == "__main__":
    # Example Usage to check its functionality:
    # Initialize graph vectorizer
    graph_vectorizer = GraphVectorizer(dimensions=64)

    # Build the skill graph
    graph_vectorizer.build_skill_graph(members_df, candidates_df)

    # Train embeddings
    graph_vectorizer.train_embeddings()

    # Calculate graph-based similarity
    graph_similarity = graph_vectorizer.calculate_graph_similarity(members_df, candidates_df)

    print(f"Graph similarity shape: {graph_similarity.shape}")
    print(f"Max similarity: {graph_similarity.max():.3f}")

    # --- Find the member-candidate pair with the maximum similarity ---
    max_idx = np.unravel_index(np.argmax(graph_similarity), graph_similarity.shape)
    member_idx, candidate_idx = max_idx
    print(f"Best member index: {member_idx}")
    print(f"Best candidate index: {candidate_idx}")
    if hasattr(members_df, 'iloc') and hasattr(candidates_df, 'iloc'):
        print("Best member:")
        print(members_df.iloc[member_idx])
        print("Best candidate:")
        print(candidates_df.iloc[candidate_idx])

    # --- Output: DataFrame of all member-candidate similarities ---
    import pandas as pd
    member_names = members_df['Name'] if 'Name' in members_df.columns else members_df.index.astype(str)
    candidate_names = candidates_df['Name'] if 'Name' in candidates_df.columns else candidates_df.index.astype(str)
    sim_df = pd.DataFrame(graph_similarity, index=member_names, columns=candidate_names)
    print("\nFull member-candidate similarity DataFrame:")
    print(sim_df)

    # --- Test code: Similarity for all members with the first candidate ---
    first_candidate_similarities = graph_similarity[:, 0]
    first_candidate_df = members_df.copy()
    first_candidate_df['GraphSimilarityWithFirstCandidate'] = first_candidate_similarities
    print("\nSimilarity of all members with the first candidate:")
    print(first_candidate_df[['Name', 'GraphSimilarityWithFirstCandidate']])

    # --- Save the graph similarity matrix and DataFrame for fast reuse ---
    from graph_similarity_store import save_graph_similarity
    save_graph_similarity(graph_similarity, members_df, candidates_df)

