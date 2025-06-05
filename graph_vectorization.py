# using Word2Vec instead of Node2Vec as it is not getting installed properly
# The main difference is that you will need to generate random walks yourself, as Word2Vec does not handle graphs directly.
from data import members_df, candidates_df
from node2vec import Node2Vec
import networkx as nx
# from gensim.models import Word2Vec
import numpy as np
import random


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
        
        for i, member_row in members_df.iterrows():
            member_skills = [skill.strip() for skill in member_row['Refined_Description'].split() if skill.strip()]
            
            for j, candidate_row in candidates_df.iterrows():
                candidate_skills = [skill.strip() for skill in candidate_row['Refined_Profile_Tokens'].split() if skill.strip()]
                
                # Calculate average embedding similarity
                similarities = []
                
                for member_skill in member_skills:
                    for candidate_skill in candidate_skills:
                        try:
                            # Get embeddings for both skills
                            member_vec = self.node2vec_model.wv[member_skill]
                            candidate_vec = self.node2vec_model.wv[candidate_skill]
                            
                            # Calculate cosine similarity
                            sim = np.dot(member_vec, candidate_vec) / (
                                np.linalg.norm(member_vec) * np.linalg.norm(candidate_vec)
                            )
                            similarities.append(sim)
                        except KeyError:
                            # Skill not in vocabulary
                            continue
                
                # Average similarity
                if similarities:
                    similarity_matrix[i, j] = np.mean(similarities)
                else:
                    similarity_matrix[i, j] = 0
        
        return similarity_matrix
    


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



# from data import members_df, candidates_df
# import networkx as nx
# from gensim.models import Word2Vec
# import numpy as np
# import random

# class GraphVectorizer:
#     def __init__(self, dimensions=64, walk_length=30, num_walks=200):
#         self.dimensions = dimensions
#         self.walk_length = walk_length
#         self.num_walks = num_walks
#         self.graph = nx.Graph()
#         self.word2vec_model = None

#     def build_skill_graph(self, members_df, candidates_df):
#         all_skill_sets = []
#         for skills in members_df['Refined_Description']:
#             skill_set = [skill.strip() for skill in skills.split() if skill.strip()]
#             all_skill_sets.append(skill_set)
#         for skills in candidates_df['Refined_Profile_Tokens']:
#             skill_set = [skill.strip() for skill in skills.split() if skill.strip()]
#             all_skill_sets.append(skill_set)
#         all_skills = set()
#         for skill_set in all_skill_sets:
#             all_skills.update(skill_set)
#         for skill in all_skills:
#             self.graph.add_node(skill)
#         for skill_set in all_skill_sets:
#             for i, skill1 in enumerate(skill_set):
#                 for j, skill2 in enumerate(skill_set):
#                     if i != j:
#                         if self.graph.has_edge(skill1, skill2):
#                             self.graph[skill1][skill2]['weight'] += 1
#                         else:
#                             self.graph.add_edge(skill1, skill2, weight=1)
#         print(f"Graph created with {self.graph.number_of_nodes()} nodes and {self.graph.number_of_edges()} edges")

#     def _random_walk(self, start_node):
#         walk = [start_node]
#         while len(walk) < self.walk_length:
#             cur = walk[-1]
#             neighbors = list(self.graph.neighbors(cur))
#             if neighbors:
#                 walk.append(random.choice(neighbors))
#             else:
#                 break
#         return walk

#     def generate_walks(self):
#         walks = []
#         nodes = list(self.graph.nodes())
#         for _ in range(self.num_walks):
#             random.shuffle(nodes)
#             for node in nodes:
#                 walks.append(self._random_walk(node))
#         return walks

#     def train_embeddings(self):
#         if self.graph.number_of_nodes() == 0:
#             raise ValueError("Graph is empty. Build graph first.")
#         walks = self.generate_walks()
#         self.word2vec_model = Word2Vec(
#             sentences=walks,
#             vector_size=self.dimensions,
#             window=10,
#             min_count=1,
#             sg=1,  # skip-gram
#             workers=1,
#             epochs=1
#         )
#         print("Word2Vec embeddings trained successfully")

#     def calculate_graph_similarity(self, members_df, candidates_df):
#         if self.word2vec_model is None:
#             raise ValueError("Model not trained. Train embeddings first.")
#         similarity_matrix = np.zeros((len(members_df), len(candidates_df)))
#         for i, member_row in members_df.iterrows():
#             member_skills = [skill.strip() for skill in member_row['Refined_Description'].split() if skill.strip()]
#             for j, candidate_row in candidates_df.iterrows():
#                 candidate_skills = [skill.strip() for skill in candidate_row['Refined_Profile_Tokens'].split() if skill.strip()]
#                 similarities = []
#                 for member_skill in member_skills:
#                     for candidate_skill in candidate_skills:
#                         try:
#                             member_vec = self.word2vec_model.wv[member_skill]
#                             candidate_vec = self.word2vec_model.wv[candidate_skill]
#                             sim = np.dot(member_vec, candidate_vec) / (
#                                 np.linalg.norm(member_vec) * np.linalg.norm(candidate_vec)
#                             )
#                             similarities.append(sim)
#                         except KeyError:
#                             continue
#                 if similarities:
#                     similarity_matrix[i, j] = np.mean(similarities)
#                 else:
#                     similarity_matrix[i, j] = 0
#         return similarity_matrix

# # Example Usage to check its functionality:

# graph_vectorizer = GraphVectorizer(dimensions=64)
# graph_vectorizer.build_skill_graph(members_df, candidates_df)
# graph_vectorizer.train_embeddings()
# graph_similarity = graph_vectorizer.calculate_graph_similarity(members_df, candidates_df)
# print(f"Graph similarity shape: {graph_similarity.shape}")
# print(f"Max similarity: {graph_similarity.max():.3f}")