import numpy as np

class HybridScorer:
    """
    Combines TF-IDF, Fuzzy, and Graph scores with experience and availability bonuses
    
    Purpose: Creates final weighted scores for member-candidate matching
    """
    
    def __init__(self, tfidf_weight=0.3, fuzzy_weight=0.3, graph_weight=0.4):
        """
        Initialize scoring weights
        
        Parameters:
        - tfidf_weight: Weight for TF-IDF similarity
        - fuzzy_weight: Weight for fuzzy matching bonus
        - graph_weight: Weight for graph embedding similarity
        """
        self.tfidf_weight = tfidf_weight
        self.fuzzy_weight = fuzzy_weight
        self.graph_weight = graph_weight
    
    def calculate_experience_bonus(self, member_experience, min_experience):
        """
        Calculate bonus based on experience requirements
        
        Purpose: Rewards members who exceed minimum experience
        """
        if member_experience >= min_experience:
            excess_years = member_experience - min_experience
            return min(excess_years * 0.02, 0.1)  # Max 10% bonus
        return -0.05  # 5% penalty for insufficient experience
    
    def calculate_availability_bonus(self, is_available):
        """
        Calculate bonus for member availability
        
        Purpose: Preferences available members
        """
        return 0.05 if is_available else -0.1
    
    def calculate_final_scores(self, tfidf_similarity, fuzzy_similarity, graph_similarity, 
                              members_df, candidates_df, fcm_similarity=None):
        """
        Calculate final hybrid scores with all bonuses and optional FCM similarity.
        If fcm_similarity is provided, use it as an additional component (recommended for new pipeline).
        """
        final_scores = np.zeros((len(members_df), len(candidates_df)))
        # Normalize all similarity matrices to [0, 1] for fair combination
        def norm(mat):
            return (mat - mat.min()) / (mat.max() - mat.min()) if mat.max() > mat.min() else mat
        tfidf_similarity_n = norm(tfidf_similarity)
        fuzzy_similarity_n = norm(fuzzy_similarity)
        graph_similarity_n = norm(graph_similarity)
        if fcm_similarity is not None:
            fcm_similarity_n = norm(fcm_similarity)
        else:
            fcm_similarity_n = None
        # Default weights (can be tuned)
        graph_w = self.graph_weight
        fuzzy_w = self.fuzzy_weight
        tfidf_w = self.tfidf_weight
        fcm_w = 0.2 if fcm_similarity_n is not None else 0.0
        # Renormalize weights if FCM is used
        total_w = graph_w + fuzzy_w + tfidf_w + fcm_w
        graph_w /= total_w
        fuzzy_w /= total_w
        tfidf_w /= total_w
        if fcm_similarity_n is not None:
            fcm_w /= total_w
        for i, member_row in members_df.iterrows():
            for j, candidate_row in candidates_df.iterrows():
                base_score = (
                    graph_w * graph_similarity_n[i, j] +
                    fuzzy_w * (fuzzy_similarity_n[i, j] - tfidf_similarity_n[i, j]) +
                    tfidf_w * tfidf_similarity_n[i, j]
                )
                if fcm_similarity_n is not None:
                    base_score += fcm_w * fcm_similarity_n[i, j]
                exp_bonus = self.calculate_experience_bonus(
                    member_row['Years_of_Experience'],
                    candidate_row['Min_Experience']
                )
                avail_bonus = self.calculate_availability_bonus(member_row['Is_Available'])
                final_scores[i, j] = min(base_score + exp_bonus + avail_bonus, 1.0)
        return final_scores
