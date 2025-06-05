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
                              members_df, candidates_df):
        """
        Calculate final hybrid scores with all bonuses
        
        Purpose: Produces final percentage suitability scores
        """
        final_scores = np.zeros((len(members_df), len(candidates_df)))
        
        for i, member_row in members_df.iterrows():
            for j, candidate_row in candidates_df.iterrows():
                # Base weighted score
                base_score = (
                    self.tfidf_weight * tfidf_similarity[i, j] +
                    self.fuzzy_weight * (fuzzy_similarity[i, j] - tfidf_similarity[i, j]) +
                    self.graph_weight * graph_similarity[i, j]
                )
                
                # Add bonuses
                exp_bonus = self.calculate_experience_bonus(
                    member_row['Years_of_Experience'],
                    candidate_row['Min_Experience']
                )
                
                avail_bonus = self.calculate_availability_bonus(member_row['Is_Available'])
                
                # Final score (capped at 1.0)
                final_scores[i, j] = min(base_score + exp_bonus + avail_bonus, 1.0)
        
        return final_scores
    
# Initialization :
def __init__(self, tfidf_weight=0.3, fuzzy_weight=0.3, graph_weight=0.4):
    self.tfidf_weight = tfidf_weight
    self.fuzzy_weight = fuzzy_weight
    self.graph_weight = graph_weight


# Calculate experience bonus:
def calculate_experience_bonus(self, member_experience, min_experience):
    if member_experience >= min_experience:
        excess_years = member_experience - min_experience
        return min(excess_years * 0.02, 0.1)  # Max 10% bonus
    return -0.05  # 5% penalty for insufficient experience

# Availability bonus:
def calculate_availability_bonus(self, is_available):
    return 0.05 if is_available else -0.1

# Final score calculation:
def calculate_final_scores(self, tfidf_similarity, fuzzy_similarity, graph_similarity, 
                          members_df, candidates_df):
    final_scores = np.zeros((len(members_df), len(candidates_df)))
    
    for i, member_row in members_df.iterrows():
        for j, candidate_row in candidates_df.iterrows():
            # Base weighted score
            base_score = (
                self.tfidf_weight * tfidf_similarity[i, j] +
                self.fuzzy_weight * (fuzzy_similarity[i, j] - tfidf_similarity[i, j]) +
                self.graph_weight * graph_similarity[i, j]
            )

            # Add bonuses
             # Add bonuses
            exp_bonus = self.calculate_experience_bonus(
                member_row['Years_of_Experience'],
                candidate_row['Min_Experience']
            )
            
            avail_bonus = self.calculate_availability_bonus(member_row['Is_Available'])
            
            # Final score (capped at 1.0)
            final_scores[i, j] = min(base_score + exp_bonus + avail_bonus, 1.0)

    return final_scores

# Prioritize exact keyword matching
exact_matcher = HybridScorer(
    tfidf_weight=0.6,
    fuzzy_weight=0.2,
    graph_weight=0.2
)

# Prioritize semantic relationships
semantic_matcher = HybridScorer(
    tfidf_weight=0.2,
    fuzzy_weight=0.2,
    graph_weight=0.6
)
