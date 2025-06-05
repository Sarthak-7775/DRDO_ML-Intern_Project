from data import members_df, candidates_df
from tf_idf import TFIDFMatcher
from fuzzywuzzy import fuzz, process
import numpy as np

class FuzzyMatcher:
    """
    Fuzzy string matching for handling skill name variations
    
    Purpose: Catches similar skills with different names (e.g., "ML" vs "Machine Learning")
    """
    
    def __init__(self, threshold=70):
        """
        Initialize fuzzy matcher
        
        Parameters:
        - threshold: Minimum similarity score (0-100) to consider a match
        """
        self.threshold = threshold
    
    def calculate_fuzzy_score(self, member_skills, candidate_skills):
        """
        Calculate fuzzy matching score between two skill strings
        
        Purpose: Finds partial matches and skill variations
        """
        # Split skills into lists
        member_list = [skill.strip() for skill in member_skills.split()]
        candidate_list = [skill.strip() for skill in candidate_skills.split()]
        
        total_score = 0
        matches = 0
        
        for candidate_skill in candidate_list:
            # Find best match for each candidate skill
            best_match = process.extractOne(candidate_skill, member_list)
            
            if best_match and best_match[1] >= self.threshold:
                total_score += best_match[1] / 100
                matches += 1
        
        # Return average match score
        return total_score / len(candidate_list) if candidate_list else 0
    
    def enhance_similarity_matrix(self, base_similarity, members_df, candidates_df):
        """
        Enhance TF-IDF similarity with fuzzy matching bonuses
        
        Purpose: Adds fuzzy bonuses to improve overall matching accuracy
        """
        enhanced_matrix = base_similarity.copy()
        
        for i, member_row in members_df.iterrows():
            for j, candidate_row in candidates_df.iterrows():
                fuzzy_score = self.calculate_fuzzy_score(
                    member_row['Refined_Description'],
                    candidate_row['Refined_Profile_Tokens']
                )
                
                # Add fuzzy bonus (up to 30% improvement)
                fuzzy_bonus = fuzzy_score * 0.3
                enhanced_matrix[i, j] = min(base_similarity[i, j] + fuzzy_bonus, 1.0)
        
        return enhanced_matrix
    



# Different fuzzy algorithms for skill matching
skill1 = "Machine Learning"
skill2 = "ML"

print(f"Ratio: {fuzz.ratio(skill1, skill2)}")  # Basic character matching
print(f"Partial Ratio: {fuzz.partial_ratio(skill1, skill2)}")  # Substring matching
print(f"Token Set Ratio: {fuzz.token_set_ratio(skill1, skill2)}")  # Set-based comparison

# Example Usage in context:# Initialize fuzzy matcher
fuzzy_matcher = FuzzyMatcher(threshold=75)

# Calculate fuzzy score between two skill sets
member_skills = "machine learning python data science"
candidate_skills = "ML Python statistics"

fuzzy_score = fuzzy_matcher.calculate_fuzzy_score(member_skills, candidate_skills)
print(f"Fuzzy similarity: {fuzzy_score:.2f}")

# Enhance TF-IDF matrix with fuzzy bonuses
# enhanced_similarity = fuzzy_matcher.enhance_similarity_matrix(
#     tfidf_similarity, 
#     members_df, 
#     candidates_df
# )



