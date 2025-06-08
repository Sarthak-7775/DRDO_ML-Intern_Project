import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class OptimizedHybridScorer:
    """
    Enhanced hybrid scoring system that combines four algorithms:
    - Graph Vectorization (40%)
    - Fuzzy C-Means (25%) 
    - TF-IDF (20%)
    - Fuzzy Enhancement (15%)
    
    Features:
    - Decimal precision suitability scores
    - Top 5 member selection per candidate
    - Excel export with multiple sheets
    - Experience and availability bonuses
    """
    
    def __init__(self, graph_weight=0.40, fcm_weight=0.25, tfidf_weight=0.20, fuzzy_weight=0.15):
        """
        Initialize with optimized weights (must sum to 1.0)
        
        Parameters:
        - graph_weight: Weight for graph vectorization (default 40%)
        - fcm_weight: Weight for Fuzzy C-Means (default 25%)
        - tfidf_weight: Weight for TF-IDF similarity (default 20%)
        - fuzzy_weight: Weight for fuzzy enhancement (default 15%)
        """
        # Normalize weights to ensure they sum to 1.0
        total = graph_weight + fcm_weight + tfidf_weight + fuzzy_weight
        self.graph_weight = graph_weight / total
        self.fcm_weight = fcm_weight / total
        self.tfidf_weight = tfidf_weight / total
        self.fuzzy_weight = fuzzy_weight / total
        
        print(f"🎯 Optimized Hybrid Scorer Initialized")
        print(f"   Graph Vectorization: {self.graph_weight:.1%}")
        print(f"   Fuzzy C-Means: {self.fcm_weight:.1%}")
        print(f"   TF-IDF: {self.tfidf_weight:.1%}")
        print(f"   Fuzzy Enhancement: {self.fuzzy_weight:.1%}")
        
        # Store for tracking and reporting
        self.algorithm_stats = {
            'graph_vectorization': {'weight': self.graph_weight, 'contribution': 0},
            'fcm': {'weight': self.fcm_weight, 'contribution': 0},
            'tfidf': {'weight': self.tfidf_weight, 'contribution': 0},
            'fuzzy': {'weight': self.fuzzy_weight, 'contribution': 0}
        }
    
    def normalize_similarity_matrix(self, similarity_matrix):
        """
        Normalize similarity matrix to [0, 1] range using min-max normalization
        
        Parameters:
        - similarity_matrix: Input similarity matrix
        
        Returns:
        - Normalized matrix with values in [0, 1] range
        """
        if similarity_matrix.max() == similarity_matrix.min():
            return similarity_matrix  # All values are the same
        
        normalized = (similarity_matrix - similarity_matrix.min()) / \
                    (similarity_matrix.max() - similarity_matrix.min())
        return normalized.clip(0, 1)  # Ensure values are within [0, 1]
    
    def calculate_experience_bonus(self, member_experience, min_experience):
        """
        Calculate experience bonus/penalty with enhanced precision
        
        Parameters:
        - member_experience: Member's years of experience
        - min_experience: Minimum required experience
        
        Returns:
        - Float bonus/penalty value [-0.1, +0.15]
        """
        if member_experience >= min_experience:
            excess_years = member_experience - min_experience
            # Progressive bonus: 2% per year up to 15% maximum
            return min(excess_years * 0.02, 0.15)
        else:
            # Progressive penalty for insufficient experience
            deficit_years = min_experience - member_experience
            return max(-deficit_years * 0.025, -0.1)  # Max 10% penalty
    
    def calculate_availability_bonus(self, is_available):
        """
        Calculate availability bonus with enhanced precision
        
        Parameters:
        - is_available: Boolean indicating member availability
        
        Returns:
        - Float bonus/penalty value
        """
        return 0.08 if is_available else -0.12  # Enhanced availability impact
    
    def calculate_hybrid_scores(self, similarity_matrices, members_df, candidates_df):
        """
        Calculate final hybrid suitability scores with all algorithms
        
        Parameters:
        - similarity_matrices: Dict containing 'graph', 'fcm', 'tfidf', 'fuzzy' matrices
        - members_df: DataFrame with member information
        - candidates_df: DataFrame with candidate information
        
        Returns:
        - Numpy array of final scores (n_members, n_candidates) with decimal precision
        """
        n_members, n_candidates = len(members_df), len(candidates_df)
        final_scores = np.zeros((n_members, n_candidates))
        
        # Normalize all similarity matrices to [0, 1] range
        normalized_matrices = {}
        for algo_name, matrix in similarity_matrices.items():
            normalized_matrices[algo_name] = self.normalize_similarity_matrix(matrix)
            print(f"✓ Normalized {algo_name} matrix: range [{matrix.min():.3f}, {matrix.max():.3f}] "
                  f"-> [{normalized_matrices[algo_name].min():.3f}, {normalized_matrices[algo_name].max():.3f}]")
        
        # Calculate weighted base scores
        for i, member_row in members_df.iterrows():
            for j, candidate_row in candidates_df.iterrows():
                # Weighted combination of all algorithms
                base_score = (
                    self.graph_weight * normalized_matrices.get('graph', np.zeros((n_members, n_candidates)))[i, j] +
                    self.fcm_weight * normalized_matrices.get('fcm', np.zeros((n_members, n_candidates)))[i, j] +
                    self.tfidf_weight * normalized_matrices.get('tfidf', np.zeros((n_members, n_candidates)))[i, j] +
                    self.fuzzy_weight * normalized_matrices.get('fuzzy', np.zeros((n_members, n_candidates)))[i, j]
                )
                
                # Apply experience bonus/penalty
                exp_bonus = self.calculate_experience_bonus(
                    member_row.get('Years_of_Experience', 0),
                    candidate_row.get('Min_Experience', 0)
                )
                
                # Apply availability bonus/penalty
                avail_bonus = self.calculate_availability_bonus(
                    member_row.get('Is_Available', True) or 
                    member_row.get('Availability_Status', 'Available') == 'Available'
                )
                
                # Calculate final score with bonuses/penalties
                final_score = base_score + exp_bonus + avail_bonus
                
                # Ensure score is within [0, 1] range and round to 4 decimal places
                final_scores[i, j] = round(max(0.0, min(1.0, final_score)), 4)
        
        # Update algorithm contribution statistics
        for algo_name, matrix in normalized_matrices.items():
            weight_key = algo_name if algo_name in self.algorithm_stats else 'fcm'
            self.algorithm_stats[weight_key]['contribution'] = np.mean(matrix) * \
                                                             self.algorithm_stats[weight_key]['weight']
        
        print(f"📊 Final scores calculated: shape {final_scores.shape}")
        print(f"   Score range: [{final_scores.min():.4f}, {final_scores.max():.4f}]")
        print(f"   Average score: {final_scores.mean():.4f}")
        
        return final_scores
    
    def find_top_members_for_candidates(self, final_scores, members_df, candidates_df, top_k=5):
        """
        Find top K members for each candidate based on suitability scores
        
        Parameters:
        - final_scores: Matrix of final suitability scores
        - members_df: DataFrame with member information
        - candidates_df: DataFrame with candidate information
        - top_k: Number of top members to return per candidate
        
        Returns:
        - List of dictionaries containing candidate info and top members
        """
        results = []
        
        for j, candidate_row in candidates_df.iterrows():
            candidate_scores = final_scores[:, j]  # All member scores for this candidate
            
            # Get indices of top K members (using argpartition for efficiency)
            if len(candidate_scores) <= top_k:
                top_indices = np.argsort(candidate_scores)[::-1]  # All members, sorted descending
            else:
                # Use argpartition for efficient top-k selection
                partition_indices = np.argpartition(candidate_scores, -top_k)[-top_k:]
                top_indices = partition_indices[np.argsort(candidate_scores[partition_indices])[::-1]]
            
            # Build candidate result
            candidate_result = {
                'candidate_id': candidate_row.get('Candidate_ID', j),
                'candidate_name': candidate_row.get('Name', f'Candidate_{j}'),
                'department': candidate_row.get('Department_Applied', 'Unknown'),
                'candidate_skills': candidate_row.get('Skills', 'Unknown'),
                'candidate_experience': candidate_row.get('Years_Of_Work_Experience', 0),
                'top_members': []
            }
            
            # Add top members with their scores
            for rank, member_idx in enumerate(top_indices):
                member_row = members_df.iloc[member_idx]
                score = candidate_scores[member_idx]
                
                member_info = {
                    'rank': rank + 1,
                    'member_id': member_row.get('EmpID', member_idx),
                    'member_name': member_row.get('Name', f'Member_{member_idx}'),
                    'department': member_row.get('Department', 'Unknown'),
                    'designation': member_row.get('Designation', 'Unknown'),
                    'member_skills': member_row.get('Expertise_Areas', 'Unknown'),
                    'member_experience': member_row.get('Years_of_Experience', 0),
                    'availability': member_row.get('Availability_Status', 'Unknown'),
                    'city': member_row.get('City', 'Unknown'),
                    'email': member_row.get('Email', 'Unknown'),
                    'suitability_score': score
                }
                
                candidate_result['top_members'].append(member_info)
            
            results.append(candidate_result)
        
        print(f"🎯 Top {top_k} members found for {len(results)} candidates")
        return results
    
    def export_to_excel(self, matching_results, similarity_matrices, members_df, candidates_df, 
                       filename='optimized_hybrid_matching_results.xlsx'):
        """
        Export comprehensive results to Excel with multiple sheets
        
        Parameters:
        - matching_results: Results from find_top_members_for_candidates
        - similarity_matrices: Dictionary of similarity matrices
        - members_df, candidates_df: Original dataframes
        - filename: Output Excel filename
        """
        print(f"📊 Preparing comprehensive Excel export...")
        
        # Prepare detailed results data
        detailed_data = []
        summary_data = []
        
        for result in matching_results:
            candidate_base = {
                'Candidate_ID': result['candidate_id'],
                'Candidate_Name': result['candidate_name'],
                'Department_Applied': result['department'],
                'Candidate_Skills': result['candidate_skills'],
                'Candidate_Experience': result['candidate_experience']
            }
            
            # Summary: Best match for each candidate
            if result['top_members']:
                best_match = result['top_members'][0]
                summary_row = candidate_base.copy()
                summary_row.update({
                    'Best_Member_ID': best_match['member_id'],
                    'Best_Member_Name': best_match['member_name'],
                    'Best_Member_Department': best_match['department'],
                    'Best_Member_Skills': best_match['member_skills'],
                    'Best_Member_Experience': best_match['member_experience'],
                    'Best_Member_Availability': best_match['availability'],
                    'Best_Suitability_Score': best_match['suitability_score']
                })
                summary_data.append(summary_row)
            
            # Detailed: All top 5 matches
            for member in result['top_members']:
                detailed_row = candidate_base.copy()
                detailed_row.update({
                    'Rank': member['rank'],
                    'Member_ID': member['member_id'],
                    'Member_Name': member['member_name'],
                    'Member_Department': member['department'],
                    'Member_Designation': member['designation'],
                    'Member_Skills': member['member_skills'],
                    'Member_Experience': member['member_experience'],
                    'Member_Availability': member['availability'],
                    'Member_City': member['city'],
                    'Member_Email': member['email'],
                    'Suitability_Score': member['suitability_score']
                })
                detailed_data.append(detailed_row)
        
        # Create DataFrames
        detailed_df = pd.DataFrame(detailed_data)
        summary_df = pd.DataFrame(summary_data)
        
        # Algorithm performance statistics
        algo_stats_data = []
        algo_stats_data.append(['Algorithm', 'Weight (%)', 'Avg Contribution', 'Status'])
        for algo_name, stats in self.algorithm_stats.items():
            algo_stats_data.append([
                algo_name.replace('_', ' ').title(),
                f"{stats['weight']:.1%}",
                f"{stats['contribution']:.4f}",
                "Active"
            ])
        
        # System statistics
        system_stats_data = []
        system_stats_data.append(['Metric', 'Value'])
        system_stats_data.append(['Processing Timestamp', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
        system_stats_data.append(['Total Candidates', len(candidates_df)])
        system_stats_data.append(['Total Members', len(members_df)])
        system_stats_data.append(['Total Matches Generated', len(detailed_data)])
        system_stats_data.append(['Average Best Score', f"{np.mean([r['top_members'][0]['suitability_score'] for r in matching_results if r['top_members']]):.4f}"])
        system_stats_data.append(['Score Standard Deviation', f"{np.std([r['top_members'][0]['suitability_score'] for r in matching_results if r['top_members']]):.4f}"])
        
        # Algorithm matrix statistics
        matrix_stats_data = []
        matrix_stats_data.append(['Algorithm', 'Min Score', 'Max Score', 'Mean Score', 'Std Dev'])
        for algo_name, matrix in similarity_matrices.items():
            matrix_stats_data.append([
                algo_name.replace('_', ' ').title(),
                f"{matrix.min():.4f}",
                f"{matrix.max():.4f}",
                f"{matrix.mean():.4f}",
                f"{matrix.std():.4f}"
            ])
        
        algo_stats_df = pd.DataFrame(algo_stats_data[1:], columns=algo_stats_data[0])
        system_stats_df = pd.DataFrame(system_stats_data)
        matrix_stats_df = pd.DataFrame(matrix_stats_data[1:], columns=matrix_stats_data[0])
        
        # Export to Excel with proper error handling
        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Write all sheets
                summary_df.to_excel(writer, sheet_name='Executive_Summary', index=False)
                detailed_df.to_excel(writer, sheet_name='Detailed_Results', index=False)
                algo_stats_df.to_excel(writer, sheet_name='Algorithm_Performance', index=False)
                system_stats_df.to_excel(writer, sheet_name='System_Statistics', index=False, header=False)
                matrix_stats_df.to_excel(writer, sheet_name='Similarity_Analysis', index=False)
                
                # Auto-adjust column widths
                for sheet_name in writer.sheets:
                    worksheet = writer.sheets[sheet_name]
                    for column in worksheet.columns:
                        max_length = 0
                        column_letter = column[0].column_letter
                        for cell in column:
                            try:
                                if cell.value and len(str(cell.value)) > max_length:
                                    max_length = len(str(cell.value))
                            except:
                                pass
                        adjusted_width = min(max_length + 2, 50)
                        worksheet.column_dimensions[column_letter].width = adjusted_width
            
            print(f"✅ Excel file successfully created: '{filename}'")
            print(f"📋 Sheets created:")
            print(f"   • Executive_Summary: Best match per candidate ({len(summary_data)} records)")
            print(f"   • Detailed_Results: Top 5 matches per candidate ({len(detailed_data)} records)")
            print(f"   • Algorithm_Performance: Weight distribution and contributions")
            print(f"   • System_Statistics: Processing metrics and performance")
            print(f"   • Similarity_Analysis: Individual algorithm statistics")
            
            return True
            
        except Exception as e:
            print(f"❌ Excel export failed: {e}")
            # Fallback: save as CSV
            detailed_df.to_csv(filename.replace('.xlsx', '_detailed.csv'), index=False)
            summary_df.to_csv(filename.replace('.xlsx', '_summary.csv'), index=False)
            print(f"💾 Fallback: Results saved as CSV files")
            return False
    
    def generate_performance_report(self, matching_results, final_scores):
        """
        Generate a comprehensive performance report
        
        Parameters:
        - matching_results: Results from matching process
        - final_scores: Matrix of final scores
        
        Returns:
        - Dictionary with performance metrics
        """
        best_scores = [result['top_members'][0]['suitability_score'] 
                      for result in matching_results if result['top_members']]
        
        all_scores = final_scores.flatten()
        high_quality_matches = np.sum(all_scores > 0.7)
        medium_quality_matches = np.sum((all_scores >= 0.4) & (all_scores <= 0.7))
        low_quality_matches = np.sum(all_scores < 0.4)
        
        report = {
            'total_candidates': len(matching_results),
            'avg_best_score': np.mean(best_scores) if best_scores else 0,
            'max_score': np.max(all_scores),
            'min_score': np.min(all_scores),
            'score_std': np.std(all_scores),
            'high_quality_matches': high_quality_matches,
            'medium_quality_matches': medium_quality_matches,
            'low_quality_matches': low_quality_matches,
            'algorithm_weights': {
                'graph_vectorization': self.graph_weight,
                'fcm': self.fcm_weight,
                'tfidf': self.tfidf_weight,
                'fuzzy': self.fuzzy_weight
            }
        }
        
        print("\n" + "="*60)
        print("📊 OPTIMIZED HYBRID SCORING PERFORMANCE REPORT")
        print("="*60)
        print(f"✅ Total Candidates Processed: {report['total_candidates']}")
        print(f"📈 Average Best Match Score: {report['avg_best_score']:.4f}")
        print(f"🎯 Score Range: [{report['min_score']:.4f}, {report['max_score']:.4f}]")
        print(f"📊 Score Standard Deviation: {report['score_std']:.4f}")
        print(f"\n🏆 Match Quality Distribution:")
        print(f"   • High Quality (>0.7): {report['high_quality_matches']} matches")
        print(f"   • Medium Quality (0.4-0.7): {report['medium_quality_matches']} matches")
        print(f"   • Low Quality (<0.4): {report['low_quality_matches']} matches")
        print(f"\n⚖️ Algorithm Weight Distribution:")
        for algo, weight in report['algorithm_weights'].items():
            print(f"   • {algo.replace('_', ' ').title()}: {weight:.1%}")
        
        return report


# Example usage and testing function
def run_optimized_hybrid_matching():
    """
    Example function demonstrating the complete optimized hybrid matching pipeline
    """
    print("🚀 Starting Optimized Hybrid Matching System...")
    
    # Initialize the optimized scorer with graph vectorization at 40%
    scorer = OptimizedHybridScorer(
        graph_weight=0.40,    # 40% as requested
        fcm_weight=0.25,      # 25% for multi-criteria evaluation
        tfidf_weight=0.20,    # 20% for keyword matching
        fuzzy_weight=0.15     # 15% for fuzzy enhancement
    )
    
    # Note: In actual implementation, you would load your similarity matrices here
    # Example structure for similarity_matrices:
    # similarity_matrices = {
    #     'graph': graph_similarity_matrix,      # From graph_vectorization.py
    #     'fcm': fcm_similarity_matrix,          # From fuzzy_cmeans.py
    #     'tfidf': tfidf_similarity_matrix,      # From tf_idf.py
    #     'fuzzy': fuzzy_similarity_matrix       # From fuzzy_enhancement.py
    # }
    
    print("✅ Optimized Hybrid Scorer ready for deployment!")
    print("📋 Next steps:")
    print("   1. Load similarity matrices from your algorithms")
    print("   2. Call scorer.calculate_hybrid_scores(similarity_matrices, members_df, candidates_df)")
    print("   3. Call scorer.find_top_members_for_candidates(final_scores, members_df, candidates_df)")
    print("   4. Call scorer.export_to_excel(results, similarity_matrices, members_df, candidates_df)")
    
    return scorer


if __name__ == "__main__":
    # Demonstrate the optimized hybrid scoring system
    scorer = run_optimized_hybrid_matching()