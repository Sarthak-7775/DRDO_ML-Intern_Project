import os
import numpy as np
import pandas as pd
from datetime import datetime
from tf_idf import TFIDFMatcher
from fuzzy_enhancement import get_or_compute_fuzzy_matrix, FuzzyMatcher
from backend.services.skill_dicts import synonym_dict, skill_weights

import warnings
warnings.filterwarnings('ignore')

# --- Hybrid Scorer and Graph Similarity Store from your working code ---

class OptimizedHybridScorer:
    def __init__(self, graph_weight=0.40, fcm_weight=0.25, tfidf_weight=0.20, fuzzy_weight=0.15):
        total = graph_weight + fcm_weight + tfidf_weight + fuzzy_weight
        self.weights = {
            'graph': graph_weight / total,
            'fcm': fcm_weight / total,
            'tfidf': tfidf_weight / total,
            'fuzzy': fuzzy_weight / total
        }
    def calculate_experience_bonus(self, member_experience, min_experience):
        if member_experience >= min_experience:
            excess_years = member_experience - min_experience
            return min(excess_years * 0.02, 0.15)
        else:
            deficit = min_experience - member_experience
            return max(-deficit * 0.025, -0.10)
    def calculate_availability_bonus(self, is_available):
        return 0.08 if is_available else -0.12
    def normalize_matrix(self, matrix):
        if matrix.max() > matrix.min():
            return (matrix - matrix.min()) / (matrix.max() - matrix.min())
        return matrix
    def calculate_final_scores(self, tfidf_similarity, fuzzy_similarity, graph_similarity, fcm_similarity, members_df, candidates_df):
        n_members, n_candidates = len(members_df), len(candidates_df)
        final_scores = np.zeros((n_members, n_candidates))
        tfidf_norm = self.normalize_matrix(tfidf_similarity)
        fuzzy_norm = self.normalize_matrix(fuzzy_similarity)
        graph_norm = self.normalize_matrix(graph_similarity)
        fcm_norm = self.normalize_matrix(fcm_similarity)
        for i, member_row in members_df.iterrows():
            for j, candidate_row in candidates_df.iterrows():
                base_score = (
                    self.weights['graph'] * graph_norm[i, j] +
                    self.weights['fcm'] * fcm_norm[i, j] +
                    self.weights['tfidf'] * tfidf_norm[i, j] +
                    self.weights['fuzzy'] * fuzzy_norm[i, j]
                )
                exp_bonus = self.calculate_experience_bonus(
                    member_row.get('Years_of_Experience', 0),
                    candidate_row.get('Years_Of_Work_Experience', 0)
                )
                is_available = str(member_row.get('Availability_Status', '')).lower() == 'available'
                avail_bonus = self.calculate_availability_bonus(is_available)
                final_score = base_score + exp_bonus + avail_bonus
                final_scores[i, j] = round(max(0.0, min(1.0, final_score)), 4)
        return final_scores

class GraphSimilarityStore:
    @staticmethod
    def save_graph_similarity(matrix, filename="data/similarity/graph_similarity_matrix.csv"):
        """Save graph similarity matrix to CSV without headers/index"""
        pd.DataFrame(matrix).to_csv(filename, index=False, header=False)
        print(f"✅ Graph similarity matrix saved to {filename}")

    @staticmethod
    def load_graph_similarity(filename="data/similarity/graph_similarity_matrix.csv"):
        """Load graph similarity matrix from CSV without headers"""
        try:
            matrix = pd.read_csv(filename, header=None).astype(float).values
            print(f"✅ Graph similarity matrix loaded from {filename}")
            return matrix, None
        except FileNotFoundError:
            print(f"⚠️ Graph similarity file not found: {filename}")
            return None, None
        except ValueError as e:
            print(f"❌ Error loading graph similarity matrix: {e}")
            return None, None

    @staticmethod
    def compute_graph_similarity_jaccard(members_df, candidates_df):
        import networkx as nx
        G = nx.Graph()
        all_skill_sets = []
        for skills in members_df['Refined_Description']:
            skill_set = [skill.strip().lower() for skill in str(skills).split() if skill.strip()]
            all_skill_sets.append(skill_set)
        for skills in candidates_df['Refined_Profile_Tokens']:
            skill_set = [skill.strip().lower() for skill in str(skills).split() if skill.strip()]
            all_skill_sets.append(skill_set)
        all_skills = set()
        for skill_set in all_skill_sets:
            all_skills.update(skill_set)
        for skill in all_skills:
            G.add_node(skill)
        for skill_set in all_skill_sets:
            for i, skill1 in enumerate(skill_set):
                for j, skill2 in enumerate(skill_set):
                    if i != j:
                        if G.has_edge(skill1, skill2):
                            G[skill1][skill2]['weight'] += 1
                        else:
                            G.add_edge(skill1, skill2, weight=1)
        n_members = len(members_df)
        n_candidates = len(candidates_df)
        similarity_matrix = np.zeros((n_members, n_candidates))
        for i, member_row in members_df.iterrows():
            member_skills = set([skill.strip().lower() for skill in str(member_row['Refined_Description']).split() if skill.strip()])
            for j, candidate_row in candidates_df.iterrows():
                candidate_skills = set([skill.strip().lower() for skill in str(candidate_row['Refined_Profile_Tokens']).split() if skill.strip()])
                if member_skills or candidate_skills:
                    jaccard_sim = len(member_skills & candidate_skills) / len(member_skills | candidate_skills)
                else:
                    jaccard_sim = 0
                neighborhood_sim = 0
                if member_skills and candidate_skills:
                    member_neighbors = set()
                    candidate_neighbors = set()
                    for skill in member_skills:
                        if skill in G:
                            member_neighbors.update(G.neighbors(skill))
                    for skill in candidate_skills:
                        if skill in G:
                            candidate_neighbors.update(G.neighbors(skill))
                    if member_neighbors or candidate_neighbors:
                        neighborhood_sim = len(member_neighbors & candidate_neighbors) / len(member_neighbors | candidate_neighbors)
                combined_sim = 0.6 * jaccard_sim + 0.4 * neighborhood_sim
                similarity_matrix[i, j] = combined_sim
        return similarity_matrix

class FuzzyCMeansProcessor:
    @staticmethod
    def calculate_fcm_similarity(members_df, candidates_df):
        n_members = len(members_df)
        n_candidates = len(candidates_df)
        fcm_matrix = np.zeros((n_members, n_candidates))
        for i, member_row in members_df.iterrows():
            for j, candidate_row in candidates_df.iterrows():
                score = 0.0
                member_dept = str(member_row.get('Department', '')).lower()
                candidate_dept = str(candidate_row.get('Department_Applied', '')).lower()
                if member_dept == candidate_dept:
                    dept_score = 1.0
                elif any(word in member_dept for word in candidate_dept.split()):
                    dept_score = 0.7
                else:
                    dept_score = 0.2
                score += 0.30 * dept_score
                member_skills = set([s.strip().lower() for s in str(member_row.get('Expertise_Areas', '')).split(',') if s.strip()])
                candidate_skills = set([s.strip().lower() for s in str(candidate_row.get('Skills', '')).split(',') if s.strip()])
                if member_skills or candidate_skills:
                    skills_score = len(member_skills & candidate_skills) / len(member_skills | candidate_skills)
                else:
                    skills_score = 0
                score += 0.35 * skills_score
                member_exp = member_row.get('Years_of_Experience', 0)
                candidate_exp = candidate_row.get('Years_Of_Work_Experience', 0)
                exp_diff = abs(member_exp - candidate_exp)
                exp_score = max(0, 1 - exp_diff / 25)
                score += 0.15 * exp_score
                is_available = str(member_row.get('Availability_Status', '')).lower() == 'available'
                avail_score = 1.0 if is_available else 0.3
                score += 0.10 * avail_score
                member_qual = str(member_row.get('Highest_Qualification', '')).lower()
                candidate_qual = str(candidate_row.get('Highgest_Education_Qualification', '')).lower()
                if member_qual == candidate_qual:
                    qual_score = 1.0
                elif any(q in member_qual for q in ['phd', 'mtech', 'msc', 'master']):
                    qual_score = 0.8
                else:
                    qual_score = 0.5
                score += 0.10 * qual_score
                fcm_matrix[i, j] = round(score, 4)
        return fcm_matrix

class CompleteMatchingSystem:
    def __init__(self):
        self.tfidf_matcher = TFIDFMatcher()
        self.hybrid_scorer = OptimizedHybridScorer()
        self.graph_store = GraphSimilarityStore()
        self.fcm_processor = FuzzyCMeansProcessor()
        self.members_df = None
        self.candidates_df = None
        self.results_df = None
    def load_data(self, members_file='data/processed/member_dataset_refined.csv', candidates_file='data/processed/candidate_dataset_refined.csv'):
        self.members_df = pd.read_csv(members_file)
        self.candidates_df = pd.read_csv(candidates_file)
        self.members_df['Refined_Description'] = self.members_df['Expertise_Areas'].fillna('').apply(self._preprocess_skills)
        self.candidates_df['Refined_Profile_Tokens'] = self.candidates_df['Skills'].fillna('').apply(self._preprocess_skills)
        print(f"✅ Data loaded: {len(self.members_df)} members, {len(self.candidates_df)} candidates")
    def _preprocess_skills(self, text):
        if pd.isna(text) or text == '': return ""
        cleaned = str(text).lower().replace(',', ' ').replace('/', ' ').replace('-', ' ')
        return ' '.join(cleaned.split())
    def compute_all_similarities(self, force_recompute=False):
        print("\n🔄 Computing similarity matrices...")
        member_vectors, candidate_vectors = self.tfidf_matcher.fit_transform(
            self.members_df['Refined_Description'],
            self.candidates_df['Refined_Profile_Tokens']
        )
        tfidf_similarity = self.tfidf_matcher.calculate_similarity(member_vectors, candidate_vectors)
        fuzzy_similarity = get_or_compute_fuzzy_matrix(
            self.members_df, self.candidates_df, 
            skill_weights=skill_weights, 
            force_recompute=force_recompute
        )
        graph_similarity = None
        graph_file = "data/similarity/graph_similarity_matrix.csv"  # Use CSV, not PKL
        if not force_recompute and os.path.exists(graph_file):
            graph_similarity = self.graph_store.load_graph_similarity(graph_file)
            # --- Fix: Unpack tuple if needed ---
            if isinstance(graph_similarity, tuple):
                graph_similarity = graph_similarity[0]
        if graph_similarity is None:
            graph_similarity = self.graph_store.compute_graph_similarity_jaccard(
                self.members_df, self.candidates_df
            )
            self.graph_store.save_graph_similarity(graph_similarity, graph_file)
        fcm_similarity = self.fcm_processor.calculate_fcm_similarity(self.members_df, self.candidates_df)
        return tfidf_similarity, fuzzy_similarity, graph_similarity, fcm_similarity
    def calculate_suitability_scores(self, force_recompute=False):
        from tqdm import tqdm
        tfidf_sim, fuzzy_sim, graph_sim, fcm_sim = self.compute_all_similarities(force_recompute)
        final_scores = self.hybrid_scorer.calculate_final_scores(
            tfidf_sim, fuzzy_sim, graph_sim, fcm_sim,
            self.members_df, self.candidates_df
        )
        results = []
        n_members = len(self.members_df)
        n_candidates = len(self.candidates_df)
        total = n_members * n_candidates
        with tqdm(total=total, desc="Scoring", unit="pair", bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]') as pbar:
            for i, member_row in self.members_df.iterrows():
                for j, candidate_row in self.candidates_df.iterrows():
                    suitability_score = final_scores[i, j]
                    suitability_percentage = round(suitability_score * 100, 2)
                    results.append({
                        'Candidate_ID': candidate_row.get('Candidate_ID', f'C{j+1}'),
                        'Candidate_Name': candidate_row.get('Name', f'Candidate_{j+1}'),
                        'Position_Applied': candidate_row.get('Job_Level_Applied', 'Unknown'),
                        'Candidate_Department': candidate_row.get('Department_Applied', 'Unknown'),
                        'Candidate_Skills': candidate_row.get('Skills', ''),
                        'Candidate_Experience': candidate_row.get('Years_Of_Work_Experience', 0),
                        'Member_ID': member_row.get('EmpID', f'M{i+1}'),
                        'Member_Name': member_row.get('Name', f'Member_{i+1}'),
                        'Member_Department': member_row.get('Department', 'Unknown'),
                        'Member_Designation': member_row.get('Designation', 'Unknown'),
                        'Member_Expertise': member_row.get('Expertise_Areas', ''),
                        'Member_Experience': member_row.get('Years_of_Experience', 0),
                        'Member_Availability': member_row.get('Availability_Status', 'Unknown'),
                        'Member_City': member_row.get('City', 'Unknown'),
                        'Member_Email': member_row.get('Email', ''),
                        'Suitability_Score': suitability_score,
                        'Suitability_Percentage': suitability_percentage
                    })
                    pbar.update(1)
        self.results_df = pd.DataFrame(results)
        print(f"✅ Generated {len(self.results_df)} candidate-member combinations")
        return self.results_df

    def export_to_excel(self, filename='data/results/final_result.xlsx'):
        if self.results_df is None:
            print("❌ No results to export. Run calculate_suitability_scores() first.")
            return False
        top_matches_df = self.get_top_5_members_per_candidate()
        with pd.ExcelWriter(filename, engine='openpyxl') as writer:
            top_matches_df.to_excel(writer, sheet_name='Top_5_Matches', index=False)
            self.results_df.to_excel(writer, sheet_name='All_Results', index=False)
        print(f"✅ Excel export completed: {filename}")
        return True

    def export_to_csv(self, filename='data/results/final_result.csv'):
        if self.results_df is None:
            print("❌ No results to export. Run calculate_suitability_scores() first.")
            return False
        # Export both top 5 matches and all results to separate CSVs, similar to Excel export
        top_matches_df = self.get_top_5_members_per_candidate()
        base, ext = os.path.splitext(filename)
        top5_filename = f"{base}_top5{ext}"
        allres_filename = f"{base}_all{ext}"
        top_matches_df.to_csv(top5_filename, index=False)
        self.results_df.to_csv(allres_filename, index=False)
        print(f"✅ CSV export completed: {top5_filename} (top 5 matches), {allres_filename} (all results)")
        return True
    
    def get_top_5_members_per_candidate(self):
        if self.results_df is None:
            print("❌ No results available. Run calculate_suitability_scores() first.")
            return None
        top_matches = []
        candidates = self.results_df['Candidate_ID'].unique()
        for candidate_id in candidates:
            candidate_results = self.results_df[self.results_df['Candidate_ID'] == candidate_id]
            top_5 = candidate_results.nlargest(5, 'Suitability_Score')
            for rank, (_, row) in enumerate(top_5.iterrows(), 1):
                match_record = row.to_dict()
                match_record['Rank'] = rank
                top_matches.append(match_record)
        top_matches_df = pd.DataFrame(top_matches)
        print(f"✅ Found top 5 matches for {len(candidates)} candidates")
        return top_matches_df
    

def main():
    system = CompleteMatchingSystem()
    system.load_data()
    system.calculate_suitability_scores(force_recompute=True)    
    system.export_to_csv('data/results/final_result.csv')

if __name__ == "__main__":
    main()
