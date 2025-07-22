import numpy as np
import pandas as pd
from datetime import datetime
import os
import warnings
from tqdm import tqdm

warnings.filterwarnings('ignore')

# Import all required algorithm components
from hybrid_scoring import OptimizedHybridScorer
from tf_idf import TFIDFMatcher
from fuzzy_enhancement import FuzzyMatcher, get_or_compute_fuzzy_matrix
from fuzzy_cmeans import FuzzyCandidateMemberMatcher
from graph_vectorization import GraphVectorizer
from backend.services.data import members_df, candidates_df
from backend.services.skill_dicts import synonym_dict, skill_weights

def generate_similarity_matrices():
    """
    Generate all required similarity matrices from the component algorithms
    
    Returns:
    - Dictionary of similarity matrices for each algorithm
    """
    print("\n" + "="*80)
    print("🔄 GENERATING SIMILARITY MATRICES")
    print("="*80)
    
    similarity_matrices = {}
    
    # 1. TF-IDF Similarity
    print("\n📊 Computing TF-IDF similarity matrix...")
    tfidf_matcher = TFIDFMatcher()
    member_vectors, candidate_vectors = tfidf_matcher.fit_transform(
        members_df['Refined_Description'],
        candidates_df['Refined_Profile_Tokens']
    )
    similarity_matrices['tfidf'] = tfidf_matcher.calculate_similarity(member_vectors, candidate_vectors)
    print(f"✓ TF-IDF matrix shape: {similarity_matrices['tfidf'].shape}")
    print(f"✓ TF-IDF score range: [{similarity_matrices['tfidf'].min():.4f}, {similarity_matrices['tfidf'].max():.4f}]")
    
    # 2. Fuzzy Similarity
    print("\n📊 Computing Fuzzy similarity matrix...")
    fuzzy_matcher = FuzzyMatcher(threshold=75, synonym_dict=synonym_dict)
    similarity_matrices['fuzzy'] = get_or_compute_fuzzy_matrix(
        members_df, 
        candidates_df, 
        skill_weights=skill_weights
    )
    print(f"✓ Fuzzy matrix shape: {similarity_matrices['fuzzy'].shape}")
    print(f"✓ Fuzzy score range: [{similarity_matrices['fuzzy'].min():.4f}, {similarity_matrices['fuzzy'].max():.4f}]")
    
    # 3. Graph Vectorization (Alternative implementation that works without Node2Vec dependency)
    print("\n📊 Computing Graph-based similarity matrix...")
    
    # Alternative implementation without Node2Vec dependency
    def jaccard_similarity(set1, set2):
        """Calculate Jaccard similarity between two sets"""
        if not set1 or not set2:
            return 0.0
        intersection = len(set1.intersection(set2))
        union = len(set1.union(set2))
        return intersection / union if union > 0 else 0.0
    
    graph_vectorizer = GraphVectorizer()
    graph_vectorizer.build_skill_graph(members_df, candidates_df)
    
    # Use graph structure to compute similarity rather than embeddings
    graph_similarity = np.zeros((len(members_df), len(candidates_df)))
    total = len(members_df) * len(candidates_df)
    print(f"Computing graph-based similarity ({len(members_df)} members x {len(candidates_df)} candidates)...")
    with tqdm(total=total, desc="GraphSim", ncols=80) as pbar:
        for i, member_row in members_df.iterrows():
            member_skills = set([s.strip().lower() for s in member_row['Refined_Description'].split() if s.strip()])
            
            # Get connected skills from graph to enhance member skills
            member_connected_skills = set(member_skills)
            for skill in member_skills:
                if skill in graph_vectorizer.graph:
                    for neighbor in graph_vectorizer.graph.neighbors(skill):
                        member_connected_skills.add(neighbor.lower())
            
            for j, candidate_row in candidates_df.iterrows():
                candidate_skills = set([s.strip().lower() for s in candidate_row['Refined_Profile_Tokens'].split() if s.strip()])
                
                # Get connected skills from graph to enhance candidate skills
                candidate_connected_skills = set(candidate_skills)
                for skill in candidate_skills:
                    if skill in graph_vectorizer.graph:
                        for neighbor in graph_vectorizer.graph.neighbors(skill):
                            candidate_connected_skills.add(neighbor.lower())
                
                # Calculate Jaccard similarity between enhanced skill sets
                graph_similarity[i, j] = jaccard_similarity(member_connected_skills, candidate_connected_skills)
                pbar.update(1)
    
    similarity_matrices['graph'] = graph_similarity
    print(f"✓ Graph matrix shape: {similarity_matrices['graph'].shape}")
    print(f"✓ Graph score range: [{similarity_matrices['graph'].min():.4f}, {similarity_matrices['graph'].max():.4f}]")
    
    # 4. Fuzzy C-Means
    print("\n📊 Computing Fuzzy C-Means similarity matrix...")
    
    # Simplified FCM implementation for standalone matrix computation
    fcm_similarity = np.zeros((len(members_df), len(candidates_df)))
    for i, member_row in members_df.iterrows():
        for j, candidate_row in candidates_df.iterrows():
            # Compute multi-criteria FCM score directly (simplified version)
            
            # Department compatibility (30% weight)
            if member_row.get('Department', '') == candidate_row.get('Department_Applied', ''):
                dept_score = 1.0
            elif any(word in str(member_row.get('Department', '')).lower() 
                    for word in str(candidate_row.get('Department_Applied', '')).lower().split()):
                dept_score = 0.7
            else:
                dept_score = 0.2
            
            # Skills similarity (35% weight)
            member_skills = set(str(member_row.get('Expertise_Areas', '')).lower().split(','))
            candidate_skills = set(str(candidate_row.get('Skills', '')).lower().split(','))
            common_skills = member_skills.intersection(candidate_skills)
            all_skills = member_skills.union(candidate_skills)
            skills_score = len(common_skills) / len(all_skills) if all_skills else 0
            
            # Experience compatibility (15% weight)
            member_exp = member_row.get('Years_of_Experience', 0)
            candidate_exp = candidate_row.get('Years_Of_Work_Experience', 0)
            exp_diff = abs(member_exp - candidate_exp)
            exp_score = max(0, 1 - exp_diff / 20)  # Normalize by 20 years
            
            # Member availability (10% weight)
            is_available = member_row.get('Availability_Status', '') == 'Available'
            avail_score = 1.0 if is_available else 0.3
            
            # Qualification compatibility (10% weight)
            qual_score = 0.8  # Default medium-high match
            
            # Weighted combination
            fcm_score = (
                0.30 * dept_score +
                0.35 * skills_score +
                0.15 * exp_score +
                0.10 * avail_score +
                0.10 * qual_score
            )
            
            fcm_similarity[i, j] = fcm_score
    
    similarity_matrices['fcm'] = fcm_similarity
    print(f"✓ Fuzzy C-Means matrix shape: {similarity_matrices['fcm'].shape}")
    print(f"✓ Fuzzy C-Means score range: [{similarity_matrices['fcm'].min():.4f}, {similarity_matrices['fcm'].max():.4f}]")
    
    print("\n✅ All similarity matrices generated successfully!")
    return similarity_matrices

def run_optimized_hybrid_matching():
    """
    Execute the complete optimized hybrid matching pipeline
    """
    print("\n" + "="*80)
    print("🚀 OPTIMIZED HYBRID MATCHING SYSTEM")
    print("="*80)
    print("📋 Graph Weight: 40% | Remaining weights distributed optimally")
    print(f"📊 Processing {len(candidates_df)} candidates and {len(members_df)} members")
    
    start_time = datetime.now()
    
    # 1. Generate all similarity matrices
    similarity_matrices = generate_similarity_matrices()
    
    # 2. Initialize the optimized hybrid scorer with graph vectorization at 40%
    scorer = OptimizedHybridScorer(
        graph_weight=0.40,    # 40% as requested
        fcm_weight=0.25,      # 25% for multi-criteria evaluation
        tfidf_weight=0.20,    # 20% for keyword matching
        fuzzy_weight=0.15     # 15% for fuzzy enhancement
    )
    
    # 3. Calculate hybrid scores
    print("\n📊 Calculating optimized hybrid suitability scores...")
    final_scores = scorer.calculate_hybrid_scores(similarity_matrices, members_df, candidates_df)
    
    # 4. Find top 5 members for each candidate
    print("\n🔍 Finding top 5 members for each candidate...")
    matching_results = scorer.find_top_members_for_candidates(
        final_scores, 
        members_df, 
        candidates_df,
        top_k=5
    )
    
    # 5. Export results to Excel
    print("\n💾 Exporting results to Excel...")
    excel_filename = f"data/results/optimized_matching_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
    export_success = scorer.export_to_excel(
        matching_results,
        similarity_matrices,
        members_df,
        candidates_df,
        filename=excel_filename
    )
    
    # 6. Generate performance report
    performance_report = scorer.generate_performance_report(matching_results, final_scores)
    
    end_time = datetime.now()
    processing_time = (end_time - start_time).total_seconds()
    
    print("\n" + "="*80)
    print(f"✅ PROCESSING COMPLETE")
    print("="*80)
    print(f"⏱️  Total processing time: {processing_time:.2f} seconds")
    print(f"📊 Processed {len(candidates_df)} candidates × {len(members_df)} members "
          f"= {len(candidates_df) * len(members_df)} potential matches")
    print(f"📈 Top 5 members identified for each candidate")
    
    if export_success:
        print(f"📁 Results exported to: {excel_filename}")
    
    print("\n🎯 SYSTEM HIGHLIGHTS:")
    print(f"   • Graph Vectorization weight: 40%")
    print(f"   • Average suitability score: {final_scores.mean():.4f}")
    print(f"   • Highest match score: {final_scores.max():.4f}")
    print(f"   • Number of high quality matches (>0.7): {performance_report['high_quality_matches']}")
    print(f"   • Number of medium quality matches (0.4-0.7): {performance_report['medium_quality_matches']}")
    
    return {
        'scorer': scorer,
        'final_scores': final_scores,
        'matching_results': matching_results,
        'performance_report': performance_report,
        'processing_time': processing_time,
        'excel_filename': excel_filename if export_success else None
    }

if __name__ == "__main__":
    # Execute the complete pipeline
    results = run_optimized_hybrid_matching()