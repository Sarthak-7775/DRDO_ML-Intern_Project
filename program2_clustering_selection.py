# Advanced Clustering-Based Candidate Selection System
# Implements skill-based clustering with fuzzy C-means and integrates with Program 1

import os
import sys
import pandas as pd
import numpy as np
import pickle
import json
from datetime import datetime
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# Scientific computing imports
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

# Fuzzy clustering
try:
    import skfuzzy as fuzz
    FUZZY_AVAILABLE = True
except ImportError:
    print("⚠️  skfuzzy not available. Install with: pip install scikit-fuzzy")
    FUZZY_AVAILABLE = False

# Import existing systems
try:
    from complete_matching_system import CompleteMatchingSystem
    from program1_direct_selection import CandidateMergingSystem
except ImportError as e:
    print(f"❌ Error importing existing systems: {e}")
    print("Please ensure complete_matching_system.py and program1_direct_selection.py are available")
    sys.exit(1)


class AdvancedClusteringCache:
    """Caching system for computationally expensive operations."""
    
    def __init__(self, cache_dir='clustering_cache'):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        self.cache_index_file = os.path.join(cache_dir, 'cache_index.json')
        self.cache_index = self._load_cache_index()
    
    def _load_cache_index(self):
        """Load cache index from file."""
        if os.path.exists(self.cache_index_file):
            try:
                with open(self.cache_index_file, 'r') as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save_cache_index(self):
        """Save cache index to file."""
        with open(self.cache_index_file, 'w') as f:
            json.dump(self.cache_index, f, indent=2)
    
    def _generate_cache_key(self, data_hash, operation, params):
        """Generate unique cache key."""
        return f"{operation}_{data_hash}_{hash(str(sorted(params.items())))}"
    
    def _get_data_hash(self, df):
        """Generate hash for dataframe to detect changes."""
        return str(hash(str(df.shape) + str(df.columns.tolist()) + str(df.iloc[0].tolist() if len(df) > 0 else [])))
    
    def get_cached_result(self, df, operation, params):
        """Retrieve cached result if available and valid."""
        data_hash = self._get_data_hash(df)
        cache_key = self._generate_cache_key(data_hash, operation, params)
        
        if cache_key in self.cache_index:
            cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
            if os.path.exists(cache_file):
                try:
                    with open(cache_file, 'rb') as f:
                        result = pickle.load(f)
                    print(f"✅ Using cached result for {operation}")
                    return result
                except:
                    # Remove invalid cache entry
                    del self.cache_index[cache_key]
                    self._save_cache_index()
        
        return None
    
    def save_cached_result(self, df, operation, params, result):
        """Save result to cache."""
        data_hash = self._get_data_hash(df)
        cache_key = self._generate_cache_key(data_hash, operation, params)
        cache_file = os.path.join(self.cache_dir, f"{cache_key}.pkl")
        
        try:
            with open(cache_file, 'wb') as f:
                pickle.dump(result, f)
            
            self.cache_index[cache_key] = {
                'operation': operation,
                'params': params,
                'timestamp': datetime.now().isoformat(),
                'data_hash': data_hash
            }
            self._save_cache_index()
            print(f"💾 Cached result for {operation}")
        except Exception as e:
            print(f"⚠️  Failed to cache result: {e}")
    
    def clear_cache(self):
        """Clear all cached results."""
        import shutil
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
        os.makedirs(self.cache_dir, exist_ok=True)
        self.cache_index = {}
        print("🗑️  Cache cleared")


class SkillBasedClusteringEngine:
    """Advanced skill-based clustering engine with fuzzy C-means."""
    
    def __init__(self, cache_system=None):
        self.cache = cache_system or AdvancedClusteringCache()
        self.feature_vectors = None
        self.skill_vocabulary = None
        self.cluster_labels = None
        self.cluster_centers = None
        self.fuzzy_membership = None
        self.scaler = StandardScaler()
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
    def create_feature_vectors(self, candidates_df, use_cache=True):
        """Create comprehensive feature vectors from candidate skills and profiles."""
        cache_params = {'method': 'tfidf_skills', 'max_features': 1000}
        
        if use_cache:
            cached_result = self.cache.get_cached_result(candidates_df, 'feature_vectors', cache_params)
            if cached_result is not None:
                self.feature_vectors, self.skill_vocabulary = cached_result
                return self.feature_vectors
        
        print("🔧 Creating feature vectors from candidate skills...")
        
        # Combine skills and refined profile tokens
        skill_texts = []
        for _, candidate in candidates_df.iterrows():
            skills = str(candidate.get('Skills', ''))
            tokens = str(candidate.get('Refined_Profile_Tokens', ''))
            combined_text = f"{skills} {tokens}".lower()
            skill_texts.append(combined_text)
        
        # Create TF-IDF vectors
        tfidf_matrix = self.vectorizer.fit_transform(skill_texts)
        self.feature_vectors = tfidf_matrix.toarray()
        self.skill_vocabulary = self.vectorizer.get_feature_names_out()
        
        # Add experience and qualification features
        experience_features = self._extract_experience_features(candidates_df)
        qualification_features = self._extract_qualification_features(candidates_df)
        
        # Combine all features
        self.feature_vectors = np.hstack([
            self.feature_vectors,
            experience_features,
            qualification_features
        ])
        
        # Normalize features
        self.feature_vectors = self.scaler.fit_transform(self.feature_vectors)
        
        if use_cache:
            self.cache.save_cached_result(
                candidates_df, 'feature_vectors', cache_params,
                (self.feature_vectors, self.skill_vocabulary)
            )
        
        print(f"✅ Created feature vectors: {self.feature_vectors.shape}")
        return self.feature_vectors
    
    def _extract_experience_features(self, candidates_df):
        """Extract experience-based features."""
        experience = candidates_df['Years_Of_Work_Experience'].fillna(0).astype(float)
        
        # Create experience bins
        exp_features = np.zeros((len(candidates_df), 4))
        exp_features[:, 0] = (experience <= 2).astype(int)  # Junior
        exp_features[:, 1] = ((experience > 2) & (experience <= 8)).astype(int)  # Mid
        exp_features[:, 2] = ((experience > 8) & (experience <= 15)).astype(int)  # Senior
        exp_features[:, 3] = (experience > 15).astype(int)  # Expert
        
        return exp_features
    
    def _extract_qualification_features(self, candidates_df):
        """Extract qualification-based features."""
        qualifications = candidates_df['Highgest_Education_Qualification'].fillna('Unknown')
        
        # Create qualification hierarchy features
        qual_features = np.zeros((len(candidates_df), 5))
        for i, qual in enumerate(qualifications):
            qual_lower = str(qual).lower()
            if 'phd' in qual_lower or 'doctorate' in qual_lower:
                qual_features[i, 4] = 1  # PhD
            elif 'mtech' in qual_lower or 'msc' in qual_lower or 'master' in qual_lower:
                qual_features[i, 3] = 1  # Masters
            elif 'btech' in qual_lower or 'bsc' in qual_lower or 'bachelor' in qual_lower:
                qual_features[i, 2] = 1  # Bachelors
            elif 'mba' in qual_lower:
                qual_features[i, 1] = 1  # MBA
            else:
                qual_features[i, 0] = 1  # Other/Unknown
        
        return qual_features
    
    def determine_optimal_clusters(self, feature_vectors, max_clusters=15, min_cluster_size=3, use_cache=True):
        """Determine optimal number of clusters using multiple methods."""
        cache_params = {
            'max_clusters': max_clusters,
            'min_cluster_size': min_cluster_size,
            'method': 'elbow_silhouette'
        }
        
        if use_cache:
            cached_result = self.cache.get_cached_result(
                pd.DataFrame(feature_vectors), 'optimal_clusters', cache_params
            )
            if cached_result is not None:
                return cached_result
        
        print("📊 Determining optimal number of clusters...")
        
        n_samples = len(feature_vectors)
        max_possible_clusters = min(max_clusters, n_samples // min_cluster_size)
        
        if max_possible_clusters < 2:
            print("⚠️  Not enough samples for clustering")
            return 2
        
        cluster_range = range(2, max_possible_clusters + 1)
        inertias = []
        silhouette_scores = []
        
        for k in cluster_range:
            # K-means clustering
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            cluster_labels = kmeans.fit_predict(feature_vectors)
            
            inertias.append(kmeans.inertia_)
            
            # Silhouette score
            if len(np.unique(cluster_labels)) > 1:
                sil_score = silhouette_score(feature_vectors, cluster_labels)
                silhouette_scores.append(sil_score)
            else:
                silhouette_scores.append(0)
        
        # Find elbow point
        optimal_k_elbow = self._find_elbow_point(inertias, cluster_range)
        
        # Find best silhouette score
        optimal_k_silhouette = cluster_range[np.argmax(silhouette_scores)]
        
        # Combine both methods (weighted average)
        optimal_k = int((optimal_k_elbow + optimal_k_silhouette) / 2)
        optimal_k = max(2, min(optimal_k, max_possible_clusters))
        
        result = {
            'optimal_k': optimal_k,
            'elbow_k': optimal_k_elbow,
            'silhouette_k': optimal_k_silhouette,
            'inertias': inertias,
            'silhouette_scores': silhouette_scores,
            'cluster_range': list(cluster_range)
        }
        
        if use_cache:
            self.cache.save_cached_result(
                pd.DataFrame(feature_vectors), 'optimal_clusters', cache_params, result
            )
        
        print(f"✅ Optimal clusters: {optimal_k} (Elbow: {optimal_k_elbow}, Silhouette: {optimal_k_silhouette})")
        return result
    
    def _find_elbow_point(self, inertias, cluster_range):
        """Find elbow point using the knee/elbow detection method."""
        if len(inertias) < 3:
            return cluster_range[0]
        
        # Calculate differences
        diffs = np.diff(inertias)
        diff_diffs = np.diff(diffs)
        
        # Find the point where the rate of decrease slows down most
        if len(diff_diffs) > 0:
            elbow_idx = np.argmax(diff_diffs) + 2  # +2 because of double diff
            return cluster_range[min(elbow_idx, len(cluster_range) - 1)]
        
        return cluster_range[len(cluster_range) // 2]
    
    def perform_fuzzy_clustering(self, feature_vectors, n_clusters, use_cache=True):
        """Perform Fuzzy C-Means clustering."""
        if not FUZZY_AVAILABLE:
            print("⚠️  Fuzzy clustering not available, using K-means instead")
            return self.perform_kmeans_clustering(feature_vectors, n_clusters, use_cache)
        
        cache_params = {'n_clusters': n_clusters, 'method': 'fuzzy_cmeans'}
        
        if use_cache:
            cached_result = self.cache.get_cached_result(
                pd.DataFrame(feature_vectors), 'fuzzy_clustering', cache_params
            )
            if cached_result is not None:
                self.cluster_centers, self.fuzzy_membership, self.cluster_labels = cached_result
                return cached_result
        
        print(f"🔮 Performing Fuzzy C-Means clustering with {n_clusters} clusters...")
        
        try:
            # Transpose for skfuzzy (expects features x samples)
            data_transposed = feature_vectors.T
            
            # Perform fuzzy clustering
            cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                data_transposed, n_clusters, 2, error=0.005, maxiter=1000, init=None
            )
            
            self.cluster_centers = cntr
            self.fuzzy_membership = u
            self.cluster_labels = np.argmax(u, axis=0)
            
            result = (self.cluster_centers, self.fuzzy_membership, self.cluster_labels)
            
            if use_cache:
                self.cache.save_cached_result(
                    pd.DataFrame(feature_vectors), 'fuzzy_clustering', cache_params, result
                )
            
            print(f"✅ Fuzzy clustering completed. FPC: {fpc:.3f}")
            return result
            
        except Exception as e:
            print(f"❌ Fuzzy clustering failed: {e}")
            print("🔄 Falling back to K-means clustering...")
            return self.perform_kmeans_clustering(feature_vectors, n_clusters, use_cache)
    
    def perform_kmeans_clustering(self, feature_vectors, n_clusters, use_cache=True):
        """Perform K-means clustering as fallback."""
        cache_params = {'n_clusters': n_clusters, 'method': 'kmeans'}
        
        if use_cache:
            cached_result = self.cache.get_cached_result(
                pd.DataFrame(feature_vectors), 'kmeans_clustering', cache_params
            )
            if cached_result is not None:
                self.cluster_centers, self.cluster_labels = cached_result[:2]
                self.fuzzy_membership = None
                return cached_result
        
        print(f"🎯 Performing K-means clustering with {n_clusters} clusters...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.cluster_labels = kmeans.fit_predict(feature_vectors)
        self.cluster_centers = kmeans.cluster_centers_
        self.fuzzy_membership = None
        
        result = (self.cluster_centers, None, self.cluster_labels)
        
        if use_cache:
            self.cache.save_cached_result(
                pd.DataFrame(feature_vectors), 'kmeans_clustering', cache_params, result
            )
        
        print("✅ K-means clustering completed")
        return result
    
    def analyze_clusters(self, candidates_df):
        """Analyze cluster characteristics and quality."""
        if self.cluster_labels is None:
            print("❌ No clustering results available")
            return None
        
        print("\n📈 CLUSTER ANALYSIS")
        print("=" * 60)
        
        cluster_analysis = {}
        unique_clusters = np.unique(self.cluster_labels)
        
        for cluster_id in unique_clusters:
            cluster_mask = self.cluster_labels == cluster_id
            cluster_candidates = candidates_df[cluster_mask]
            
            # Basic statistics
            cluster_size = len(cluster_candidates)
            avg_experience = cluster_candidates['Years_Of_Work_Experience'].mean()
            
            # Most common skills
            all_skills = []
            for skills in cluster_candidates['Skills'].fillna(''):
                skill_list = [s.strip().lower() for s in str(skills).split(',')]
                all_skills.extend(skill_list)
            
            skill_counter = Counter([s for s in all_skills if s and len(s) > 2])
            top_skills = skill_counter.most_common(5)
            
            # Most common departments
            dept_counter = Counter(cluster_candidates['Department_Applied'].fillna('Unknown'))
            top_departments = dept_counter.most_common(3)
            
            # Most common qualifications
            qual_counter = Counter(cluster_candidates['Highgest_Education_Qualification'].fillna('Unknown'))
            top_qualifications = qual_counter.most_common(3)
            
            cluster_analysis[cluster_id] = {
                'size': cluster_size,
                'avg_experience': avg_experience,
                'top_skills': top_skills,
                'top_departments': top_departments,
                'top_qualifications': top_qualifications,
                'candidates': cluster_candidates['Candidate_ID'].tolist()
            }
            
            print(f"\n🏷️  Cluster {cluster_id} ({cluster_size} candidates)")
            print(f"   Average Experience: {avg_experience:.1f} years")
            print(f"   Top Skills: {', '.join([skill for skill, count in top_skills])}")
            print(f"   Top Departments: {', '.join([dept for dept, count in top_departments])}")
            print(f"   Top Qualifications: {', '.join([qual for qual, count in top_qualifications])}")
        
        return cluster_analysis


class ClusterWiseSelectionEngine:
    """Engine for selecting candidates from each cluster while maintaining diversity."""
    
    def __init__(self, matching_system=None):
        self.matching_system = matching_system or CompleteMatchingSystem()
        self.program1_system = CandidateMergingSystem()
        
    def select_from_clusters(self, candidates_df, cluster_labels, cluster_analysis, 
                           selection_strategy='balanced', candidates_per_cluster=3):
        """Select candidates from each cluster using various strategies."""
        print(f"\n🎯 CLUSTER-WISE SELECTION ({selection_strategy.upper()})")
        print("=" * 60)
        
        selected_candidates = []
        unique_clusters = np.unique(cluster_labels)
        
        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_candidates = candidates_df[cluster_mask].copy()
            
            if len(cluster_candidates) == 0:
                continue
            
            print(f"\n🏷️  Processing Cluster {cluster_id} ({len(cluster_candidates)} candidates)")
            
            # Select candidates based on strategy
            if selection_strategy == 'balanced':
                selected = self._balanced_selection(cluster_candidates, candidates_per_cluster)
            elif selection_strategy == 'top_performers':
                selected = self._top_performer_selection(cluster_candidates, candidates_per_cluster)
            elif selection_strategy == 'diverse_skills':
                selected = self._diverse_skills_selection(cluster_candidates, candidates_per_cluster)
            elif selection_strategy == 'experience_based':
                selected = self._experience_based_selection(cluster_candidates, candidates_per_cluster)
            else:
                selected = self._balanced_selection(cluster_candidates, candidates_per_cluster)
            
            # Add cluster information
            for candidate in selected:
                candidate['Cluster_ID'] = cluster_id
                candidate['Cluster_Size'] = len(cluster_candidates)
            
            selected_candidates.extend(selected)
            print(f"   ✅ Selected {len(selected)} candidates from cluster {cluster_id}")
        
        print(f"\n🎉 Total selected candidates: {len(selected_candidates)}")
        return selected_candidates
    
    def _balanced_selection(self, cluster_candidates, n_select):
        """Balanced selection considering multiple factors."""
        if len(cluster_candidates) <= n_select:
            return cluster_candidates.to_dict('records')
        
        # Score candidates based on multiple criteria
        scores = self._calculate_composite_scores(cluster_candidates)
        cluster_candidates['Selection_Score'] = scores
        
        # Select top N based on composite score
        selected = cluster_candidates.nlargest(n_select, 'Selection_Score')
        return selected.to_dict('records')
    
    def _top_performer_selection(self, cluster_candidates, n_select):
        """Select based on technical test scores and experience."""
        if len(cluster_candidates) <= n_select:
            return cluster_candidates.to_dict('records')
        
        # Score mapping
        score_mapping = {'very good': 4, 'good': 3, 'average': 2, 'poor': 1}
        cluster_candidates['Test_Score_Numeric'] = cluster_candidates['Technical_Test_Score'].map(score_mapping).fillna(2)
        
        # Weighted score: 60% test score, 40% experience
        cluster_candidates['Performance_Score'] = (
            0.6 * cluster_candidates['Test_Score_Numeric'] + 
            0.4 * (cluster_candidates['Years_Of_Work_Experience'] / cluster_candidates['Years_Of_Work_Experience'].max())
        )
        
        selected = cluster_candidates.nlargest(n_select, 'Performance_Score')
        return selected.to_dict('records')
    
    def _diverse_skills_selection(self, cluster_candidates, n_select):
        """Select candidates with diverse skill sets."""
        if len(cluster_candidates) <= n_select:
            return cluster_candidates.to_dict('records')
        
        selected_candidates = []
        remaining_candidates = cluster_candidates.copy()
        
        # First, select the candidate with most skills
        skill_counts = remaining_candidates['Skills'].fillna('').apply(lambda x: len(str(x).split(',')))
        first_candidate = remaining_candidates.loc[skill_counts.idxmax()]
        selected_candidates.append(first_candidate)
        remaining_candidates = remaining_candidates.drop(first_candidate.name)
        
        # Then select candidates with skills most different from already selected
        for _ in range(min(n_select - 1, len(remaining_candidates))):
            best_candidate = None
            best_diversity_score = -1
            
            for idx, candidate in remaining_candidates.iterrows():
                diversity_score = self._calculate_skill_diversity(candidate, selected_candidates)
                if diversity_score > best_diversity_score:
                    best_diversity_score = diversity_score
                    best_candidate = candidate
            
            if best_candidate is not None:
                selected_candidates.append(best_candidate)
                remaining_candidates = remaining_candidates.drop(best_candidate.name)
        
        return [candidate.to_dict() if hasattr(candidate, 'to_dict') else candidate for candidate in selected_candidates]
    
    def _experience_based_selection(self, cluster_candidates, n_select):
        """Select based on experience distribution."""
        if len(cluster_candidates) <= n_select:
            return cluster_candidates.to_dict('records')
        
        # Sort by experience and select diverse experience levels
        sorted_candidates = cluster_candidates.sort_values('Years_Of_Work_Experience')
        
        if n_select == 1:
            # Select median experience
            median_idx = len(sorted_candidates) // 2
            return [sorted_candidates.iloc[median_idx].to_dict()]
        
        # Select candidates from different experience quartiles
        selected_indices = []
        for i in range(n_select):
            idx = int((i / (n_select - 1)) * (len(sorted_candidates) - 1))
            selected_indices.append(idx)
        
        selected = sorted_candidates.iloc[selected_indices]
        return selected.to_dict('records')
    
    def _calculate_composite_scores(self, candidates):
        """Calculate composite scores for balanced selection."""
        scores = np.zeros(len(candidates))
        
        # Technical test score (30%)
        score_mapping = {'very good': 4, 'good': 3, 'average': 2, 'poor': 1}
        test_scores = candidates['Technical_Test_Score'].map(score_mapping).fillna(2)
        scores += 0.3 * (test_scores / test_scores.max())
        
        # Experience score (25%)
        exp_scores = candidates['Years_Of_Work_Experience'].fillna(0)
        if exp_scores.max() > 0:
            scores += 0.25 * (exp_scores / exp_scores.max())
        
        # Skill diversity score (25%)
        skill_counts = candidates['Skills'].fillna('').apply(lambda x: len(str(x).split(',')))
        if skill_counts.max() > 0:
            scores += 0.25 * (skill_counts / skill_counts.max())
        
        # Qualification score (20%)
        qual_mapping = {'PhD': 5, 'MTech': 4, 'MSc': 4, 'MBA': 3, 'BTech': 2, 'BSc': 2}
        qual_scores = candidates['Highgest_Education_Qualification'].map(
            lambda x: max([qual_mapping.get(q, 1) for q in qual_mapping.keys() if q.lower() in str(x).lower()], default=1)
        )
        scores += 0.2 * (qual_scores / qual_scores.max())
        
        return scores
    
    def _calculate_skill_diversity(self, candidate, selected_candidates):
        """Calculate how different a candidate's skills are from already selected ones."""
        candidate_skills = set(str(candidate['Skills']).lower().split(','))
        candidate_skills = {s.strip() for s in candidate_skills if s.strip()}
        
        if not selected_candidates:
            return len(candidate_skills)
        
        # Get all skills from selected candidates
        selected_skills = set()
        for selected in selected_candidates:
            skills = str(selected.get('Skills', '')).lower().split(',')
            selected_skills.update(s.strip() for s in skills if s.strip())
        
        # Calculate Jaccard distance (1 - intersection/union)
        if not selected_skills:
            return len(candidate_skills)
        
        intersection = len(candidate_skills.intersection(selected_skills))
        union = len(candidate_skills.union(selected_skills))
        
        return 1 - (intersection / union) if union > 0 else 0
    
    def integrate_with_program1(self, selected_candidates, top_n=10):
        """Integrate selected candidates with Program 1 matching system."""
        print(f"\n🔗 INTEGRATING WITH PROGRAM 1 MATCHING SYSTEM")
        print("=" * 60)
        
        # Convert selected candidates to DataFrame
        selected_df = pd.DataFrame(selected_candidates)
        
        if selected_df.empty:
            print("❌ No candidates to process")
            return pd.DataFrame()
        
        # Use Program 1's matching logic for each selected candidate
        all_matches = []
        
        for idx, candidate in selected_df.iterrows():
            print(f"\n🔍 Finding matches for {candidate.get('Name', 'Unknown')} (Cluster {candidate.get('Cluster_ID', 'N/A')})")
            
            try:
                # Create temporary candidate DataFrame
                temp_candidate_df = pd.DataFrame([candidate])
                
                # Use Program 1's matching system
                original_candidates_df = self.program1_system.matching_system.candidates_df
                self.program1_system.matching_system.candidates_df = temp_candidate_df
                
                # Calculate matches
                matches = self.program1_system.matching_system.calculate_suitability_scores(force_recompute=True)
                
                # Restore original candidates DataFrame
                self.program1_system.matching_system.candidates_df = original_candidates_df
                
                # Add candidate information to matches
                matches['Source_Candidate_ID'] = candidate.get('Candidate_ID', 'Unknown')
                matches['Source_Candidate_Name'] = candidate.get('Name', 'Unknown')
                matches['Source_Cluster_ID'] = candidate.get('Cluster_ID', 'N/A')
                matches['Source_Cluster_Size'] = candidate.get('Cluster_Size', 0)
                
                # Get top matches for this candidate
                top_matches = matches.nlargest(min(5, len(matches)), 'Suitability_Score')
                all_matches.append(top_matches)
                
                print(f"   ✅ Found {len(top_matches)} matches")
                
            except Exception as e:
                print(f"   ❌ Error processing candidate: {e}")
                continue
        
        if not all_matches:
            print("❌ No matches found")
            return pd.DataFrame()
        
        # Combine all matches
        combined_matches = pd.concat(all_matches, ignore_index=True)
        
        # Get overall top matches
        final_matches = combined_matches.nlargest(top_n, 'Suitability_Score')
        
        print(f"\n🏆 Final top {len(final_matches)} matches selected from all clusters")
        return final_matches


class Program2ClusteringSystem:
    """Main Program 2 system integrating all components."""
    
    def __init__(self, candidates_file='candidate_dataset_refined.csv', 
                 members_file='member_dataset_refined.csv'):
        self.candidates_file = candidates_file
        self.members_file = members_file
        self.candidates_df = None
        self.members_df = None
        
        # Initialize components
        self.cache_system = AdvancedClusteringCache()
        self.clustering_engine = SkillBasedClusteringEngine(self.cache_system)
        self.selection_engine = ClusterWiseSelectionEngine()
        
        # Results storage
        self.cluster_analysis = None
        self.selected_candidates = None
        self.final_matches = None
    
    def load_data(self):
        """Load candidate and member datasets."""
        try:
            self.candidates_df = pd.read_csv(self.candidates_file)
            self.members_df = pd.read_csv(self.members_file)
            
            # Initialize matching system with member data
            self.selection_engine.matching_system.members_df = self.members_df
            self.selection_engine.program1_system.members_df = self.members_df
            
            print(f"✅ Data loaded successfully:")
            print(f"   - {len(self.candidates_df)} candidates")
            print(f"   - {len(self.members_df)} members")
            return True
        except FileNotFoundError as e:
            print(f"❌ Error loading data files: {e}")
            return False
        except Exception as e:
            print(f"❌ Unexpected error loading data: {e}")
            return False
    
    def run_clustering_analysis(self, max_clusters=15, min_cluster_size=3):
        """Run the complete clustering analysis."""
        print("\n🚀 STARTING PROGRAM 2 CLUSTERING ANALYSIS")
        print("=" * 80)
        
        if self.candidates_df is None:
            print("❌ Data not loaded. Please load data first.")
            return False
        
        try:
            # Step 1: Create feature vectors
            print("\n📊 STEP 1: FEATURE VECTOR CREATION")
            print("-" * 40)
            feature_vectors = self.clustering_engine.create_feature_vectors(self.candidates_df)
            
            # Step 2: Determine optimal clusters
            print("\n🎯 STEP 2: OPTIMAL CLUSTER DETERMINATION")
            print("-" * 40)
            cluster_info = self.clustering_engine.determine_optimal_clusters(
                feature_vectors, max_clusters, min_cluster_size
            )
            optimal_k = cluster_info['optimal_k']
            
            # Step 3: Perform clustering
            print(f"\n🔮 STEP 3: FUZZY C-MEANS CLUSTERING (k={optimal_k})")
            print("-" * 40)
            cluster_centers, fuzzy_membership, cluster_labels = self.clustering_engine.perform_fuzzy_clustering(
                feature_vectors, optimal_k
            )
            
            # Step 4: Analyze clusters
            print("\n📈 STEP 4: CLUSTER ANALYSIS")
            print("-" * 40)
            self.cluster_analysis = self.clustering_engine.analyze_clusters(self.candidates_df)
            
            return True
            
        except Exception as e:
            print(f"❌ Error during clustering analysis: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_cluster_selection(self, strategy='balanced', candidates_per_cluster=3):
        """Run cluster-wise candidate selection."""
        print(f"\n🎯 STARTING CLUSTER-WISE SELECTION")
        print("=" * 80)
        
        if self.clustering_engine.cluster_labels is None:
            print("❌ Clustering not performed. Please run clustering analysis first.")
            return False
        
        try:
            # Select candidates from clusters
            self.selected_candidates = self.selection_engine.select_from_clusters(
                self.candidates_df, 
                self.clustering_engine.cluster_labels,
                self.cluster_analysis,
                strategy,
                candidates_per_cluster
            )
            
            return True
            
        except Exception as e:
            print(f"❌ Error during cluster selection: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def run_integrated_matching(self, top_n=10):
        """Run integrated matching with Program 1."""
        print(f"\n🔗 STARTING INTEGRATED MATCHING")
        print("=" * 80)
        
        if not self.selected_candidates:
            print("❌ No candidates selected. Please run cluster selection first.")
            return False
        
        try:
            # Integrate with Program 1 matching
            self.final_matches = self.selection_engine.integrate_with_program1(
                self.selected_candidates, top_n
            )
            
            return True
            
        except Exception as e:
            print(f"❌ Error during integrated matching: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    def display_results(self):
        """Display comprehensive results."""
        print(f"\n🏆 PROGRAM 2 FINAL RESULTS")
        print("=" * 80)
        
        if self.final_matches is None or self.final_matches.empty:
            print("❌ No final matches available")
            return
        
        print(f"\n📊 CLUSTERING SUMMARY:")
        if self.cluster_analysis:
            total_clusters = len(self.cluster_analysis)
            total_selected = len(self.selected_candidates)
            print(f"   - Total Clusters: {total_clusters}")
            print(f"   - Candidates Selected: {total_selected}")
            print(f"   - Final Matches: {len(self.final_matches)}")
        
        print(f"\n🎯 TOP MATCHING RESULTS:")
        print("-" * 60)
        
        for idx, (_, match) in enumerate(self.final_matches.iterrows(), 1):
            print(f"\nRank #{idx}")
            print(f"   📋 Member: {match.get('Member_Name', 'N/A')} ({match.get('Member_ID', 'N/A')})")
            print(f"   🏢 Department: {match.get('Member_Department', 'N/A')}")
            print(f"   💼 Designation: {match.get('Member_Designation', 'N/A')}")
            print(f"   🎯 Expertise: {str(match.get('Member_Expertise', 'N/A'))[:80]}{'...' if len(str(match.get('Member_Expertise', ''))) > 80 else ''}")
            print(f"   📈 Suitability Score: {match.get('Suitability_Score', 0):.4f} ({match.get('Suitability_Percentage', 0):.2f}%)")
            print(f"   👤 Source Candidate: {match.get('Source_Candidate_Name', 'N/A')} (Cluster {match.get('Source_Cluster_ID', 'N/A')})")
            print(f"   🏙️  Location: {match.get('Member_City', 'N/A')}")
            print(f"   ✅ Availability: {match.get('Member_Availability', 'N/A')}")
            print("-" * 60)
    
    def save_results(self, base_filename='program2_clustering_results'):
        """Save all results to files."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        try:
            # Save final matches
            if self.final_matches is not None and not self.final_matches.empty:
                matches_file = f"{base_filename}_{timestamp}_matches.csv"
                self.final_matches.to_csv(matches_file, index=False)
                print(f"💾 Final matches saved to: {matches_file}")
            
            # Save selected candidates
            if self.selected_candidates:
                candidates_file = f"{base_filename}_{timestamp}_selected_candidates.csv"
                pd.DataFrame(self.selected_candidates).to_csv(candidates_file, index=False)
                print(f"💾 Selected candidates saved to: {candidates_file}")
            
            # Save cluster analysis
            if self.cluster_analysis:
                analysis_file = f"{base_filename}_{timestamp}_cluster_analysis.json"
                with open(analysis_file, 'w') as f:
                    # Convert numpy arrays to lists for JSON serialization
                    serializable_analysis = {}
                    for cluster_id, data in self.cluster_analysis.items():
                        serializable_analysis[str(cluster_id)] = {
                            'size': int(data['size']),
                            'avg_experience': float(data['avg_experience']),
                            'top_skills': data['top_skills'],
                            'top_departments': data['top_departments'],
                            'top_qualifications': data['top_qualifications'],
                            'candidates': data['candidates']
                        }
                    json.dump(serializable_analysis, f, indent=2)
                print(f"💾 Cluster analysis saved to: {analysis_file}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error saving results: {e}")
            return False
    
    def run_complete_pipeline(self, max_clusters=15, min_cluster_size=3, 
                            selection_strategy='balanced', candidates_per_cluster=3, 
                            top_matches=10):
        """Run the complete Program 2 pipeline."""
        print("🚀 PROGRAM 2: ADVANCED CLUSTERING-BASED CANDIDATE SELECTION")
        print("=" * 80)
        
        # Load data
        if not self.load_data():
            return False
        
        # Run clustering analysis
        if not self.run_clustering_analysis(max_clusters, min_cluster_size):
            return False
        
        # Run cluster selection
        if not self.run_cluster_selection(selection_strategy, candidates_per_cluster):
            return False
        
        # Run integrated matching
        if not self.run_integrated_matching(top_matches):
            return False
        
        # Display results
        self.display_results()
        
        # Save results
        self.save_results()
        
        print("\n✅ PROGRAM 2 PIPELINE COMPLETED SUCCESSFULLY!")
        return True
    
    def clear_cache(self):
        """Clear all cached results."""
        self.cache_system.clear_cache()
    
    def get_cluster_statistics(self):
        """Get detailed cluster statistics."""
        if not self.cluster_analysis:
            return None
        
        stats = {
            'total_clusters': len(self.cluster_analysis),
            'total_candidates': sum(cluster['size'] for cluster in self.cluster_analysis.values()),
            'avg_cluster_size': np.mean([cluster['size'] for cluster in self.cluster_analysis.values()]),
            'cluster_size_distribution': [cluster['size'] for cluster in self.cluster_analysis.values()],
            'avg_experience_by_cluster': {
                cluster_id: cluster['avg_experience'] 
                for cluster_id, cluster in self.cluster_analysis.items()
            }
        }
        
        return stats


def main():
    """Main function to run Program 2."""
    try:
        # Create Program 2 system
        program2 = Program2ClusteringSystem()
        
        # Interactive menu
        while True:
            print("\n" + "="*80)
            print("🚀 PROGRAM 2: ADVANCED CLUSTERING-BASED CANDIDATE SELECTION")
            print("="*80)
            print("1. Run Complete Pipeline (Recommended)")
            print("2. Run Clustering Analysis Only")
            print("3. Run Cluster Selection Only")
            print("4. Run Integrated Matching Only")
            print("5. Display Current Results")
            print("6. Save Current Results")
            print("7. Clear Cache")
            print("8. Get Cluster Statistics")
            print("9. Exit")
            print("-"*80)
            
            choice = input("Enter your choice (1-9): ").strip()
            
            if choice == '1':
                # Get parameters
                print("\n📝 PIPELINE CONFIGURATION:")
                max_clusters = int(input("Maximum clusters (default 15): ") or 15)
                min_cluster_size = int(input("Minimum cluster size (default 3): ") or 3)
                
                print("\nSelection strategies: balanced, top_performers, diverse_skills, experience_based")
                strategy = input("Selection strategy (default 'balanced'): ").strip() or 'balanced'
                
                candidates_per_cluster = int(input("Candidates per cluster (default 3): ") or 3)
                top_matches = int(input("Final top matches (default 10): ") or 10)
                
                program2.run_complete_pipeline(
                    max_clusters, min_cluster_size, strategy, 
                    candidates_per_cluster, top_matches
                )
            
            elif choice == '2':
                max_clusters = int(input("Maximum clusters (default 15): ") or 15)
                min_cluster_size = int(input("Minimum cluster size (default 3): ") or 3)
                
                if not program2.load_data():
                    continue
                program2.run_clustering_analysis(max_clusters, min_cluster_size)
            
            elif choice == '3':
                if program2.clustering_engine.cluster_labels is None:
                    print("❌ Please run clustering analysis first")
                    continue
                
                print("\nSelection strategies: balanced, top_performers, diverse_skills, experience_based")
                strategy = input("Selection strategy (default 'balanced'): ").strip() or 'balanced'
                candidates_per_cluster = int(input("Candidates per cluster (default 3): ") or 3)
                
                program2.run_cluster_selection(strategy, candidates_per_cluster)
            
            elif choice == '4':
                if not program2.selected_candidates:
                    print("❌ Please run cluster selection first")
                    continue
                
                top_matches = int(input("Final top matches (default 10): ") or 10)
                program2.run_integrated_matching(top_matches)
            
            elif choice == '5':
                program2.display_results()
            
            elif choice == '6':
                program2.save_results()
            
            elif choice == '7':
                program2.clear_cache()
            
            elif choice == '8':
                stats = program2.get_cluster_statistics()
                if stats:
                    print("\n📊 CLUSTER STATISTICS:")
                    print(f"   Total Clusters: {stats['total_clusters']}")
                    print(f"   Total Candidates: {stats['total_candidates']}")
                    print(f"   Average Cluster Size: {stats['avg_cluster_size']:.2f}")
                    print(f"   Cluster Sizes: {stats['cluster_size_distribution']}")
                else:
                    print("❌ No cluster statistics available")
            
            elif choice == '9':
                print("👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please try again.")
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Program interrupted by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
