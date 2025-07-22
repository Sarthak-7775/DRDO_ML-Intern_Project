import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# Scientific computing imports
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import re

# Fuzzy clustering (optional)
try:
    import skfuzzy as fuzz
    FUZZY_AVAILABLE = True
except ImportError:
    print("⚠️  skfuzzy not available. Using K-means clustering instead.")
    FUZZY_AVAILABLE = False

class IntegratedProgram2:
    """
    Integrated Program 2: Advanced Candidate-Member Matching System
    
    Combines advanced clustering logic with streamlined workflow:
    1. Takes candidate IDs as input
    2. Retrieves data from candidate_dataset_refined.csv
    3. Uses advanced clustering to group candidates by skills
    4. Applies Program1 matching algorithm on each group
    5. Removes duplicates (keeps highest-ranked occurrence)
    6. Returns final top 10 members
    """
    
    def __init__(self, candidates_file='data/processed/candidate_dataset_refined.csv', 
                 members_file='data/processed/member_dataset_refined.csv'):
        """Initialize the integrated system"""
        print("🚀 Initializing Integrated Program 2...")
        
        # Load datasets
        try:
            self.candidates_df = pd.read_csv(candidates_file)
            self.members_df = pd.read_csv(members_file)
            
            # Filter available members
            self.available_members = self.members_df[
                self.members_df['Availability_Status'] == 'Available'
            ].copy()
            
            print(f"✅ Loaded {len(self.candidates_df)} candidates and "
                  f"{len(self.available_members)} available members")
                  
        except FileNotFoundError as e:
            print(f"❌ Error loading data files: {e}")
            sys.exit(1)
            
        # Initialize clustering components
        self.scaler = StandardScaler()
        self.vectorizer = TfidfVectorizer(max_features=1000, stop_words='english')
        
        # Results storage
        self.selected_candidates = None
        self.cluster_labels = None
        self.feature_vectors = None
        self.cluster_analysis = None

    def preprocess_skills(self, skills_text):
        """Advanced skill preprocessing with normalization"""
        if pd.isna(skills_text):
            return []

        # Convert to lowercase and split by common delimiters
        skills = re.split(r'[,;|\n]+', str(skills_text).lower())

        # Clean each skill
        cleaned_skills = []
        for skill in skills:
            skill = skill.strip()
            # Normalize common technical terms
            skill = re.sub(r'\b(java|python|c\+\+|javascript|react|angular)\b', 
                          lambda m: m.group().upper(), skill)
            skill = skill.strip()
            if len(skill) > 2:  # Filter out very short terms
                cleaned_skills.append(skill)

        return list(set(cleaned_skills))  # Remove duplicates

    def create_advanced_feature_vectors(self, candidates_df):
        """Create comprehensive feature vectors from candidate data"""
        print("🔧 Creating advanced feature vectors...")
        
        # Combine skills and profile tokens
        skill_texts = []
        for _, candidate in candidates_df.iterrows():
            skills = str(candidate.get('Skills', ''))
            tokens = str(candidate.get('Refined_Profile_Tokens', ''))
            combined_text = f"{skills} {tokens}".lower()
            skill_texts.append(combined_text)
        
        # Create TF-IDF vectors
        tfidf_matrix = self.vectorizer.fit_transform(skill_texts)
        feature_vectors = tfidf_matrix.toarray()
        
        # Add experience features
        experience_features = self._extract_experience_features(candidates_df)
        
        # Add qualification features
        qualification_features = self._extract_qualification_features(candidates_df)
        
        # Combine all features
        combined_features = np.hstack([
            feature_vectors,
            experience_features,
            qualification_features
        ])
        
        # Normalize features
        self.feature_vectors = self.scaler.fit_transform(combined_features)
        
        print(f"✅ Created feature vectors: {self.feature_vectors.shape}")
        return self.feature_vectors

    def _extract_experience_features(self, candidates_df):
        """Extract experience-based features"""
        experience = candidates_df['Years_Of_Work_Experience'].fillna(0).astype(float)
        
        # Create experience bins
        exp_features = np.zeros((len(candidates_df), 4))
        exp_features[:, 0] = (experience <= 2).astype(int)  # Junior
        exp_features[:, 1] = ((experience > 2) & (experience <= 8)).astype(int)  # Mid
        exp_features[:, 2] = ((experience > 8) & (experience <= 15)).astype(int)  # Senior
        exp_features[:, 3] = (experience > 15).astype(int)  # Expert
        
        return exp_features

    def _extract_qualification_features(self, candidates_df):
        """Extract qualification-based features"""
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

    def determine_optimal_clusters(self, feature_vectors, max_clusters=10):
        """Determine optimal number of clusters using elbow method"""
        n_samples = len(feature_vectors)
        max_possible_clusters = min(max_clusters, n_samples // 2)
        
        if max_possible_clusters < 2:
            return 2
        
        inertias = []
        cluster_range = range(2, max_possible_clusters + 1)
        
        for k in cluster_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(feature_vectors)
            inertias.append(kmeans.inertia_)
        
        # Simple elbow detection
        if len(inertias) >= 3:
            diffs = np.diff(inertias)
            second_diffs = np.diff(diffs)
            if len(second_diffs) > 0:
                optimal_k_idx = np.argmax(second_diffs) + 2
                return cluster_range[min(optimal_k_idx, len(cluster_range) - 1)]
        
        return min(3, max_possible_clusters)

    def perform_advanced_clustering(self, feature_vectors, n_clusters):
        """Perform advanced clustering with fallback options"""
        print(f"🎯 Performing clustering with {n_clusters} clusters...")
        
        if FUZZY_AVAILABLE and n_clusters > 1:
            try:
                # Try Fuzzy C-Means clustering
                data_transposed = feature_vectors.T
                cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(
                    data_transposed, n_clusters, 2, error=0.005, maxiter=1000, init=None
                )
                cluster_labels = np.argmax(u, axis=0)
                print(f"✅ Fuzzy clustering completed (FPC: {fpc:.3f})")
                return cluster_labels
            except Exception as e:
                print(f"⚠️  Fuzzy clustering failed: {e}")
                print("🔄 Falling back to K-means...")
        
        # K-means clustering (fallback)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(feature_vectors)
        print("✅ K-means clustering completed")
        return cluster_labels

    def analyze_clusters(self, candidates_df, cluster_labels):
        """Analyze cluster characteristics"""
        print("\n📈 CLUSTER ANALYSIS")
        print("=" * 50)
        
        cluster_analysis = {}
        unique_clusters = np.unique(cluster_labels)
        
        for cluster_id in unique_clusters:
            cluster_mask = cluster_labels == cluster_id
            cluster_candidates = candidates_df[cluster_mask]
            
            # Basic statistics
            cluster_size = len(cluster_candidates)
            avg_experience = cluster_candidates['Years_Of_Work_Experience'].fillna(0).mean()
            
            # Most common skills
            all_skills = []
            for skills in cluster_candidates['Skills'].fillna(''):
                skill_list = self.preprocess_skills(skills)
                all_skills.extend(skill_list)
            
            skill_counter = Counter(all_skills)
            top_skills = skill_counter.most_common(5)
            
            # Most common departments
            dept_counter = Counter(cluster_candidates['Department_Applied'].fillna('Unknown'))
            top_departments = dept_counter.most_common(3)
            
            cluster_analysis[cluster_id] = {
                'size': cluster_size,
                'avg_experience': avg_experience,
                'top_skills': top_skills,
                'top_departments': top_departments,
                'candidates': cluster_candidates['Candidate_ID'].tolist()
            }
            
            print(f"\n🏷️  Cluster {cluster_id} ({cluster_size} candidates)")
            print(f"   Avg Experience: {avg_experience:.1f} years")
            print(f"   Top Skills: {', '.join([skill for skill, count in top_skills[:3]])}")
            print(f"   Top Departments: {', '.join([dept for dept, count in top_departments[:2]])}")
        
        return cluster_analysis

    def program1_advanced_matching(self, candidate_group, top_k=5):
        """
        Advanced Program1 matching algorithm with enhanced scoring
        """
        print(f"🔍 Applying Program1 matching for {len(candidate_group)} candidates...")
        
        # Combine all candidate skills in the group
        group_skills = []
        total_experience = 0
        skill_frequency = Counter()

        for _, candidate in candidate_group.iterrows():
            candidate_skills = self.preprocess_skills(candidate['Skills'])
            group_skills.extend(candidate_skills)
            total_experience += candidate['Years_Of_Work_Experience']
            for skill in candidate_skills:
                skill_frequency[skill] += 1

        # Create group skill profile
        unique_group_skills = list(set(group_skills))
        avg_experience = total_experience / len(candidate_group)
        group_skill_text = ' '.join(unique_group_skills)

        # Calculate match scores for each available member
        member_scores = []

        for _, member in self.available_members.iterrows():
            member_skills = self.preprocess_skills(member['Expertise_Areas'])
            member_skill_text = ' '.join(member_skills)

            # 1. Direct skill overlap
            common_skills = set(unique_group_skills) & set(member_skills)
            skill_overlap_score = len(common_skills) / max(len(unique_group_skills), 1)

            # 2. Weighted skill match based on frequency
            weighted_match = 0
            for skill in common_skills:
                weight = skill_frequency.get(skill, 1)
                weighted_match += weight
            weighted_skill_score = weighted_match / max(sum(skill_frequency.values()), 1)

            # 3. Semantic similarity using TF-IDF
            try:
                texts = [group_skill_text, member_skill_text]
                vectorizer = TfidfVectorizer(stop_words='english')
                vectors = vectorizer.fit_transform(texts)
                semantic_similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
            except:
                semantic_similarity = 0

            # 4. Experience factor
            experience_factor = min(member['Years_of_Experience'] / max(avg_experience, 1), 2.0)

            # 5. Judging experience factor
            judging_factor = min(member['Past_Judging_Count'] / 10, 1.0)

            # Calculate composite score with weighted factors
            composite_score = (
                0.30 * skill_overlap_score +
                0.25 * weighted_skill_score +
                0.20 * semantic_similarity +
                0.15 * (experience_factor / 2) +
                0.10 * judging_factor
            )

            member_scores.append({
                'member_id': member['EmpID'],
                'name': member['Name'],
                'department': member['Department'],
                'designation': member['Designation'],
                'experience': member['Years_of_Experience'],
                'judging_count': member['Past_Judging_Count'],
                'skills': member_skills,
                'common_skills': list(common_skills),
                'skill_overlap_score': skill_overlap_score,
                'weighted_skill_score': weighted_skill_score,
                'semantic_similarity': semantic_similarity,
                'experience_factor': experience_factor,
                'judging_factor': judging_factor,
                'composite_score': composite_score
            })

        # Sort by composite score and return top_k
        member_scores.sort(key=lambda x: x['composite_score'], reverse=True)
        return member_scores[:top_k]

    def remove_duplicates_advanced(self, group_results):
        """
        Advanced duplicate removal with priority ranking
        """
        print("🔄 Removing duplicates with priority ranking...")
        
        member_best_scores = {}

        for group_name, members in group_results.items():
            for rank, member in enumerate(members, 1):
                member_id = member['member_id']
                current_score = member['composite_score']

                if (member_id not in member_best_scores or 
                    current_score > member_best_scores[member_id]['score']):
                    member_best_scores[member_id] = {
                        'member': member,
                        'group': group_name,
                        'rank': rank,
                        'score': current_score
                    }

        # Convert back to sorted list
        final_members = [data['member'] for data in member_best_scores.values()]
        final_members.sort(key=lambda x: x['composite_score'], reverse=True)

        duplicates_removed = sum(len(members) for members in group_results.values()) - len(final_members)
        print(f"✅ Removed {duplicates_removed} duplicate members")
        
        return final_members

    def execute_integrated_pipeline(self, candidate_ids):
        """
        Execute the complete integrated pipeline
        """
        print(f"\n🚀 EXECUTING INTEGRATED PROGRAM 2 PIPELINE")
        print("=" * 60)
        print(f"Processing {len(candidate_ids)} candidate IDs: {', '.join(candidate_ids)}")
        
        # Step 1: Retrieve and validate candidate data
        print(f"\n--- Step 1: Data Retrieval ---")
        selected_candidates = self.candidates_df[
            self.candidates_df['Candidate_ID'].isin(candidate_ids)
        ].copy()
        
        if len(selected_candidates) == 0:
            print("❌ No candidates found for provided IDs")
            return []
        
        print(f"✅ Found {len(selected_candidates)} candidates in dataset")
        
        # Step 2: Advanced feature extraction and clustering
        print(f"\n--- Step 2: Advanced Clustering ---")
        feature_vectors = self.create_advanced_feature_vectors(selected_candidates)
        
        # Determine optimal clusters
        optimal_k = self.determine_optimal_clusters(feature_vectors)
        print(f"📊 Optimal clusters determined: {optimal_k}")
        
        # Perform clustering
        cluster_labels = self.perform_advanced_clustering(feature_vectors, optimal_k)
        
        # Analyze clusters
        cluster_analysis = self.analyze_clusters(selected_candidates, cluster_labels)
        
        # Step 3: Group candidates and apply Program1
        print(f"\n--- Step 3: Program1 Matching ---")
        group_results = {}
        
        for cluster_id in np.unique(cluster_labels):
            cluster_mask = cluster_labels == cluster_id
            cluster_candidates = selected_candidates[cluster_mask]
            
            group_name = f"Cluster_{cluster_id}"
            print(f"\n🎯 Processing {group_name} ({len(cluster_candidates)} candidates)")
            
            # Apply Program1 matching
            matched_members = self.program1_advanced_matching(cluster_candidates)
            group_results[group_name] = matched_members
            
            print(f"   ✅ Found {len(matched_members)} matching members")
        
        # Step 4: Remove duplicates
        print(f"\n--- Step 4: Duplicate Removal ---")
        final_members = self.remove_duplicates_advanced(group_results)
        
        # Step 5: Return top 5
        top_5_members = final_members[:5]
        
        print(f"\n🏆 FINAL RESULTS: TOP 5 MEMBERS")
        print("=" * 60)
        for i, member in enumerate(top_5_members, 1):
            print(f"{i:2d}. {member['name']} ({member['member_id']})")
            print(f"    {member['department']} | {member['designation']}")
            print(f"    Score: {member['composite_score']:.4f} | "
                  f"Experience: {member['experience']} years")
            print(f"    Skills: {', '.join(member['common_skills'][:3])}")
            print("-" * 60)
        
        return top_5_members

    def save_results(self, results, candidate_ids):
        """Save results to CSV file named program2_results.csv"""
        if not results:
            return
        
        # Use fixed filename instead of timestamp-based name
        filename = os.path.join('data/results', "program2_results.csv")
        
        # Convert results to DataFrame
        results_data = []
        for i, member in enumerate(results, 1):
            results_data.append({
                'Rank': i,
                'Member_ID': member['member_id'],
                'Member_Name': member['name'],
                'Department': member['department'],
                'Designation': member['designation'],
                'Experience_Years': member['experience'],
                'Judging_Count': member['judging_count'],
                'Composite_Score': member['composite_score'],
                'Skill_Overlap_Score': member['skill_overlap_score'],
                'Semantic_Similarity': member['semantic_similarity'],
                'Common_Skills': ', '.join(member['common_skills']),
                'Source_Candidate_IDs': ', '.join(candidate_ids)
            })
        
        results_df = pd.DataFrame(results_data)
        results_df.to_csv(filename, index=False)
        print(f"\n💾 Results saved to: {filename}")
        
        return filename


def main():
    """Main execution function"""
    print("🚀 INTEGRATED PROGRAM 2: ADVANCED CANDIDATE-MEMBER MATCHING")
    print("=" * 70)
    
    # Initialize system
    try:
        program2 = IntegratedProgram2()
    except Exception as e:
        print(f"❌ Failed to initialize system: {e}")
        return
    
    # Get input from user
    try:
        print("\n📝 INPUT REQUIRED:")
        print("-" * 30)
        
        # Get number of candidates
        while True:
            try:
                num_candidates = int(input("Enter number of candidates: "))
                if num_candidates > 0:
                    break
                else:
                    print("Please enter a positive number.")
            except ValueError:
                print("Please enter a valid number.")
        
        # Get candidate IDs
        candidate_ids = []
        print(f"\nEnter {num_candidates} candidate IDs:")
        for i in range(num_candidates):
            while True:
                candidate_id = input(f"Candidate ID {i+1}: ").strip()
                if candidate_id:
                    candidate_ids.append(candidate_id)
                    break
                else:
                    print("Please enter a valid candidate ID.")
        
        print(f"\n✅ Received {len(candidate_ids)} candidate IDs: {', '.join(candidate_ids)}")
        

        #timing-start
        # import time 
        # start = time.time()

        # Execute the pipeline
        results = program2.execute_integrated_pipeline(candidate_ids)
        
        #timing-end
        # end = time.time()
        # print("time : " + str(end-start))
        
        # Save results
        if results:
            program2.save_results(results, candidate_ids)
            print(f"\n🎉 Pipeline completed successfully!")
            print(f"📊 Returned {len(results)} top members from integrated matching")
        else:
            print("\n⚠️  No results obtained from the pipeline")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Process interrupted by user.")
    except Exception as e:
        print(f"\n❌ Error during execution: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
