# program1.py - Candidate Merging and Matching System
# This program takes multiple candidate IDs, merges them into a single candidate profile,
# and finds the top 10 matching members using the existing matching system.

import os
import sys
import pandas as pd
import numpy as np
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# Import the existing matching system
try:
    from complete_matching_system import CompleteMatchingSystem
except ImportError:
    print("❌ Error: complete_matching_system.py not found in the current directory.")
    print("Please ensure the file is in the same directory as program1_direct_selection.py")
    sys.exit(1)


class CandidateMergingSystem:
    """
    System to merge multiple candidates into a single candidate profile
    and find the best matching members.
    """
    
    def __init__(self, candidates_file='candidate_dataset_refined.csv', members_file='member_dataset_refined.csv'):
        self.candidates_file = candidates_file
        self.members_file = members_file
        self.candidates_df = None
        self.members_df = None
        self.merged_candidate = None
        self.matching_system = CompleteMatchingSystem()
        
    def load_data(self):
        """Load candidate and member datasets."""
        try:
            self.candidates_df = pd.read_csv(self.candidates_file)
            self.members_df = pd.read_csv(self.members_file)
            print(f"✅ Data loaded successfully:")
            print(f"   - {len(self.candidates_df)} candidates")
            print(f"   - {len(self.members_df)} members")
            return True
        except FileNotFoundError as e:
            print(f"❌ Error loading data files: {e}")
            print("Please ensure both 'candidate_dataset_refined.csv' and 'member_dataset_refined.csv' are in the current directory.")
            return False
        except Exception as e:
            print(f"❌ Unexpected error loading data: {e}")
            return False
    
    def get_candidate_ids_from_user(self):
        """Get candidate IDs from user input."""
        candidate_ids = []
        print("\n🔍 Enter Candidate IDs (press Enter without typing anything to finish):")
        print("You can enter as many candidate IDs as you want, one per line.")
        
        while True:
            candidate_id = input("Enter Candidate ID (or press Enter to finish): ").strip()
            if not candidate_id:
                break
            candidate_ids.append(candidate_id)
            print(f"   Added: {candidate_id}")
        
        if not candidate_ids:
            print("❌ No candidate IDs provided.")
            return None
        
        print(f"\n✅ Total candidate IDs entered: {len(candidate_ids)}")
        return candidate_ids
    
    def validate_candidate_ids(self, candidate_ids):
        """Validate that the provided candidate IDs exist in the dataset."""
        if self.candidates_df is None:
            print("❌ Dataset not loaded. Please load data first.")
            return []
        
        # Check which column contains candidate IDs
        id_column = None
        for col in ['Candidate_ID', 'candidate_id', 'ID', 'id']:
            if col in self.candidates_df.columns:
                id_column = col
                break
        
        if id_column is None:
            print("❌ Could not find candidate ID column in dataset.")
            print(f"Available columns: {list(self.candidates_df.columns)}")
            return []
        
        valid_ids = []
        invalid_ids = []
        
        for candidate_id in candidate_ids:
            # Try both string and numeric matching
            if (self.candidates_df[id_column].astype(str) == str(candidate_id)).any():
                valid_ids.append(candidate_id)
            else:
                invalid_ids.append(candidate_id)
        
        if invalid_ids:
            print(f"⚠️  Invalid candidate IDs: {invalid_ids}")
        
        if valid_ids:
            print(f"✅ Valid candidate IDs: {valid_ids}")
        else:
            print("❌ No valid candidate IDs found.")
        
        return valid_ids, id_column
    
    def merge_candidates(self, candidate_ids, id_column):
        """Merge multiple candidates into a single candidate profile."""
        # Get the candidate records
        candidates_to_merge = self.candidates_df[
            self.candidates_df[id_column].astype(str).isin([str(cid) for cid in candidate_ids])
        ]
        
        if candidates_to_merge.empty:
            print("❌ No candidates found to merge.")
            return None
        
        print(f"\n🔄 Merging {len(candidates_to_merge)} candidates...")
        
        # Create merged candidate profile
        merged_data = {}
        
        # Merge strategies for different fields
        self._merge_skills(candidates_to_merge, merged_data)
        self._merge_experience(candidates_to_merge, merged_data)
        self._merge_department(candidates_to_merge, merged_data)
        self._merge_qualification(candidates_to_merge, merged_data)
        self._merge_other_fields(candidates_to_merge, merged_data)
        
        # Create a merged candidate ID
        merged_data['Candidate_ID'] = f"MERGED_{'_'.join(map(str, candidate_ids))}"
        merged_data['Name'] = f"Merged_Candidate_{'_'.join(map(str, candidate_ids))}"
        
        print("✅ Candidate profiles merged successfully!")
        self._display_merged_profile(merged_data)
        
        return merged_data
    
    def _merge_skills(self, candidates, merged_data):
        """Merge skills from all candidates."""
        all_skills = []
        skill_columns = ['Skills', 'skills', 'Expertise_Areas', 'expertise_areas']
        
        for col in skill_columns:
            if col in candidates.columns:
                for skills in candidates[col].fillna(''):
                    if skills:
                        # Split skills by common separators
                        skill_list = [s.strip().lower() for s in str(skills).replace(',', ' ').replace(';', ' ').replace('/', ' ').split()]
                        all_skills.extend(skill_list)
                break
        
        # Remove duplicates and empty strings
        unique_skills = list(set([skill for skill in all_skills if skill and skill.strip()]))
        merged_skills = ', '.join(unique_skills)
        
        merged_data['Skills'] = merged_skills
        merged_data['Refined_Profile_Tokens'] = ' '.join(unique_skills)
        print(f"   📝 Merged {len(unique_skills)} unique skills")
    
    def _merge_experience(self, candidates, merged_data):
        """Merge experience - take the maximum experience."""
        exp_columns = ['Years_Of_Work_Experience', 'Experience', 'years_of_experience']
        experience_values = []
        
        for col in exp_columns:
            if col in candidates.columns:
                exp_vals = candidates[col].fillna(0).astype(float)
                experience_values.extend(exp_vals.tolist())
                break
        
        if experience_values:
            max_experience = max(experience_values)
            avg_experience = sum(experience_values) / len(experience_values)
            merged_data['Years_Of_Work_Experience'] = max_experience
            print(f"   💼 Experience: {max_experience} years (max), {avg_experience:.1f} years (avg)")
        else:
            merged_data['Years_Of_Work_Experience'] = 0
    
    def _merge_department(self, candidates, merged_data):
        """Merge department - use most common or combine."""
        dept_columns = ['Department_Applied', 'Department', 'department']
        departments = []
        
        for col in dept_columns:
            if col in candidates.columns:
                depts = candidates[col].fillna('').astype(str)
                departments.extend([d.strip() for d in depts if d.strip()])
                break
        
        if departments:
            # Use most common department
            dept_counter = Counter(departments)
            most_common_dept = dept_counter.most_common(1)[0][0]
            merged_data['Department_Applied'] = most_common_dept
            print(f"   🏢 Department: {most_common_dept}")
        else:
            merged_data['Department_Applied'] = 'Unknown'
    
    def _merge_qualification(self, candidates, merged_data):
        """Merge qualifications - take the highest."""
        qual_columns = ['Highgest_Education_Qualification', 'Education', 'qualification']
        qualifications = []
        
        for col in qual_columns:
            if col in candidates.columns:
                quals = candidates[col].fillna('').astype(str)
                qualifications.extend([q.strip() for q in quals if q.strip()])
                break
        
        if qualifications:
            # Define qualification hierarchy (highest to lowest)
            qual_hierarchy = ['phd', 'doctorate', 'mtech', 'msc', 'master', 'btech', 'bsc', 'bachelor', 'diploma']
            
            highest_qual = 'Unknown'
            for qual_level in qual_hierarchy:
                for qual in qualifications:
                    if qual_level in qual.lower():
                        highest_qual = qual
                        break
                if highest_qual != 'Unknown':
                    break
            
            merged_data['Highgest_Education_Qualification'] = highest_qual
            print(f"   🎓 Qualification: {highest_qual}")
        else:
            merged_data['Highgest_Education_Qualification'] = 'Unknown'
    
    def _merge_other_fields(self, candidates, merged_data):
        """Merge other fields with default values."""
        # Set default values for other required fields
        merged_data['Job_Level_Applied'] = candidates['Job_Level_Applied'].fillna('Unknown').iloc[0] if 'Job_Level_Applied' in candidates.columns else 'Unknown'
        merged_data['City'] = candidates['City'].fillna('Unknown').iloc[0] if 'City' in candidates.columns else 'Unknown'
        merged_data['State'] = candidates['State'].fillna('Unknown').iloc[0] if 'State' in candidates.columns else 'Unknown'
        
        # Add any other required fields that might be needed
        for col in candidates.columns:
            if col not in merged_data:
                merged_data[col] = candidates[col].fillna('Unknown').iloc[0]
    
    def _display_merged_profile(self, merged_data):
        """Display the merged candidate profile."""
        print("\n📋 Merged Candidate Profile:")
        print("=" * 50)
        print(f"Candidate ID: {merged_data.get('Candidate_ID', 'N/A')}")
        print(f"Skills: {merged_data.get('Skills', 'N/A')[:100]}{'...' if len(str(merged_data.get('Skills', ''))) > 100 else ''}")
        print(f"Experience: {merged_data.get('Years_Of_Work_Experience', 'N/A')} years")
        print(f"Department: {merged_data.get('Department_Applied', 'N/A')}")
        print(f"Qualification: {merged_data.get('Highgest_Education_Qualification', 'N/A')}")
        print("=" * 50)
    
    def find_top_members(self, merged_candidate_data, top_n=10):
        """Find top N matching members for the merged candidate."""
        print(f"\n🔍 Finding top {top_n} matching members...")
        
        # Create a temporary candidate DataFrame with the merged candidate
        temp_candidate_df = pd.DataFrame([merged_candidate_data])
        
        # Modify the matching system to use our temporary candidate
        original_candidates_df = self.matching_system.candidates_df
        self.matching_system.candidates_df = temp_candidate_df
        
        # Load member data into the matching system
        self.matching_system.members_df = self.members_df
        
        # Preprocess the merged candidate data
        self.matching_system.candidates_df['Refined_Profile_Tokens'] = self.matching_system.candidates_df['Skills'].fillna('').apply(
            lambda x: ' '.join([s.strip().lower() for s in str(x).replace(',', ' ').split() if s.strip()])
        )
        
        # Calculate suitability scores
        results_df = self.matching_system.calculate_suitability_scores(force_recompute=True)
        
        # Restore original candidates DataFrame
        self.matching_system.candidates_df = original_candidates_df
        
        # Get top N matches
        top_matches = results_df.nlargest(top_n, 'Suitability_Score')
        
        return top_matches
    
    def display_results(self, top_matches):
        """Display the top matching results."""
        print(f"\n🏆 TOP {len(top_matches)} MATCHING MEMBERS")
        print("=" * 80)
        
        for idx, (_, match) in enumerate(top_matches.iterrows(), 1):
            print(f"\nRank #{idx}")
            print(f"Member ID: {match.get('Member_ID', 'N/A')}")
            print(f"Name: {match.get('Member_Name', 'N/A')}")
            print(f"Department: {match.get('Member_Department', 'N/A')}")
            print(f"Designation: {match.get('Member_Designation', 'N/A')}")
            print(f"Expertise: {match.get('Member_Expertise', 'N/A')[:100]}{'...' if len(str(match.get('Member_Expertise', ''))) > 100 else ''}")
            print(f"Experience: {match.get('Member_Experience', 'N/A')} years")
            print(f"Availability: {match.get('Member_Availability', 'N/A')}")
            print(f"City: {match.get('Member_City', 'N/A')}")
            print(f"Suitability Score: {match.get('Suitability_Score', 0):.4f} ({match.get('Suitability_Percentage', 0):.2f}%)")
            print("-" * 80)
    
    def save_results(self, top_matches, filename='program1_results.csv'):
        """Save results to CSV file."""
        try:
            output_path = os.path.join('data/results', filename)
            top_matches.to_csv(output_path, index=False)
            print(f"\n💾 Results saved to: {output_path}")
            return True
        except Exception as e:
            print(f"❌ Error saving results: {e}")
            return False
    
    def run(self):
        """Main execution method."""
        print("🚀 CANDIDATE MERGING AND MATCHING SYSTEM")
        print("=" * 60)
        
        # Load data
        if not self.load_data():
            return False
        
        # Get candidate IDs from user
        candidate_ids = self.get_candidate_ids_from_user()
        if not candidate_ids:
            return False
        
        # Validate candidate IDs
        valid_ids, id_column = self.validate_candidate_ids(candidate_ids)
        if not valid_ids:
            return False
        
        # Merge candidates
        merged_candidate = self.merge_candidates(valid_ids, id_column)
        if not merged_candidate:
            return False
        
        # Find top matching members
        try:
            top_matches = self.find_top_members(merged_candidate, top_n=10)
            
            if top_matches.empty:
                print("❌ No matching members found.")
                return False
            
            # Display results
            self.display_results(top_matches)
            
            # Save results
            self.save_results(top_matches)
            
            print("\n✅ Process completed successfully!")
            return True
            
        except Exception as e:
            print(f"❌ Error during matching process: {e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """Main function to run the program."""
    try:
        # Create and run the candidate merging system
        cms = CandidateMergingSystem()
        cms.run()
        
    except KeyboardInterrupt:
        print("\n\n⏹️  Program interrupted by user.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()