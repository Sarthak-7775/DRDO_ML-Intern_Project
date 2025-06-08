import pandas as pd
import numpy as np
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class FuzzyCandidateMemberMatcher:
    """
    Complete Fuzzy C-Means inspired matching system for finding the most suitable 
    10 members for each candidate based on multiple criteria.
    
    Department Compatibility (30%): Exact department match scores 1.0, partial match scores 0.7, different departments score 0.2 

Skills Similarity (35%): Uses Jaccard similarity coefficient between candidate and member skill sets 

Experience Compatibility (15%): Normalized difference in years of experience, with closer experience levels scoring higher 

Member Availability (10%): Available members score 1.0, unavailable members score 0.3 

Qualification Compatibility (10%): Matches educational qualifications with preference for advanced degrees
    """
    
    def __init__(self, candidates_file, members_file):
        self.candidates_df = pd.read_csv(candidates_file)
        self.members_df = pd.read_csv(members_file)
        self.results = []
        self.stats = {}
        
        print(f"🚀 Enhanced Fuzzy C-Means Matcher Initialized")
        print(f"📊 Candidates loaded: {len(self.candidates_df)}")
        print(f"👥 Members loaded: {len(self.members_df)}")
        print(f"📁 Excel export functionality: ENABLED")
    
    def calculate_fuzzy_membership(self, candidate, member):
        """
        Calculate fuzzy membership score between candidate and member using 
        weighted multi-criteria approach
        
        Criteria weights:
        - Department compatibility: 30%
        - Skills similarity: 35% 
        - Experience compatibility: 15%
        - Member availability: 10%
        - Qualification compatibility: 10%
        """
        score = 0.0
        
        # 1. Department compatibility (30% weight)
        if candidate['Department_Applied'] == member['Department']:
            dept_score = 1.0
        elif any(word in member['Department'].lower() for word in candidate['Department_Applied'].lower().split()):
            dept_score = 0.7
        else:
            dept_score = 0.2
        score += 0.30 * dept_score
        
        # 2. Skills similarity (35% weight)
        cand_skills = set(skill.strip().lower() for skill in str(candidate['Skills']).split(','))
        mem_skills = set(skill.strip().lower() for skill in str(member['Expertise_Areas']).split(','))
        
        common_skills = cand_skills & mem_skills
        all_skills = cand_skills | mem_skills
        skills_score = len(common_skills) / len(all_skills) if all_skills else 0
        score += 0.35 * skills_score
        
        # 3. Experience compatibility (15% weight)
        exp_diff = abs(candidate['Years_Of_Work_Experience'] - member['Years_of_Experience'])
        exp_score = max(0, 1 - exp_diff / 25)  # Normalize by 25 years
        score += 0.15 * exp_score
        
        # 4. Member availability (10% weight)
        avail_score = 1.0 if member['Availability_Status'] == 'Available' else 0.3
        score += 0.10 * avail_score
        
        # 5. Qualification compatibility (10% weight)
        if candidate['Highgest_Education_Qualification'] == member['Highest_Qualification']:
            qual_score = 1.0
        elif any(q in member['Highest_Qualification'] for q in ['PhD', 'MTech', 'MSc']):
            qual_score = 0.8
        else:
            qual_score = 0.5
        score += 0.10 * qual_score
        
        return round(score, 4)
    
    def find_matches_for_candidate(self, candidate):
        """Find top 10 suitable members for a single candidate"""
        member_scores = []
        
        # Calculate fuzzy membership scores with all members
        for _, member in self.members_df.iterrows():
            fuzzy_score = self.calculate_fuzzy_membership(candidate, member)
            
            member_scores.append({
                'Member_ID': member['EmpID'],
                'Member_Name': member['Name'],
                'Department': member['Department'],
                'Designation': member['Designation'],
                'Expertise_Areas': member['Expertise_Areas'],
                'Years_of_Experience': member['Years_of_Experience'],
                'Availability_Status': member['Availability_Status'],
                'City': member['City'],
                'Email': member['Email'],
                'Fuzzy_Membership_Score': fuzzy_score
            })
        
        # Sort by fuzzy score (descending) and get top 10
        member_scores.sort(key=lambda x: x['Fuzzy_Membership_Score'], reverse=True)
        top_10_members = member_scores[:10]
        
        # Normalize scores and add rankings
        max_score = top_10_members[0]['Fuzzy_Membership_Score'] if top_10_members else 1.0
        for i, member in enumerate(top_10_members):
            normalized_score = member['Fuzzy_Membership_Score'] / max_score if max_score > 0 else 0
            member['Normalized_Fuzzy_Score'] = round(normalized_score, 4)
            member['Rank'] = i + 1
        
        return {
            'Candidate_ID': candidate['Candidate_ID'],
            'Candidate_Name': candidate['Name'],
            'Department_Applied': candidate['Department_Applied'],
            'Current_Profession': candidate['Current_Profession'],
            'Skills': candidate['Skills'],
            'Years_of_Experience': candidate['Years_Of_Work_Experience'],
            'Technical_Test_Score': candidate['Technical_Test_Score'],
            'City': candidate['City'],
            'Top_10_Members': top_10_members,
            'Best_Match_Score': top_10_members[0]['Fuzzy_Membership_Score'] if top_10_members else 0
        }
    
    def process_all_candidates(self, batch_size=50):
        """Process all candidates using fuzzy c-means matching"""
        print("🔄 Starting fuzzy c-means matching for all candidates...")
        start_time = datetime.now()
        
        # Initialize statistics
        self.stats = {
            'total_candidates_processed': 0,
            'avg_similarity_score': 0,
            'department_distribution': {},
            'processing_time': 0,
            'availability_stats': {'Available': 0, 'Not Available': 0}
        }
        
        # Process candidates in batches
        total_batches = (len(self.candidates_df) + batch_size - 1) // batch_size
        
        for batch_num in range(total_batches):
            start_idx = batch_num * batch_size
            end_idx = min(start_idx + batch_size, len(self.candidates_df))
            batch_candidates = self.candidates_df.iloc[start_idx:end_idx]
            
            print(f"📋 Processing Batch {batch_num + 1}/{total_batches} "
                  f"(Candidates {start_idx + 1}-{end_idx})")
            
            for _, candidate in batch_candidates.iterrows():
                # Find matches for this candidate
                candidate_result = self.find_matches_for_candidate(candidate)
                self.results.append(candidate_result)
                
                # Update statistics
                self.stats['total_candidates_processed'] += 1
                dept = candidate['Department_Applied']
                
                if dept not in self.stats['department_distribution']:
                    self.stats['department_distribution'][dept] = 0
                self.stats['department_distribution'][dept] += 1
                
                # Count availability of top matches
                for member in candidate_result['Top_10_Members']:
                    if member['Availability_Status'] == 'Available':
                        self.stats['availability_stats']['Available'] += 1
                    else:
                        self.stats['availability_stats']['Not Available'] += 1
        
        # Calculate final statistics
        end_time = datetime.now()
        self.stats['processing_time'] = (end_time - start_time).total_seconds()
        
        all_scores = [result['Best_Match_Score'] for result in self.results]
        self.stats['avg_similarity_score'] = round(np.mean(all_scores), 4)
        
        print("✅ Fuzzy c-means matching completed!")
        return self.results, self.stats
    
    def save_results_to_csv(self, filename='fuzzy_matching_results.csv'):
        """Save detailed results to CSV file"""
        results_data = []
        
        for result in self.results:
            candidate_base = {
                'Candidate_ID': result['Candidate_ID'],
                'Candidate_Name': result['Candidate_Name'],
                'Department_Applied': result['Department_Applied'],
                'Current_Profession': result['Current_Profession'],
                'Candidate_Skills': result['Skills'],
                'Candidate_Experience': result['Years_of_Experience'],
                'Candidate_City': result['City'],
                'Best_Match_Score': result['Best_Match_Score']
            }
            
            for member in result['Top_10_Members']:
                row = candidate_base.copy()
                row.update({
                    'Member_Rank': member['Rank'],
                    'Member_ID': member['Member_ID'],
                    'Member_Name': member['Member_Name'],
                    'Member_Department': member['Department'],
                    'Member_Designation': member['Designation'],
                    'Member_Expertise': member['Expertise_Areas'],
                    'Member_Experience': member['Years_of_Experience'],
                    'Member_Availability': member['Availability_Status'],
                    'Member_City': member['City'],
                    'Member_Email': member['Email'],
                    'Fuzzy_Membership_Score': member['Fuzzy_Membership_Score'],
                    'Normalized_Fuzzy_Score': member['Normalized_Fuzzy_Score']
                })
                results_data.append(row)
        
        results_df = pd.DataFrame(results_data)
        results_df.to_csv(filename, index=False)
        
        print(f"💾 Results saved to CSV: '{filename}'")
        print(f"📊 Total records: {len(results_data)}")
        return results_df

    def save_results_to_excel(self, filename='fuzzy_matching_results.xlsx'):
        """
        Save detailed results to Excel file with multiple sheets and formatting
        Fixed version with proper error handling
        """
        print(f"📊 Preparing Excel export...")
        
        # Prepare detailed results data
        detailed_results = []
        summary_results = []
        
        for result in self.results:
            candidate_base = {
                'Candidate_ID': result['Candidate_ID'],
                'Candidate_Name': result['Candidate_Name'],
                'Department_Applied': result['Department_Applied'],
                'Current_Profession': result['Current_Profession'],
                'Candidate_Skills': result['Skills'],
                'Candidate_Experience': result['Years_of_Experience'],
                'Candidate_City': result['City'],
                'Best_Match_Score': result['Best_Match_Score']
            }
            
            # Add to summary (one row per candidate with best match info)
            best_match = result['Top_10_Members'][0] if result['Top_10_Members'] else {}
            summary_row = candidate_base.copy()
            summary_row.update({
                'Best_Match_ID': best_match.get('Member_ID', ''),
                'Best_Match_Name': best_match.get('Member_Name', ''),
                'Best_Match_Department': best_match.get('Department', ''),
                'Best_Match_Designation': best_match.get('Designation', ''),
                'Best_Match_Availability': best_match.get('Availability_Status', ''),
                'Best_Match_Experience': best_match.get('Years_of_Experience', ''),
                'Best_Match_City': best_match.get('City', '')
            })
            summary_results.append(summary_row)
            
            # Add to detailed results (all top 10 matches)
            for member in result['Top_10_Members']:
                row = candidate_base.copy()
                row.update({
                    'Member_Rank': member['Rank'],
                    'Member_ID': member['Member_ID'],
                    'Member_Name': member['Member_Name'],
                    'Member_Department': member['Department'],
                    'Member_Designation': member['Designation'],
                    'Member_Expertise': member['Expertise_Areas'],
                    'Member_Experience': member['Years_of_Experience'],
                    'Member_Availability': member['Availability_Status'],
                    'Member_City': member['City'],
                    'Member_Email': member['Email'],
                    'Fuzzy_Membership_Score': member['Fuzzy_Membership_Score'],
                    'Normalized_Fuzzy_Score': member['Normalized_Fuzzy_Score']
                })
                detailed_results.append(row)
        
        # Create DataFrames
        detailed_df = pd.DataFrame(detailed_results)
        summary_df = pd.DataFrame(summary_results)
        
        # Create statistics DataFrame
        stats_data = []
        stats_data.append(['Metric', 'Value'])
        stats_data.append(['Total Candidates Processed', self.stats['total_candidates_processed']])
        stats_data.append(['Processing Time (seconds)', round(self.stats['processing_time'], 2)])
        stats_data.append(['Average Best Match Score', self.stats['avg_similarity_score']])
        stats_data.append(['Total Members Available', len(self.members_df)])
        stats_data.append(['', ''])  # Empty row
        stats_data.append(['Department Distribution', ''])
        for dept, count in self.stats['department_distribution'].items():
            stats_data.append([dept, count])
        stats_data.append(['', ''])  # Empty row
        stats_data.append(['Member Availability in Top Matches', ''])
        total_matches = sum(self.stats['availability_stats'].values())
        for status, count in self.stats['availability_stats'].items():
            percentage = (count / total_matches * 100) if total_matches > 0 else 0
            stats_data.append([f'{status}', f'{count} ({percentage:.1f}%)'])
        
        stats_df = pd.DataFrame(stats_data)
        
        # Try different Excel engines with proper error handling
        excel_engines = ['openpyxl', 'xlsxwriter', None]
        success = False
        
        for engine in excel_engines:
            try:
                if engine == 'openpyxl':
                    # Use openpyxl with advanced formatting
                    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                        detailed_df.to_excel(writer, sheet_name='Detailed_Results', index=False)
                        summary_df.to_excel(writer, sheet_name='Summary_Results', index=False)
                        stats_df.to_excel(writer, sheet_name='Statistics', index=False, header=False)
                        
                        # Try to auto-adjust column widths
                        try:
                            workbook = writer.book
                            for sheet_name in ['Detailed_Results', 'Summary_Results']:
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
                        except Exception as e:
                            print(f"⚠️  Column formatting skipped: {e}")
                    
                    print(f"✅ Excel file created with openpyxl: '{filename}'")
                    success = True
                    break
                    
                elif engine == 'xlsxwriter':
                    # Use xlsxwriter as fallback
                    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
                        detailed_df.to_excel(writer, sheet_name='Detailed_Results', index=False)
                        summary_df.to_excel(writer, sheet_name='Summary_Results', index=False)
                        stats_df.to_excel(writer, sheet_name='Statistics', index=False, header=False)
                    
                    print(f"✅ Excel file created with xlsxwriter: '{filename}'")
                    success = True
                    break
                    
                else:
                    # Basic pandas Excel export
                    with pd.ExcelWriter(filename) as writer:
                        detailed_df.to_excel(writer, sheet_name='Detailed_Results', index=False)
                        summary_df.to_excel(writer, sheet_name='Summary_Results', index=False)
                        stats_df.to_excel(writer, sheet_name='Statistics', index=False, header=False)
                    
                    print(f"✅ Excel file created (basic): '{filename}'")
                    success = True
                    break
                    
            except ImportError as e:
                print(f"⚠️  Engine '{engine}' not available: {e}")
                continue
            except Exception as e:
                print(f"❌ Error with engine '{engine}': {e}")
                continue
        
        if not success:
            print(f"❌ Failed to create Excel file with all engines")
            return None, None, None
        
        print(f"📊 Excel file contains {len(detailed_results)} detailed records")
        print(f"📋 Sheets created: Detailed_Results, Summary_Results, Statistics")
        
        return detailed_df, summary_df, stats_df
    
    def display_summary(self):
        """Display comprehensive summary of matching results"""
        print("\n" + "="*80)
        print("📊 FUZZY C-MEANS MATCHING SYSTEM - COMPREHENSIVE SUMMARY")
        print("="*80)
        
        print(f"✅ Total Candidates Processed: {self.stats['total_candidates_processed']}")
        print(f"⏱️  Processing Time: {self.stats['processing_time']:.2f} seconds")
        print(f"📈 Average Best Match Score: {self.stats['avg_similarity_score']}")
        
        print(f"\n🏢 Department-wise Candidate Distribution:")
        for dept, count in self.stats['department_distribution'].items():
            print(f"   • {dept}: {count} candidates")
        
        print(f"\n👥 Member Availability in Top Matches:")
        total_matches = sum(self.stats['availability_stats'].values())
        for status, count in self.stats['availability_stats'].items():
            percentage = (count / total_matches * 100) if total_matches > 0 else 0
            print(f"   • {status}: {count} ({percentage:.1f}%)")
    
    def display_sample_results(self, num_candidates=3):
        """Display sample matching results"""
        print(f"\n🎯 SAMPLE RESULTS - TOP 5 MATCHES FOR {num_candidates} CANDIDATES:")
        print("-" * 80)
        
        for i, result in enumerate(self.results[:num_candidates]):
            print(f"\n📋 Candidate {i+1}: {result['Candidate_Name']} "
                  f"({result['Department_Applied']})")
            print(f"   Skills: {result['Skills']}")
            print(f"   Experience: {result['Years_of_Experience']} years")
            print("   🎯 Top 5 Matches:")
            
            for member in result['Top_10_Members'][:5]:
                print(f"      {member['Rank']}. {member['Member_Name']} "
                      f"({member['Member_ID']}) - {member['Department']}")
                print(f"         Score: {member['Fuzzy_Membership_Score']} | "
                      f"Availability: {member['Availability_Status']}")


def main():
    """
    Main execution function with enhanced error handling
    """
    print("🚀 ENHANCED FUZZY C-MEANS MATCHING SYSTEM")
    print("=" * 60)
    print("✨ Features: CSV Export + Excel Export with Multiple Sheets")
    print("=" * 60)
    
    try:
        # Initialize the enhanced fuzzy matching system
        matcher = FuzzyCandidateMemberMatcher(
            candidates_file='candidate_dataset_refined.csv',
            members_file='member_dataset_refined.csv'
        )
        
        # Process candidates (for demo, using first 10 - remove head(10) for full processing)
        print(f"\n🎯 Processing candidates...")
        
        # For demonstration, process first 10 candidates
        # Remove the next line to process all candidates
        matcher.candidates_df = matcher.candidates_df.head(10)
        
        # Process candidates
        results, stats = matcher.process_all_candidates(batch_size=50)
        
        # Save results in both CSV and Excel formats
        print(f"\n💾 Saving results in multiple formats...")
        
        # Save to CSV
        csv_df = matcher.save_results_to_csv('c_means_fuzzy_matching_results.csv')
        
        # Save to Excel with multiple sheets
        try:
            detailed_df, summary_df, stats_df = matcher.save_results_to_excel('fuzzy_matching_results.xlsx')
            excel_success = True
        except Exception as e:
            print(f"⚠️  Excel export failed: {e}")
            print("📊 CSV file created successfully - you can convert it to Excel manually")
            excel_success = False
        
        # Display comprehensive summary
        matcher.display_summary()
        
        # Display sample results
        matcher.display_sample_results(num_candidates=3)
        
        print(f"\n🎉 Enhanced Fuzzy C-Means System Completed Successfully!")
        print(f"📁 Files Generated:")
        print(f"   • fuzzy_matching_results.csv (detailed results)")
        if excel_success:
            print(f"   • fuzzy_matching_results.xlsx (Excel with 3 sheets)")
            print(f"\n📊 Excel Sheets:")
            print(f"   • Detailed_Results: All candidate-member pairs with scores")
            print(f"   • Summary_Results: Best match for each candidate")
            print(f"   • Statistics: Processing stats and distributions")
        
        return matcher
        
    except FileNotFoundError as e:
        print(f"❌ File not found: {e}")
        print("📝 Please ensure the CSV files are in the correct location:")
        print("   • candidate_dataset_refined.csv")
        print("   • member_dataset_refined.csv")
        return None
        
    except Exception as e:
        print(f"❌ Error occurred: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Execute the enhanced system
    print("🔄 Starting Enhanced Fuzzy C-Means System...")
    matcher = main()
    
    if matcher:
        print("\n✨ System completed successfully!")
        print("📋 You can now open the generated files to view the results.")
    else:
        print("\n❌ System encountered an error. Please check the error messages above.")