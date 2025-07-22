import pandas as pd

def load_your_data():
    members_df = pd.read_csv('data/processed/member_dataset_refined.csv')
    candidates_df = pd.read_csv('data/processed/candidate_dataset_refined.csv')
    return members_df, candidates_df


members_df, candidates_df = load_your_data()


print(members_df.head())
print(candidates_df.head())