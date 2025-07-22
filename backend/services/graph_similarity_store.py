import numpy as np
import pandas as pd
from tqdm import tqdm

# Save the graph similarity matrix to a .npy file and DataFrame to CSV

def save_graph_similarity(graph_similarity, members_df, candidates_df, npy_path='data/similarity/graph_similarity.npy', csv_path='data/similarity/graph_similarity.csv'):
    np.save(npy_path, graph_similarity)
    member_names = members_df['Name'] if 'Name' in members_df.columns else members_df.index.astype(str)
    candidate_names = candidates_df['Name'] if 'Name' in candidates_df.columns else candidates_df.index.astype(str)
    sim_df = pd.DataFrame(index=member_names, columns=candidate_names)
    total = graph_similarity.shape[0] * graph_similarity.shape[1]
    print(f"Saving graph similarity DataFrame to CSV with progress bar ({graph_similarity.shape[0]} members x {graph_similarity.shape[1]} candidates)...")
    with tqdm(total=total, desc="Save GraphSim CSV", ncols=80) as pbar:
        for i, member in enumerate(member_names):
            for j, candidate in enumerate(candidate_names):
                sim_df.iloc[i, j] = graph_similarity[i, j]
                pbar.update(1)
    sim_df.to_csv(csv_path)
    print(f"Saved graph similarity matrix to {npy_path} and DataFrame to {csv_path}")

# Load the graph similarity matrix from .npy file and DataFrame from CSV

def load_graph_similarity(npy_path='data/similarity/graph_similarity.npy', csv_path='data/similarity/graph_similarity.csv'):
    graph_similarity = np.load(npy_path)
    sim_df = pd.read_csv(csv_path, index_col=0)
    print(f"Loaded graph similarity matrix from {npy_path} and DataFrame from {csv_path}")
    return graph_similarity, sim_df

if __name__ == "__main__":
    # Example usage:
    # To save:
    # from graph_vectorization import graph_similarity, members_df, candidates_df
    # save_graph_similarity(graph_similarity, members_df, candidates_df)

    # To load:
    graph_similarity, sim_df = load_graph_similarity()
    print("\nLoaded graph similarity DataFrame (first 5 rows):")
    print(sim_df.head())
    print("\nShape of loaded similarity matrix:", graph_similarity.shape)
    print("Max similarity in loaded matrix:", graph_similarity.max())
