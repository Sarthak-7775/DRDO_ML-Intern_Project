# DRDO Intern Project

## Project Overview

This project processes and analyzes candidate and member datasets using NLP (NLTK), clustering, and advanced hybrid matching algorithms. It includes data cleaning, expertise extraction, vectorization, clustering (fuzzy c-means, k-means), and model comparison using TF-IDF, fuzzy matching, and graph-based (Node2Vec) embeddings. The system is optimized for graph-based matching as the dominant contributor, using precomputed static similarity data for speed and reproducibility.

---

## Folder Structure

```
Intern_Project_DRDO/
├── member_dataset_raw.csv            # Raw member data
├── member_dataset_refined.csv        # Processed/refined member data
├── candidate_dataset_raw.csv         # Raw candidate data
├── candidate_dataset_refined.csv     # Processed/refined candidate data
├── dataproc.py                      # Main data processing script for members
├── dataproc_candidates.py           # Candidate-specific data processing
├── tf_idf.py                        # TF-IDF matcher implementation
├── fuzzy_enhancement.py             # Fuzzy string matching implementation
├── graph_vectorization.py           # Graph-based (Node2Vec) vectorization and similarity
├── graph_similarity_store.py        # Loads/saves static graph similarity matrices
├── graph_similarity_store.ipynb     # Jupyter notebook for graph similarity computation/storage
├── graph_similarity.csv             # Precomputed graph similarity (CSV)
├── graph_similarity.npy             # Precomputed graph similarity (NumPy)
├── hybrid_scoring.py                # Hybrid scoring system (TF-IDF, Fuzzy, Graph)
├── complete_matching_system.py      # Full pipeline: loads data, runs all models, outputs results
├── temp.txt                         # Project notes and TODOs
├── nltk_data/                       # Local NLTK resources (see below)
└── ...
```

---

## Dependencies

- Python 3.8+
- pandas
- nltk
- scikit-learn
- numpy
- networkx
- node2vec
- fuzzywuzzy
- python-Levenshtein (optional, for faster fuzzywuzzy)

### Install dependencies

```sh
pip3 install pandas nltk scikit-learn numpy networkx node2vec fuzzywuzzy python-Levenshtein
```

---

## NLTK Data

The following NLTK resources are required and are stored locally in `nltk_data/` for portability:
- punkt
- stopwords
- wordnet

They are downloaded to the local `nltk_data/` folder by the script if not already present.

---

## Scripts & Models

- **dataproc.py**: Processes member CSV, extracts/prioritizes keywords, outputs refined CSV.
- **dataproc_candidates.py**: Processes candidate CSV, extracts/prioritizes keywords, outputs refined CSV.
- **tf_idf.py**: Implements TF-IDF based skill matching.
- **fuzzy_enhancement.py**: Adds fuzzy string matching for skill variations.
- **graph_vectorization.py**: Builds a skill co-occurrence graph and computes Node2Vec embeddings for semantic similarity.
- **graph_similarity_store.py**: Loads and saves precomputed graph similarity matrices (never recomputes during normal runs).
- **hybrid_scoring.py**: Combines TF-IDF, fuzzy, and graph scores with experience and availability bonuses.
- **complete_matching_system.py**: Orchestrates the full matching pipeline, outputs detailed results, and allows configuration of model weights (with graph-based matching as the dominant contributor).
- **graph_similarity_store.ipynb**: Jupyter notebook for graph similarity computation and storage (run only for updates, not during normal matching).
- **temp.txt**: Project notes, research plan, and TODOs.

---

## Optimization & Model Contributions

- The matching system is optimized for graph-based (Node2Vec) similarity, which is set as the dominant contributor (typically 70% weight) in the hybrid scoring.
- TF-IDF and fuzzy matching are included for keyword and variation handling, but contribute less to the final score.
- All model weights are configurable in `complete_matching_system.py`.
- The pipeline outputs detailed score breakdowns for each member-candidate pair, including individual model contributions.
- All graph similarity is loaded from static files (`graph_similarity.csv`/`.npy`) for speed and reproducibility. No recomputation occurs during normal runs.

---

## Progress Log

- **[x]** Candidate and member datasets loaded and cleaned.
- **[x]** NLP pipeline for tokenization, stopword removal, and lemmatization implemented.
- **[x]** Expertise area prioritization and top-N keyword extraction.
- **[x]** CSV output with refined descriptions.
- **[x]** TF-IDF, fuzzy, and graph-based similarity models implemented.
- **[x]** Hybrid scoring system with configurable weights.
- **[x]** Full matching pipeline with detailed reporting and CSV export.
- **[x]** Static graph similarity loading integrated (no recomputation in main pipeline).
- **[ ]** Fuzzy C-means / K-means clustering — *planned*
- **[ ]** Search for alternative/better models — *planned*
- **[ ]** Output generation and static data compilation — *planned*
- **[ ]** Some issues remain with column names and error handling — *to be fixed*

---

## Usage

1. Place your raw datasets as `member_dataset_raw.csv` and `candidate_dataset_raw.csv` in the folder.
2. Run the data processing scripts:
   ```sh
   python3 dataproc.py
   python3 dataproc_candidates.py
   ```
3. Run the complete matching system:
   ```sh
   python3 complete_matching_system.py
   ```
4. Check the output in the console and in the exported CSV file.

---

## Graph-Based Matching Example

- Finds the member-candidate pair with the highest graph similarity (using precomputed data).
- Outputs a DataFrame of all member-candidate similarities.
- Shows similarity of all members with the first candidate for quick inspection.

See `graph_vectorization.py` and `graph_similarity_store.py` for the implementation and static data loading.

---

## Notes

- All NLTK data is stored locally in `nltk_data/` for portability.
- For clustering and advanced ML, ensure `scikit-learn` and `numpy` are installed.
- See `temp.txt` for the current research and implementation plan:
  - Candidate dataset
  - Vectorization (vector graph dictionary)
  - Fuzzy C-means (K-means clustering)
  - Model comparison and matching
  - Search for alternative models
  - Output and static data compilation
- Some issues remain with column names and error handling; these will be addressed in future updates.

---

*Last updated: June 2025*