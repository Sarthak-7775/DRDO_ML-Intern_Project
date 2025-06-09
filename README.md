# DRDO Intern Project

## Project Overview

This project processes and analyzes candidate and member datasets using advanced NLP, clustering, and hybrid matching algorithms. It includes:
- Data cleaning, expertise extraction, and skill normalization
- Vectorization (TF-IDF, Node2Vec graph embeddings)
- Fuzzy string matching (with synonym/weight dictionary)
- Fuzzy C-Means clustering for soft skill profile grouping
- Hybrid scoring (graph, FCM, fuzzy, TF-IDF)
- Efficient, reproducible pipeline with static graph similarity
- Output as detailed console report and CSV

---

## Folder Structure

```
Intern_Project_DRDO/
├── member_dataset_raw.csv            # Raw member data
├── member_dataset_refined.csv        # Processed/refined member data
├── candidate_dataset_raw.csv         # Raw candidate data
├── candidate_dataset_refined.csv     # Processed/refined candidate data
├── dataproc.py                      # Member data processing
├── dataproc_candidates.py           # Candidate data processing
├── tf_idf.py                        # TF-IDF matcher (now exposes IDF, feature names, etc.)
├── fuzzy_enhancement.py             # FuzzyWuzzy matching (uses skill_dicts.py)
├── skill_dicts.py                   # Central skill synonym and weight dictionary (auto-updatable)
├── update_skill_weights.py          # Script to update skill weights using TF-IDF IDF values
├── fuzzy_cmeans.py                  # Fuzzy C-Means clustering for skill vectors
├── graph_vectorization.py           # Node2Vec graph vectorization
├── graph_similarity_store.py        # Loads/saves static graph similarity matrices
├── graph_similarity_store.ipynb     # Jupyter notebook for graph similarity computation/storage
├── graph_similarity.csv             # Precomputed graph similarity (CSV)
├── graph_similarity.npy             # Precomputed graph similarity (NumPy)
├── hybrid_scoring.py                # (Legacy) hybrid scoring system
├── complete_matching_system.py      # Full pipeline: loads data, runs all models, outputs results
├── matching_results.csv             # Output: all member-candidate scores
├── final_result_all.csv              # Output: all member-candidate scores (auto-generated, gitignored)
├── final_result_top5.csv             # Output: top 5 matches per candidate (auto-generated, gitignored)
├── temp.txt                         # Project notes and TODOs
├── nltk_data/                       # Local NLTK resources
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

---

## Scripts & Models

- **dataproc.py**: Processes member CSV, extracts/prioritizes keywords, outputs refined CSV.
- **dataproc_candidates.py**: Processes candidate CSV, extracts/prioritizes keywords, outputs refined CSV.
- **tf_idf.py**: Implements TF-IDF based skill matching, exposes IDF/feature names for dynamic weighting.
- **fuzzy_enhancement.py**: Fuzzy string matching for skill variations, uses central skill_dicts.py.
- **skill_dicts.py**: Central dictionary for skill synonyms and weights (auto-updatable via update_skill_weights.py).
- **update_skill_weights.py**: Updates skill weights in skill_dicts.py using TF-IDF IDF values for data-driven fuzzy matching.
- **fuzzy_cmeans.py**: Fuzzy C-Means clustering for soft/hybrid skill profile grouping.
- **graph_vectorization.py**: Builds skill co-occurrence graph, computes Node2Vec embeddings.
- **graph_similarity_store.py**: Loads/saves precomputed graph similarity matrices (never recomputes during normal runs).
- **complete_matching_system.py**: Orchestrates the full matching pipeline, integrates all models, outputs results and CSV.
- **matching_results.csv**: Output: all member-candidate scores and details.
- **final_result_all.csv**: Output: all member-candidate scores (auto-generated, gitignored).
- **final_result_top5.csv**: Output: top 5 matches per candidate (auto-generated, gitignored).
- **temp.txt**: Project notes, research plan, and TODOs.

---

## Optimization & Model Contributions

- The matching system is optimized for graph-based (Node2Vec) similarity, which is set as the dominant contributor (60–70% weight) in the hybrid scoring.
- Fuzzy C-Means clustering is integrated for soft/hybrid skill profile matching (20% weight).
- FuzzyWuzzy (with synonym/weight dictionary) and TF-IDF are included for keyword/variation handling (combined ~20% weight).
- All model weights are configurable in `complete_matching_system.py`.
- The pipeline outputs detailed score breakdowns for each member-candidate pair, including individual model contributions.
- All graph similarity is loaded from static files (`graph_similarity.csv`/`.npy`) for speed and reproducibility. No recomputation occurs during normal runs.
- Skill weights for fuzzy matching are now data-driven and can be auto-updated from TF-IDF IDF values.

---

## Output Files and Version Control

- The files `final_result_all.csv` and `final_result_top5.csv` are now the main outputs for all results and top 5 matches, respectively. These files are auto-generated and are **excluded from version control** via `.gitignore` because they can be recomputed locally at any time.
- Do **not** commit these large result files to git. If you need to share results, use a cloud service or generate them as needed.

---

## Progress Log

- **[x]** Candidate and member datasets loaded and cleaned
- **[x]** NLP pipeline for tokenization, stopword removal, and lemmatization
- **[x]** Expertise area prioritization and top-N keyword extraction
- **[x]** CSV output with refined descriptions
- **[x]** TF-IDF, fuzzy, and graph-based similarity models implemented
- **[x]** Hybrid scoring system with configurable weights
- **[x]** Full matching pipeline with detailed reporting and CSV export
- **[x]** Static graph similarity loading integrated (no recomputation in main pipeline)
- **[x]** Fuzzy C-means clustering integrated and used in hybrid scoring
- **[x]** Skill dictionary and weights (skill_dicts.py) created and used for fuzzy matching
- **[x]** Script to update skill weights from TF-IDF IDF values (update_skill_weights.py)
- **[x]** Output generation and static data compilation (matching_results.csv)
- **[x]** All column name and error handling issues fixed
- **[x]** All demo/test code wrapped in `if __name__ == "__main__":` for import safety
- **[x]** Overall stability and efficiency improved
- **[x]** FuzzyWuzzy and TF-IDF matching refined and integrated
- **[x]** Complete-matching hybrid computation function integrated and made to work and produce output
- **[x]** Output saved as matching_results.csv and as final_result_all.csv/final_result_top5.csv
- **[x]** FuzzyCMeans added and used in hybrid scoring
- **[x]** Skill dictionary and weights added to improve fuzzywuzzy performance
- **[x]** Minor modifications for overall more stability and efficiency
- **[x]** Progress bars and user-friendly output for all major computational loops
- **[x]** Large result files excluded from git and documented
- **[ ]** More explainability and visualization features — *planned*
- **[ ]** Further domain-specific enhancements — *planned*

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
4. Check the output in the console and in `matching_results.csv`.

---

## Future Plans / TODO

- [ ] Explore and integrate alternative or improved matching models (e.g., transformer-based, domain-specific embeddings)
- [ ] Add more explainability and visualization (e.g., why a match was made, skill overlap heatmaps)
- [ ] Add more robust error handling and logging
- [ ] Make the pipeline more modular and user-configurable
- [ ] Add a web or GUI front-end for interactive use

---

*Last updated: June 9, 2025*