# DRDO Intern Project

## Project Overview

This project processes and analyzes candidate datasets using NLP (NLTK), clustering, and hybrid matching algorithms. It includes data cleaning, expertise extraction, vectorization, clustering (fuzzy c-means, k-means), and model comparison.

---

## Folder Structure

```
Intern_Project_DRDO/
├── member_dataset.csv                # Raw candidate data
├── refined_member_dataset.csv        # Processed/refined candidate data
├── candidate_dataset_modified.csv    # Additional/modified candidate data
├── candidate_dataset_refined.csv     # Further refined candidate data
├── dataproc.py                      # Main data processing script
├── dataproc_candidates.py           # Candidate-specific data processing
├── temp.txt                         # Project notes and TODOs
├── test_nltk_basic.py               # NLTK pipeline test script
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

### Install dependencies

```sh
pip3 install pandas nltk scikit-learn numpy
```

---

## NLTK Data

The following NLTK resources are required:
- punkt
- stopwords
- wordnet

They are downloaded to the local `nltk_data/` folder by the script if not already present.

---

## Scripts

- **dataproc.py**  
  Processes the CSV, extracts and prioritizes keywords, and outputs a refined CSV.
- **dataproc_candidates.py**  
  Processes candidate-specific datasets.
- **test_nltk_basic.py**  
  Minimal script to test NLTK tokenization, stopword removal, and lemmatization.
- **temp.txt**  
  Project notes and TODOs.

---

## Progress Log

- **[x]** Candidate dataset loaded and cleaned.
- **[x]** NLP pipeline for tokenization, stopword removal, and lemmatization implemented.
- **[x]** Expertise area prioritization and top-N keyword extraction.
- **[x]** CSV output with refined descriptions.
- **[ ]** Vectorization (vector graph dictionary) — *planned*
- **[ ]** Fuzzy C-means / K-means clustering — *planned*
- **[ ]** Model comparison and candidate matching — *planned*
- **[ ]** Search for alternative/better models — *planned*
- **[ ]** Output generation and static data compilation — *planned*

---

## Usage

1. Place your raw dataset as `member_dataset.csv` in the folder.
2. Run the data processing script:
   ```sh
   python3 dataproc.py
   ```
3. Check `refined_member_dataset.csv` for the output.
4. For candidate-specific processing, use `dataproc_candidates.py` as needed.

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

---

*Last updated: June 2025*