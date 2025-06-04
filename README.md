# DRDO Intern Project

## Project Overview

This project processes a dataset of candidates, extracts and refines their expertise areas using NLP (NLTK), and applies clustering and matching algorithms for candidate analysis and comparison.

---

## Folder Structure

```
Intern_Project_DRDO/
├── member_dataset.csv
├── refined_member_dataset.csv
├── dataproc.py
├── temp.txt
├── test_nltk_basic.py
├── nltk_data/
└── ...
```

---

## Dependencies

- Python 3.8+
- pandas
- nltk
- (optional for clustering) scikit-learn, numpy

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

---

## Usage

1. Place your raw dataset as `member_dataset.csv` in the folder.
2. Run the data processing script:
   ```sh
   python3 dataproc.py
   ```
3. Check `refined_member_dataset.csv` for the output.

---

## Notes

- All NLTK data is stored locally in `nltk_data/` for portability.
- For clustering and advanced ML, ensure `scikit-learn` and `numpy` are installed.

---

## TODO

See `temp.txt` for the current research and implementation plan:
- Candidate dataset
- Vectorization (vector graph dictionary)
- Fuzzy C-means (K-means clustering)
- Model comparison and matching

---

*Last updated: June 2025*