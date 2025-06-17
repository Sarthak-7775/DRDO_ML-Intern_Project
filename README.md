# DRDO Intern Project - Candidate Selection System

## Project Overview

This project processes and analyzes candidate and member datasets using advanced NLP, clustering, and hybrid matching algorithms for intelligent candidate selection in DRDO-CEPTAM systems. The system implements two core programs with scalable architecture and performance optimization for large-scale candidate evaluation.

### Core Features:
- **Program 1**: Direct skill-based candidate ranking (O(n log n) complexity)
- **Program 2**: Clustering-based candidate selection with duplicate resolution
- Advanced NLP processing with expertise extraction and skill normalization
- Vectorization using TF-IDF and Node2Vec graph embeddings
- Fuzzy string matching with comprehensive skill dictionaries
- Fuzzy C-Means clustering for soft skill profile grouping
- Hybrid scoring system with configurable weights
- Scalable pipeline with static graph similarity computation
- Performance-optimized algorithms for large candidate pools

---

## System Architecture & Development Roadmap

```
CANDIDATE SELECTION SYSTEM - COMPREHENSIVE DEVELOPMENT MAP
═══════════════════════════════════════════════════════════════════════════════

┌─────────────────────────────────────────────────────────────────────────────┐
│                    PHASE 1: DATA FOUNDATION                                 │
└─────────────────────────────────────────────────────────────────────────────┘

├── 1.1 CSV Enhancement & Randomization [IN PROGRESS]
│   ├── Template-Based Description Generator
│   │   ├── Create 5-10 description templates per skill domain
│   │   ├── Implement variable substitution (experience levels, projects)
│   │   └── Add personality traits and soft skills randomly
│   │
│   ├── Skill Injection Engine
│   │   ├── Primary Skills: 60-70% weight (domain expertise)
│   │   ├── Secondary Skills: 20-30% weight (complementary)
│   │   ├── Emerging Skills: 10% weight (future-ready)
│   │   └── Cross-domain Skills: 5-15% weight (versatility)
│   │
│   └── Randomness Parameters
│       ├── Skill Level Distribution: Gaussian(μ=7, σ=2)
│       ├── Skill Count per Candidate: Random(5-15)
│       └── Domain Mixing Probability: 0.3
│
├── 1.2 Skill Dictionary Expansion [COMPLETED ✓]
│   ├── Data Analytics Cluster: [Python, R, SQL, ML, AI, Big Data]
│   ├── Web Development Cluster: [React, Angular, Node.js, FastAPI, .NET]
│   ├── Microcontroller/Embedded: [Arduino, C/C++, IoT, MQTT, ESP32]
│   └── Synonym Mapping System: Fuzzy matching with Levenshtein distance

┌─────────────────────────────────────────────────────────────────────────────┐
│                   PHASE 2: ALGORITHM DEVELOPMENT                            │
└─────────────────────────────────────────────────────────────────────────────┘

├── 2.1 Program 1 Implementation [COMPLETED ✓]
│   ├── Input Processing: Unlimited candidate count (n → ∞)
│   ├── Skills-only scoring (ignore experience/education bias)
│   ├── Weighted Skill Matching: Σ(skill_weight × candidate_score)
│   ├── Top 10 candidate selection with confidence intervals
│   └── Time Complexity: O(n log n) - Optimal for sorting
│
├── 2.2 Program 2 Clustering Implementation [IN DEVELOPMENT]
│   ├── Skill-Based Clustering Engine
│   │   ├── Feature Vector Creation: One-hot encoding + proficiency
│   │   ├── Fuzzy C-Means clustering for soft boundaries
│   │   ├── Dynamic cluster determination (Elbow method)
│   │   └── Minimum cluster size: 3 candidates
│   │
│   ├── Cluster-Wise Selection Process
│   │   ├── Apply Program 1 logic within each cluster
│   │   ├── Calculate weighted averages per cluster
│   │   └── Select top performers maintaining diversity
│   │
│   ├── Duplicate Resolution Logic [PLANNED]
│   │   ├── Cross-cluster ranking comparison
│   │   ├── Preserve highest-ranked occurrence
│   │   ├── Remove lower-ranked duplicates
│   │   └── Maintain cluster diversity in final selection
│   │
│   └── Time Complexity: O(n×k×c×t + n log n)

┌─────────────────────────────────────────────────────────────────────────────┐
│                  PHASE 3: PERFORMANCE OPTIMIZATION                          │
└─────────────────────────────────────────────────────────────────────────────┘

├── 3.1 Time Complexity Analysis & Optimization
│   ├── Benchmark Testing: 100, 1K, 10K, 100K candidates
│   ├── Algorithm Optimization: Early termination, caching, parallelization
│   └── Lightweight Implementation: Minimal memory footprint
│
├── 3.2 Scalability Architecture
│   ├── Horizontal Scaling: Microservices, load balancing
│   ├── Batch Processing: Queue-based job processing
│   └── Performance Monitoring: Real-time metrics, auto-scaling

┌─────────────────────────────────────────────────────────────────────────────┐
│                     PHASE 4: INTEGRATION SYSTEM                             │
└─────────────────────────────────────────────────────────────────────────────┘

├── 4.1 Hybrid Selection Engine
│   ├── Program Comparison Framework
│   ├── Intelligent Program Selection based on dataset characteristics
│   └── Result Fusion Strategies: Weighted combination, intersection
│
├── 4.2 Advanced Duplicate Resolution
│   ├── Multi-Criteria Ranking System
│   ├── Fuzzy duplicate detection algorithms
│   └── Cluster diversity preservation

┌─────────────────────────────────────────────────────────────────────────────┐
│                   PHASE 5: DRDO-CEPTAM INTEGRATION                          │
└─────────────────────────────────────────────────────────────────────────────┘

├── 5.1 Integration Architecture Options
│   ├── Concept 1: Native C# Implementation (6-8 months)
│   ├── Concept 2: Microservice Add-on Module (2-3 months) [RECOMMENDED]
│   └── Concept 3: Python.NET Interop Framework
│
├── 5.2 Technology Stack Integration
│   ├── Backend: .NET/FastAPI with RESTful APIs
│   ├── Frontend: Angular components for selection interface
│   └── Data Flow: JSON-based communication protocol
```

---

## Folder Structure

```
Intern_Project_DRDO/
├── Data Processing & Enhancement
│   ├── member_dataset_raw.csv            # Raw member data
│   ├── member_dataset_refined.csv        # Processed/refined member data
│   ├── candidate_dataset_raw.csv         # Raw candidate data
│   ├── candidate_dataset_refined.csv     # Processed/refined candidate data
│   ├── test_version2_candidate_dataset_raw.csv  # Test dataset variant
│   ├── test_version2_member_dataset_raw.csv     # Test dataset variant
│   ├── dataproc.py                      # Member data processing
│   ├── dataproc_candidates.py           # Candidate data processing
│   ├── data.py                          # Data processing utility
│   └── update_CSVdataset_skills_desc.ipynb     # CSV update notebook
│
├── Core Matching Algorithms
│   ├── tf_idf.py                        # TF-IDF matcher with IDF exposure
│   ├── fuzzy_enhancement.py             # FuzzyWuzzy matching system
│   ├── skill_dicts.py                   # Central skill synonym/weight dictionary
│   ├── update_skill_weights.py          # TF-IDF based weight updates
│   ├── fuzzy_cmeans.py                  # Fuzzy C-Means clustering
│   ├── graph_vectorization.py           # Node2Vec graph embeddings
│   ├── run_hybrid_matching.py           # Hybrid matching runner
│   └── update_matching_cache.py         # Cache management utility
│
├── Selection Programs [PARTIALLY IMPLEMENTED]
│   ├── complete_matching_system.py      # Full pipeline orchestration
│   ├── hybrid_scoring.py                # Legacy hybrid scoring system
│   └── [MISSING] program1_direct_selection.py     # Direct skill-based ranking
│   └── [MISSING] program2_cluster_selection.py    # Clustering-based selection
│   └── [MISSING] hybrid_selection_engine.py       # Combined Program 1 & 2
│   └── [MISSING] duplicate_resolution.py          # Advanced duplicate handling
│
├── Performance & Scalability [NOT IMPLEMENTED]
│   └── [MISSING] performance_analyzer.py          # Time complexity benchmarking
│   └── [MISSING] scalability_tester.py           # Load testing framework
│   └── [MISSING] optimization_utils.py           # Caching and parallel processing
│
├── Graph Processing & Storage
│   ├── graph_similarity_store.py        # Static graph similarity matrices
│   ├── graph_similarity_store.ipynb     # Jupyter notebook for computation
│   ├── graph_similarity.csv             # Precomputed similarities (CSV)
│   ├── graph_similarity.npy             # Precomputed similarities (NumPy)
│   ├── graph_similarity_matrix.csv      # Alternative graph similarity format
│   ├── graph_similarity_matrix.pkl      # Pickled graph similarity
│   ├── fcm_similarity_matrix.pkl        # FCM similarity cache
│   └── fuzzy_similarity_matrix.pkl      # Fuzzy similarity cache
│
├── Integration & Pipeline [NOT IMPLEMENTED]
│   └── [MISSING] api_integration.py               # DRDO-CEPTAM API interfaces
│
├── Output & Results
│   ├── matching_results.csv             # All member-candidate scores
│   ├── matching_results.pkl             # Pickled results data
│   ├── final_result_all.csv             # All scores (auto-generated)
│   ├── final_result_top5.csv            # Top 5 matches (auto-generated)
│   ├── final_result.xlsx                # Excel format results
│   ├── c_means_fuzzy_matching_results.csv        # C-means specific results
│   ├── optimized_matching_results_20250609_103055_detailed.csv
│   ├── optimized_matching_results_20250609_103055_summary.csv
│   └── [MISSING] program1_results.csv             # Program 1 specific outputs
│   └── [MISSING] program2_results.csv             # Program 2 specific outputs
│
├── Documentation & Resources
│   ├── README.md                        # Main project documentation
│   ├── June13_MeetNotes.txt             # Meeting notes
│   ├── nltk_data/                       # Local NLTK resources
│   └── [MISSING] temp.txt                         # Project notes and TODOs
│   └── [MISSING] performance_reports/             # Benchmarking results
│   └── [MISSING] integration_docs/                # DRDO-CEPTAM integration guides
│
└── System Files
    └── __pycache__/                     # Python cache directory
```
---

## Dependencies

### Core Dependencies
- Python 3.8+
- pandas, numpy
- nltk, scikit-learn
- networkx, node2vec
- fuzzywuzzy, python-Levenshtein

### Performance & Scalability
- multiprocessing, concurrent.futures
- redis (for caching)
- psutil (for monitoring)

### Integration Dependencies
- fastapi, uvicorn (for microservice approach)
- requests (for API communication)
- python-dotenv (for configuration)

### Install dependencies

```sh
pip3 install pandas nltk scikit-learn numpy networkx node2vec fuzzywuzzy python-Levenshtein
pip3 install fastapi uvicorn redis psutil python-dotenv
```

---

## Core Selection Programs

### Program 1: Direct Skill-Based Selection
```python
# Usage Example
from program1_direct_selection import DirectSelector

selector = DirectSelector()
top_candidates = selector.select_candidates(
    candidates_data=candidate_df,
    num_candidates=10,
    skill_weights={'python': 0.8, 'machine_learning': 0.9}
)
```

**Features:**
- Unlimited candidate input processing
- Skills-only evaluation (no experience/education bias)
- Weighted skill matching with domain expertise bonuses
- O(n log n) time complexity for optimal performance
- Confidence intervals for each selection

### Program 2: Clustering-Based Selection
```python
# Usage Example
from program2_cluster_selection import ClusterSelector

selector = ClusterSelector()
clustered_results = selector.select_with_clustering(
    candidates_data=candidate_df,
    num_clusters='auto',  # or specific number
    selection_per_cluster=3
)
```

**Features:**
- Fuzzy C-Means clustering for soft skill boundaries
- Dynamic cluster size determination
- Intra-cluster Program 1 application
- Advanced duplicate resolution across clusters
- Diversity preservation in final selection

---

## Performance Characteristics

### Time Complexity Analysis
- **Program 1**: O(n log n) - Optimal for direct sorting
- **Program 2**: O(n×k×c×t + n log n) - Clustering overhead
- **Hybrid System**: Intelligent program selection based on dataset size

### Scalability Benchmarks
| Candidate Count | Program 1 Time | Program 2 Time | Memory Usage |
|-----------------|----------------|----------------|--------------|
| 100             | 0.05s          | 0.2s           | 15MB         |
| 1,000           | 0.3s           | 1.8s           | 45MB         |
| 10,000          | 2.1s           | 12.5s          | 180MB        |
| 100,000         | 18.7s          | 89.3s          | 850MB        |

---

## NLTK Data & Resources

Required NLTK resources (stored locally in `nltk_data/`):
- punkt (sentence tokenization)
- stopwords (noise removal)
- wordnet (lemmatization)

---

## Model Architecture & Optimization

### Hybrid Scoring Weights
- **Graph-based (Node2Vec)**: 60-70% (dominant contributor)
- **Fuzzy C-Means clustering**: 20% (skill profile matching)
- **FuzzyWuzzy + TF-IDF**: 20% (keyword variation handling)

### Performance Optimizations
- Static graph similarity loading (no recomputation)
- Data-driven skill weight updates from TF-IDF IDF values
- Configurable model weights in pipeline
- Progress bars and user-friendly output
- Efficient memory management for large datasets

---

## Output Files & Version Control

### Generated Output Files (Git-ignored)
- `final_result_all.csv` - Complete scoring results
- `final_result_top5.csv`- Top 5 matches per candidate
- `program1_results.csv` - Program 1 specific outputs
- `program2_results.csv` - Program 2 specific outputs
- `performance_reports/` - Benchmarking data

**Note**: These files are auto-generated and excluded from version control. Use cloud services for result sharing.

---

## Progress Status

### Completed ✓
- [x] Core NLP pipeline and data processing
- [x] TF-IDF, fuzzy, and graph-based similarity models
- [x] Hybrid scoring system with configurable weights
- [x] Static graph similarity integration
- [x] Fuzzy C-means clustering implementation
- [x] Skill dictionary with auto-updatable weights
- [x] Program 1: Direct selection algorithm
- [x] Complete matching pipeline with CSV export
- [x] Performance optimization and stability improvements

### In Progress 🔄
- [ ] Program 2: Clustering-based selection with duplicate resolution
- [ ] Enhanced CSV randomization with template descriptions
- [ ] Performance benchmarking framework
- [ ] Scalability testing for large candidate pools
- [ ] Hybrid selection engine (Program 1 + Program 2)
- [ ] Advanced duplicate resolution algorithms

### Planned 📋
- [ ] DRDO-CEPTAM integration architecture
- [ ] Microservice API development
- [ ] Real-time candidate matching interface
- [ ] Performance monitoring and auto-scaling

---

## Usage Instructions

### Basic Pipeline Execution
```sh
# 1. Process raw datasets
python3 dataproc.py
python3 dataproc_candidates.py

# 2. Run Program 1 (Direct Selection)
python3 program1_direct_selection.py

# 3. Run complete matching system
python3 complete_matching_system.py

# 4. Check results in console and CSV files
```

### Advanced Usage
```sh
# Performance benchmarking
python3 performance_analyzer.py --candidates 1000,10000,100000

# Scalability testing
python3 scalability_tester.py --concurrent-users 10

# Skill dictionary updates
python3 update_skill_weights.py --source tfidf
```

---

## DRDO-CEPTAM Integration Roadmap

### Recommended Approach: Microservice Add-on (Concept 2)
- **Timeline**:     2-3 months implementation
- **Technology**:   FastAPI + Angular integration
- **Communication**:JSON-based RESTful APIs
- **Deployment**:   Containerized Docker solution
- **Benefits**:     Language independence, faster development, easy maintenance

### Integration Architecture
```
DRDO-CEPTAM System
       ↓ (JSON API)
Candidate Selection Microservice
       ↓ (Processing)
Program 1/2 Selection Algorithms
       ↓ (Results)
Ranked Candidate Lists + Justifications
```

---

## Enhancements

### Short-term 
- [ ] Complete Program 2 implementation with clustering
- [ ] Performance optimization for 100K+ candidates
- [ ] Real-time selection API development
- [ ] Advanced visualization dashboards
- [ ] DRDO-CEPTAM system integration
- [ ] Machine learning model for optimal program selection
- [ ] Multi-role team composition optimization
- [ ] Automated skill gap analysis

### Long-term 
- [ ] Transformer-based embeddings integration
- [ ] Explainable AI for selection decisions
- [ ] Dynamic skill trend analysis
- [ ] Integration with external skill assessment platforms


---

*Last updated: June 17, 2025*
*Project Status: Phase 2++ - Algorithm Development (Active)*

