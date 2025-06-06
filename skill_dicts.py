"""
Skill Synonyms and Weights for Fuzzy Matching

This module provides comprehensive dictionaries for skill synonyms and skill weights.
These are intended to be imported and used by fuzzy matching, TF-IDF, or hybrid matching systems.

- `synonym_dict`: maps canonical skill names (lowercase) to lists of synonyms/related terms (lowercase)
- `skill_weights`: maps canonical skill names (lowercase) to float weights (importance)

Extend these dictionaries as needed for your domain.
"""

synonym_dict = {
    'ml': ['machine learning'],
    'machine learning': ['ml', 'deep learning', 'neural networks', 'artificial intelligence', 'ai'],
    'ai': ['artificial intelligence', 'ml', 'machine learning', 'deep learning'],
    'artificial intelligence': ['ai', 'ml', 'machine learning', 'deep learning'],
    'dl': ['deep learning'],
    'deep learning': ['dl', 'neural networks', 'machine learning', 'ml', 'ai'],
    'iot': ['internet of things'],
    'internet of things': ['iot'],
    'cv': ['computer vision'],
    'computer vision': ['cv', 'image processing', 'vision'],
    'nlp': ['natural language processing'],
    'natural language processing': ['nlp', 'text mining'],
    'cybersecurity': ['information security', 'infosec', 'network security'],
    'cloud computing': ['cloud', 'aws', 'azure', 'gcp'],
    'data analysis': ['analytics', 'data analytics', 'data mining'],
    'data science': ['machine learning', 'ml', 'ai', 'analytics'],
    'python': ['py'],
    'py': ['python'],
    'c++': ['cpp'],
    'cpp': ['c++'],
    'cad/cam': ['computer-aided design', 'computer-aided manufacturing'],
    'embedded systems': ['embedded', 'firmware'],
    'signal processing': ['dsp', 'digital signal processing'],
    'vlsi': ['very large scale integration'],
    'smart grids': ['smart grid'],
    'power systems': ['power system'],
    'renewable energy': ['green energy', 'solar', 'wind'],
    'control systems': ['automation', 'control engineering'],
    'robotics': ['robot', 'automation'],
    'surveying': ['land surveying'],
    'geotechnical': ['soil mechanics'],
    'thermodynamics': ['heat transfer'],
    'fluid mechanics': ['fluid dynamics'],
    'manufacturing': ['production', 'fabrication'],
    'cadcam': ['cad/cam'],
    # Add more as needed...
}

skill_weights = {
    'python': 2.0,
    'machine learning': 2.0,
    'ml': 2.0,
    'ai': 2.0,
    'artificial intelligence': 2.0,
    'deep learning': 1.8,
    'data science': 1.8,
    'data analysis': 1.5,
    'cloud computing': 1.7,
    'cybersecurity': 1.7,
    'iot': 1.5,
    'computer vision': 1.5,
    'nlp': 1.5,
    'signal processing': 1.3,
    'embedded systems': 1.3,
    'vlsi': 1.2,
    'c++': 1.2,
    'cpp': 1.2,
    'java': 1.2,
    'matlab': 1.1,
    'robotics': 1.3,
    'control systems': 1.2,
    'renewable energy': 1.1,
    'power systems': 1.1,
    'surveying': 1.0,
    'geotechnical': 1.0,
    'thermodynamics': 1.0,
    'fluid mechanics': 1.0,
    'manufacturing': 1.0,
    'cad/cam': 1.0,
    # Add more as needed...
}
