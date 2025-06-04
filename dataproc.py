import os
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter

# Set NLTK data path to a local folder in your project
nltk_data_dir = os.path.join(os.path.dirname(__file__), 'nltk_data')
os.makedirs(nltk_data_dir, exist_ok=True)
nltk.data.path.insert(0, nltk_data_dir)

# Download NLTK resources to the local folder (only if needed)
# nltk.download('stopwords', download_dir=nltk_data_dir)
# nltk.download('punkt', download_dir=nltk_data_dir)
# nltk.download('wordnet', download_dir=nltk_data_dir)

def extract_meaningful_tokens(text):
    if not isinstance(text, str):
        return ""
    # Lowercase and remove punctuation
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    # Tokenize
    tokens = nltk.word_tokenize(text)
    # Remove stopwords and short tokens
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    # Lemmatize
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    # Remove duplicates, preserving order
    seen = set()
    meaningful = []
    for t in tokens:
        if t not in seen:
            meaningful.append(t)
            seen.add(t)
    return ' '.join(meaningful)

def extract_prioritized_tokens(row, top_n=10):
    text = row['Work_Experience_Description']
    expertise = row['Expertise_Areas']
    if not isinstance(text, str):
        return ""
    # Lowercase and remove punctuation
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    expertise = expertise.lower().replace('/', ' ')
    expertise_tokens = set([w.strip() for w in expertise.replace(',', ' ').split()])
    # Tokenize
    tokens = nltk.word_tokenize(text)
    # Expand this list as needed to remove more common words
    custom_stopwords = set([
        'year', 'years', 'experience', 'working', 'contributed', 'several', 'current',
        'role', 'includes', 'mentoring', 'research', 'active', 'participation', 'academic',
        'assessment', 'department', 'known', 'project', 'projects', 'involving', 'expertise', 'professor', 'assistant'
    ])
    stop_words = set(stopwords.words('english')).union(custom_stopwords)
    lemmatizer = WordNetLemmatizer()
    # Lemmatize and filter
    tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words and len(w) > 2]
    # Count frequency
    freq = Counter(tokens)
    # Boost score for expertise tokens
    for token in tokens:
        if token in expertise_tokens:
            freq[token] += 5  # Boost expertise words
    # Sort by score, then by frequency, then alphabetically
    sorted_tokens = [w for w, _ in freq.most_common()]
    # Remove duplicates, keep order
    seen = set()
    prioritized = []
    for t in sorted_tokens:
        if t not in seen:
            prioritized.append(t)
            seen.add(t)
        if len(prioritized) == top_n:
            break
    return ' '.join(prioritized)

def main():
    input_csv = 'member_dataset_raw.csv'
    output_csv = 'member_dataset_refined.csv'
    df = pd.read_csv(input_csv)
    # Extract from description 
    df['Refined_Description'] = df['Work_Experience_Description'].apply(extract_meaningful_tokens)
    df['Refined_Description'] = df.apply(lambda row: extract_prioritized_tokens(row, top_n=10), axis=1)
    # Save only selected columns (adjust as needed)
    refined_df = df[['Name', 'EmpID', 'Branch', 'Department', 'City', 'Years_of_Experience', 
                     'Highest_Qualification', 'Designation', 'Expertise_Areas', 'Past_Judging_Count', 
                     'Availability_Status', 'Email', 'Refined_Description']]
    refined_df.to_csv(output_csv, index=False)
    print(f"Refined CSV saved as {output_csv}")

if __name__ == "__main__":
    main()