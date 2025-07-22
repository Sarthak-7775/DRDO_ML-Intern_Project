import os
import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from collections import Counter

# Ensure NLTK resources are downloaded
# nltk.download('punkt')
# nltk.download('stopwords')
# nltk.download('wordnet')

def clean_and_tokenize(text):
    if not isinstance(text, str):
        return []
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = nltk.word_tokenize(text)
    stop_words = set(stopwords.words('english'))
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    lemmatizer = WordNetLemmatizer()
    tokens = [lemmatizer.lemmatize(w) for w in tokens]
    return tokens

def prioritize_tokens(row, top_n=10):
    desc_tokens = clean_and_tokenize(row['Work_Education_and_Skill_Description'])
    skills_raw = row['Skills']
    skill_tokens = set()
    if isinstance(skills_raw, str):
        skills_raw = skills_raw.lower().replace('/', ' ')
        skill_tokens = set(w.strip() for w in skills_raw.replace(',', ' ').split())

    freq = Counter(desc_tokens)
    # Boost scores for skill tokens
    for token in desc_tokens:
        if token in skill_tokens:
            freq[token] += 5

    sorted_tokens = [w for w, _ in freq.most_common()]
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
    input_file = '../../data/raw/candidate_dataset_raw.csv'
    output_file = '../../data/processed/candidate_dataset_refined.csv'
    df = pd.read_csv(input_file)

    df['Refined_Profile_Tokens'] = df.apply(lambda row: prioritize_tokens(row, top_n=10), axis=1)

    # You can drop or keep specific columns as needed
    selected_columns = [
        'Name', 'Candidate_ID', 'Department_Applied', 'City', 'Age',
        'Highgest_Education_Qualification', 'Current_Profession',
        'Job_Level_Applied', 'Technical_Test_Score', 'Skills',
        'Years_Of_Work_Experience', 'Attempts_Given', 'Email',
        'Refined_Profile_Tokens'
    ]

    df[selected_columns].to_csv(output_file, index=False)
    print(f"Refined dataset saved as {output_file}")

if __name__ == "__main__":
    main()
