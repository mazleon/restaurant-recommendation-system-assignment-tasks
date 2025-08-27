import os
from pathlib import Path
import nbformat as nbf

def mk_md(text):
    return nbf.v4.new_markdown_cell(text)

def mk_code(code):
    return nbf.v4.new_code_cell(code)

def write_nb(path: Path, cells, name: str = ""):
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)
        size = path.stat().st_size
        print(f"Wrote {name or path.name}: {size} bytes -> {path}")
    except Exception as e:
        print(f"ERROR writing {name or path.name} at {path}: {e}")

ROOT = Path(r"d:\\RnD\\zomato")
NB_DIR = ROOT / "src" / "notebooks"
DATA_PATH = ROOT / "src" / "data" / "zomato.csv"
OUT_DIR = ROOT / "src" / "outputs"
NB_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 01_eda.ipynb
eda_cells = [
    mk_md("# Exploratory Data Analysis - Zomato Bengaluru"),
    mk_md("This notebook performs data quality assessment, missing value analysis, and visualizes key patterns in the Zomato Bengaluru dataset."),
    mk_code(f"""
# Imports
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

pd.set_option('display.max_colwidth', 200)
DATA_PATH = Path(r"{DATA_PATH}")
print('Loading:', DATA_PATH)
df = pd.read_csv(DATA_PATH, low_memory=False)
print('Shape:', df.shape)
df.head()
"""),
    mk_md("## Column overview and missingness"),
    mk_code("""
df.info()
"""),
    mk_code("""
missing = df.isna().mean().sort_values(ascending=False)
missing.to_frame('missing_ratio').head(30)
"""),
    mk_md("## Cleaning helpers"),
    mk_code("""
import re

def parse_rate(val):
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if s in ('NEW','-',''):
        return np.nan
    m = re.match(r"([0-9.]+)\s*/\s*5", s)
    if m:
        return float(m.group(1))
    return pd.to_numeric(s, errors='coerce')

def parse_cost(val):
    if pd.isna(val):
        return np.nan
    s = str(val).replace(',', '').strip()
    return pd.to_numeric(s, errors='coerce')

clean = df.copy()
if 'rate' in clean.columns:
    clean['rate_num'] = clean['rate'].apply(parse_rate)
if 'approx_cost(for two people)' in clean.columns:
    clean['cost_for_two'] = clean['approx_cost(for two people)'].apply(parse_cost)
if 'votes' in clean.columns:
    clean['votes'] = pd.to_numeric(clean['votes'], errors='coerce')
for col in ['cuisines','rest_type','dish_liked','location','name','address']:
    if col in clean.columns:
        clean[col] = clean[col].astype(str).str.strip()

# deduplicate on URL if available, else by name+address
if 'url' in clean.columns:
    clean = clean.drop_duplicates(subset=['url'])
elif {'name','address'} <= set(clean.columns):
    clean = clean.drop_duplicates(subset=['name','address'])

clean.shape
"""),
    mk_md("## Distributions"),
    mk_code("""
fig, axes = plt.subplots(1,3, figsize=(16,4))
if 'rate_num' in clean:
    sns.histplot(clean['rate_num'].dropna(), bins=20, ax=axes[0]); axes[0].set_title('Rating distribution')
if 'cost_for_two' in clean:
    sns.histplot(clean['cost_for_two'].dropna(), bins=30, ax=axes[1]); axes[1].set_title('Cost for two distribution')
if 'votes' in clean:
    sns.histplot(clean['votes'].dropna(), bins=30, ax=axes[2]); axes[2].set_title('Votes distribution')
plt.tight_layout()
"""),
    mk_md("## Top categories"),
    mk_code("""
from collections import Counter
import pandas as pd

def top_counts(series, sep=','):
    tokens = []
    for x in series.dropna().astype(str):
        tokens.extend([t.strip() for t in x.split(sep) if t.strip()])
    return pd.Series(dict(Counter(tokens))).sort_values(ascending=False)

if 'cuisines' in clean:
    top_cuis = top_counts(clean['cuisines']).head(20)
    display(top_cuis.to_frame('count'))
if 'rest_type' in clean:
    top_rt = top_counts(clean['rest_type']).head(20)
    display(top_rt.to_frame('count'))
"""),
    mk_code("""
fig, axes = plt.subplots(1,2, figsize=(16,6))
try:
    top_cuis.sort_values().plot.barh(ax=axes[0], title='Top cuisines')
except Exception:
    pass
try:
    top_rt.sort_values().plot.barh(ax=axes[1], title='Top rest types')
except Exception:
    pass
plt.tight_layout()
"""),
    mk_md("## Relationships"),
    mk_code("""
num_cols = []
for c in ['rate_num','cost_for_two','votes']:
    if c in clean.columns:
        num_cols.append(c)
if num_cols:
    display(clean[num_cols].corr())
"""),
    mk_code("""
if set(['rate_num','cost_for_two']).issubset(clean.columns):
    import seaborn as sns
    sns.jointplot(data=clean, x='cost_for_two', y='rate_num', kind='hex', height=6)
"""),
]
write_nb(NB_DIR / '01_eda.ipynb', eda_cells, name='01_eda.ipynb')

# 02_feature_engineering.ipynb
fe_cells = [
    mk_md('# Advanced Feature Engineering for Restaurant Recommendation'),
    mk_md('## Overview\nThis notebook implements state-of-the-art feature engineering techniques for building a robust content-based recommendation system. We extract and engineer features from multiple modalities: textual, numerical, categorical, and behavioral signals.'),
    
    mk_code(f"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import MinMaxScaler, LabelEncoder, StandardScaler
from scipy.sparse import hstack, csr_matrix, vstack
import joblib
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

DATA_PATH = Path(r"{DATA_PATH}")
OUT_DIR = Path(r"{OUT_DIR}")

print("Loading dataset...")
raw = pd.read_csv(DATA_PATH, low_memory=False)
print(f"Original shape: {{raw.shape}}")
"""),

    mk_md('## 1. Data Cleaning & Preprocessing'),
    mk_code("""
# Advanced parsing functions
def parse_rate(val):
    if pd.isna(val): return np.nan
    s = str(val).strip()
    if s in ('NEW', '-', '', 'nan'): return np.nan
    # Handle X/5 format
    m = re.match(r"([0-9.]+)\s*/\s*5", s)
    if m: return float(m.group(1))
    # Handle standalone numbers
    return pd.to_numeric(s, errors='coerce')

def parse_cost(val):
    if pd.isna(val): return np.nan
    s = str(val).replace(',', '').replace('₹', '').strip()
    return pd.to_numeric(s, errors='coerce')

def clean_text_field(series, default=''):
    return (series.fillna(default)
            .astype(str)
            .str.lower()
            .str.replace(r'[&/]', ' ', regex=True)
            .str.replace(r'[^\w\s,]', ' ', regex=True)
            .str.replace(r'\s+', ' ', regex=True)
            .str.strip())

# Create working dataframe
df = raw.copy()

# Deduplication strategy
if 'url' in df.columns:
    df = df.drop_duplicates(subset=['url'], keep='first')
else:
    df = df.drop_duplicates(subset=['name', 'address'], keep='first')

print(f"After deduplication: {df.shape}")
"""),

    mk_md('## 2. Feature Extraction & Engineering'),
    mk_code("""
# Parse core numeric features
df['rate_num'] = df.get('rate', pd.Series()).apply(parse_rate)
df['cost_for_two'] = df.get('approx_cost(for two people)', pd.Series()).apply(parse_cost)
df['votes'] = pd.to_numeric(df.get('votes', 0), errors='coerce').fillna(0)

# Binary features from categorical
df['online_order_flag'] = (df.get('online_order', '') == 'Yes').astype(int)
df['book_table_flag'] = (df.get('book_table', '') == 'Yes').astype(int)

# Clean text fields
for col in ['cuisines', 'rest_type', 'dish_liked', 'location', 'name']:
    if col in df.columns:
        df[f'{col}_clean'] = clean_text_field(df[col])
    else:
        df[f'{col}_clean'] = ''

print("Basic feature extraction completed.")
"""),

    mk_md('## 3. Advanced Text Feature Engineering'),
    mk_code("""
# Create weighted text corpus with domain knowledge
def create_weighted_corpus(row):
    # Weight different text fields by importance for recommendations
    cuisines = row['cuisines_clean'] * 3  # Most important for similarity
    rest_type = row['rest_type_clean'] * 2  # Restaurant type is crucial
    location = row['location_clean'] * 1.5  # Location matters for local preferences
    dish_liked = row['dish_liked_clean'] * 2  # Popular dishes indicate style
    name = row['name_clean'] * 1  # Name can contain cuisine hints
    
    return f"{cuisines} {rest_type} {location} {dish_liked} {name}"

df['weighted_corpus'] = df.apply(create_weighted_corpus, axis=1)

# Advanced TF-IDF with optimized parameters
print("Building TF-IDF features...")
tfidf = TfidfVectorizer(
    max_features=50000,  # Increased for better coverage
    ngram_range=(1, 3),  # Include trigrams for better context
    min_df=3,  # Reduce noise
    max_df=0.8,  # Remove overly common terms
    stop_words=None,  # Keep all words for cuisine/location names
    sublinear_tf=True,  # Sublinear TF scaling
    norm='l2'  # L2 normalization
)

X_text = tfidf.fit_transform(df['weighted_corpus'])
print(f"Text features shape: {X_text.shape}")
"""),

    mk_md('## 4. Numerical Feature Engineering'),
    mk_code("""
# Advanced numerical feature engineering
numeric_features = []

# Core metrics with transformations
df['rate_filled'] = df['rate_num'].fillna(df['rate_num'].median())
df['cost_filled'] = df['cost_for_two'].fillna(df['cost_for_two'].median())
df['votes_log'] = np.log1p(df['votes'])  # Log transform for skewed votes

# Popularity score (composite metric)
df['popularity_score'] = (
    0.4 * df['rate_filled'] / 5.0 +  # Normalized rating
    0.3 * np.clip(df['votes_log'] / df['votes_log'].quantile(0.95), 0, 1) +  # Normalized log votes
    0.3 * df['online_order_flag']  # Online availability boost
)

# Price tier encoding (ordinal)
df['price_tier'] = pd.cut(df['cost_filled'], 
                         bins=[0, 300, 600, 1000, 2000, np.inf], 
                         labels=[0, 1, 2, 3, 4]).astype(float)

# Rating confidence (votes as confidence measure)
df['rating_confidence'] = np.clip(df['votes'] / 100, 0, 1)

# Collect numerical features
num_cols = ['rate_filled', 'cost_filled', 'votes_log', 'popularity_score', 
           'price_tier', 'rating_confidence', 'online_order_flag', 'book_table_flag']

numeric_data = df[num_cols].fillna(0)

# Scale numerical features
scaler = StandardScaler()  # StandardScaler often works better than MinMax for recommendations
X_numeric = scaler.fit_transform(numeric_data)
X_numeric = csr_matrix(X_numeric)

print(f"Numerical features shape: {X_numeric.shape}")
"""),

    mk_md('## 5. Categorical Feature Engineering'),
    mk_code("""
# Location clustering for better generalization
location_counts = df['location_clean'].value_counts()
popular_locations = location_counts[location_counts >= 10].index.tolist()

df['location_grouped'] = df['location_clean'].apply(
    lambda x: x if x in popular_locations else 'other_location'
)

# Restaurant type grouping
rest_type_mapping = {
    'quick bites': 'fast_service',
    'delivery': 'fast_service', 
    'takeaway': 'fast_service',
    'casual dining': 'sit_down',
    'fine dining': 'premium',
    'cafe': 'casual',
    'bar': 'nightlife',
    'pub': 'nightlife',
    'lounge': 'nightlife',
    'microbrewery': 'nightlife'
}

df['rest_type_grouped'] = df['rest_type_clean'].map(rest_type_mapping).fillna('other')

# One-hot encode key categorical features
from sklearn.preprocessing import OneHotEncoder

categorical_features = []
for col in ['location_grouped', 'rest_type_grouped']:
    encoder = OneHotEncoder(sparse=True, handle_unknown='ignore')
    encoded = encoder.fit_transform(df[[col]])
    categorical_features.append(encoded)
    joblib.dump(encoder, OUT_DIR / f'{col}_encoder.joblib')

if categorical_features:
    X_categorical = hstack(categorical_features)
    print(f"Categorical features shape: {X_categorical.shape}")
else:
    X_categorical = csr_matrix((len(df), 0))
"""),

    mk_md('## 6. Feature Combination & Final Matrix'),
    mk_code("""
# Combine all feature types with appropriate weighting
print("Combining all features...")

# Weight different feature types
text_weight = 0.7      # Text features are most important for content similarity
numeric_weight = 0.2   # Numerical features for quality/price matching
categorical_weight = 0.1  # Categorical for basic filtering

# Apply weights
X_text_weighted = X_text * text_weight
X_numeric_weighted = X_numeric * numeric_weight
X_categorical_weighted = X_categorical * categorical_weight

# Final feature matrix
X_final = hstack([X_text_weighted, X_numeric_weighted, X_categorical_weighted]).tocsr()

print(f"Final feature matrix shape: {X_final.shape}")
print(f"Feature density: {X_final.nnz / (X_final.shape[0] * X_final.shape[1]):.4f}")
"""),

    mk_md('## 7. Metadata & Persistence'),
    mk_code("""
# Create item mapping with enhanced metadata
df['_item_id'] = np.arange(len(df))

# Enhanced metadata for recommendations
metadata_cols = ['_item_id', 'name', 'cuisines', 'rest_type', 'location', 
                'rate_num', 'cost_for_two', 'votes', 'popularity_score']

# Add available columns
final_metadata_cols = ['_item_id']
for col in ['name', 'url', 'address', 'location', 'cuisines', 'rest_type']:
    if col in df.columns:
        final_metadata_cols.append(col)

# Add engineered features to metadata
for col in ['rate_num', 'cost_for_two', 'votes', 'popularity_score', 'price_tier']:
    if col in df.columns:
        final_metadata_cols.append(col)

items_df = df[final_metadata_cols].copy()

# Save all artifacts
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("Saving artifacts...")
joblib.dump(tfidf, OUT_DIR / 'tfidf.joblib')
joblib.dump(scaler, OUT_DIR / 'numeric_scaler.joblib')
joblib.dump(X_final, OUT_DIR / 'features_csr.joblib')
items_df.to_csv(OUT_DIR / 'items.csv', index=False)

# Save feature metadata for interpretability
feature_info = {
    'text_features': X_text.shape[1],
    'numeric_features': X_numeric.shape[1], 
    'categorical_features': X_categorical.shape[1],
    'total_features': X_final.shape[1],
    'text_weight': text_weight,
    'numeric_weight': numeric_weight,
    'categorical_weight': categorical_weight,
    'numeric_columns': num_cols
}

joblib.dump(feature_info, OUT_DIR / 'feature_info.joblib')

print("\\n=== Feature Engineering Summary ===")
print(f"Total restaurants: {len(df)}")
print(f"Text features: {X_text.shape[1]}")
print(f"Numeric features: {X_numeric.shape[1]}")
print(f"Categorical features: {X_categorical.shape[1]}")
print(f"Final feature matrix: {X_final.shape}")
print(f"Artifacts saved to: {OUT_DIR}")

X_final.shape
"""),
]
write_nb(NB_DIR / '02_feature_engineering.ipynb', fe_cells, name='02_feature_engineering.ipynb')

# 03_model_training.ipynb
mt_cells = [
    mk_md('# Advanced Model Development - Content-based Recommender'),
    mk_md('## Overview\nThis notebook implements a sophisticated recommendation system using the engineered features. We build multiple recommendation functions with different strategies and optimization techniques.'),
    
    mk_code(f"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import time
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = Path(r"{OUT_DIR}")

print("Loading artifacts...")
items = pd.read_csv(OUT_DIR / 'items.csv')
X = joblib.load(OUT_DIR / 'features_csr.joblib')
feature_info = joblib.load(OUT_DIR / 'feature_info.joblib')

print(f"Loaded {{len(items)}} restaurants")
print(f"Feature matrix shape: {{X.shape}}")
print(f"Feature info: {{feature_info}}")
"""),

    mk_md('## 1. Data Preparation & Indexing'),
    mk_code("""
# Validate required columns
required_cols = ['name', '_item_id']
missing_cols = [col for col in required_cols if col not in items.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

# Build comprehensive search index
def build_search_index(items_df):
    # Primary index: exact name matching (case-insensitive)
    items_df['name_key'] = items_df['name'].fillna('').str.lower().str.strip()
    name_to_ids = items_df.groupby('name_key')['_item_id'].apply(list).to_dict()
    
    # Secondary index: partial name matching
    name_words_to_ids = {}
    for _, row in items_df.iterrows():
        name_words = row['name_key'].split()
        for word in name_words:
            if len(word) >= 3:  # Avoid very short words
                if word not in name_words_to_ids:
                    name_words_to_ids[word] = []
                name_words_to_ids[word].append(row['_item_id'])
    
    return name_to_ids, name_words_to_ids

name_to_ids, name_words_to_ids = build_search_index(items)
print(f"Built search index: {len(name_to_ids)} exact matches, {len(name_words_to_ids)} word matches")
"""),

    mk_md('## 2. Similarity Computation Engine'),
    mk_code("""
# Precompute normalized features for efficient cosine similarity
print("Normalizing feature matrix...")
start_time = time.time()
X_normalized = normalize(X, norm='l2')
print(f"Normalization completed in {time.time() - start_time:.2f} seconds")

def find_restaurant_id(restaurant_name: str) -> Optional[int]:
    \"\"\"Find restaurant ID with fuzzy matching capabilities\"\"\"
    key = str(restaurant_name).lower().strip()
    
    # Try exact match first
    if key in name_to_ids:
        return name_to_ids[key][0]
    
    # Try partial word matching
    words = key.split()
    candidate_ids = set()
    
    for word in words:
        if word in name_words_to_ids:
            candidate_ids.update(name_words_to_ids[word])
    
    if candidate_ids:
        # Return the first candidate (could be improved with ranking)
        return list(candidate_ids)[0]
    
    return None

def compute_similarities(query_idx: int, top_k: int = 50) -> Tuple[np.ndarray, np.ndarray]:
    \"\"\"Compute similarities efficiently using matrix operations\"\"\"
    query_vector = X_normalized[query_idx]
    
    # Compute similarities with all restaurants
    similarities = (X_normalized @ query_vector.T).toarray().ravel()
    
    # Exclude self-similarity
    similarities[query_idx] = -1
    
    # Get top-k most similar
    top_indices = np.argpartition(-similarities, range(min(top_k, len(similarities))))[:top_k]
    top_indices = top_indices[np.argsort(-similarities[top_indices])]
    
    return top_indices, similarities[top_indices]

print("Similarity computation engine ready.")
"""),

    mk_md('## 3. Core Recommendation Function'),
    mk_code("""
def recommend_similar(restaurant_name: str, 
                     top_n: int = 10,
                     include_metadata: bool = True,
                     min_similarity: float = 0.0) -> pd.DataFrame:
    \"\"\"
    Advanced restaurant recommendation function
    
    Args:
        restaurant_name: Name of the restaurant to find similar ones
        top_n: Number of recommendations to return
        include_metadata: Whether to include detailed metadata
        min_similarity: Minimum similarity threshold
    
    Returns:
        DataFrame with recommended restaurants and similarity scores
    \"\"\"
    
    # Find restaurant
    restaurant_id = find_restaurant_id(restaurant_name)
    if restaurant_id is None:
        available_names = list(name_to_ids.keys())[:10]
        raise ValueError(f"Restaurant '{restaurant_name}' not found. "
                        f"Available examples: {available_names}")
    
    # Get restaurant info
    restaurant_info = items[items['_item_id'] == restaurant_id].iloc[0]
    print(f"Found: {restaurant_info['name']}")
    
    # Compute similarities
    top_indices, similarities = compute_similarities(restaurant_id, top_n * 2)
    
    # Filter by minimum similarity
    valid_mask = similarities >= min_similarity
    top_indices = top_indices[valid_mask]
    similarities = similarities[valid_mask]
    
    # Limit to requested number
    top_indices = top_indices[:top_n]
    similarities = similarities[:top_n]
    
    # Build results DataFrame
    result_items = items[items['_item_id'].isin(top_indices)].copy()
    
    # Add similarity scores
    id_to_sim = dict(zip(top_indices, similarities))
    result_items['similarity_score'] = result_items['_item_id'].map(id_to_sim)
    
    # Sort by similarity
    result_items = result_items.sort_values('similarity_score', ascending=False)
    
    # Select columns to display
    if include_metadata:
        display_cols = ['_item_id', 'name', 'similarity_score']
        
        # Add available metadata columns
        for col in ['cuisines', 'rest_type', 'location', 'rate_num', 'cost_for_two', 'votes']:
            if col in result_items.columns:
                display_cols.append(col)
                
        # Add popularity score if available
        if 'popularity_score' in result_items.columns:
            display_cols.append('popularity_score')
            
    else:
        display_cols = ['_item_id', 'name', 'similarity_score']
    
    return result_items[display_cols].reset_index(drop=True)

print("Core recommendation function ready.")
"""),

    mk_md('## 4. Advanced Recommendation Variants'),
    mk_code("""
def recommend_by_cuisine(cuisine_type: str, 
                        top_n: int = 10,
                        min_rating: float = 0.0) -> pd.DataFrame:
    \"\"\"Recommend restaurants by cuisine type\"\"\"
    
    if 'cuisines' not in items.columns:
        raise ValueError("Cuisine information not available")
    
    # Filter by cuisine
    cuisine_mask = items['cuisines'].str.contains(cuisine_type, case=False, na=False)
    cuisine_restaurants = items[cuisine_mask].copy()
    
    if len(cuisine_restaurants) == 0:
        raise ValueError(f"No restaurants found for cuisine: {cuisine_type}")
    
    # Filter by rating if specified
    if min_rating > 0 and 'rate_num' in cuisine_restaurants.columns:
        cuisine_restaurants = cuisine_restaurants[
            cuisine_restaurants['rate_num'].fillna(0) >= min_rating
        ]
    
    # Sort by popularity score if available, otherwise by rating
    if 'popularity_score' in cuisine_restaurants.columns:
        cuisine_restaurants = cuisine_restaurants.sort_values('popularity_score', ascending=False)
    elif 'rate_num' in cuisine_restaurants.columns:
        cuisine_restaurants = cuisine_restaurants.sort_values('rate_num', ascending=False)
    
    return cuisine_restaurants.head(top_n).reset_index(drop=True)

def recommend_by_location(location: str, 
                         top_n: int = 10,
                         cuisine_filter: Optional[str] = None) -> pd.DataFrame:
    \"\"\"Recommend restaurants by location\"\"\"
    
    if 'location' not in items.columns:
        raise ValueError("Location information not available")
    
    # Filter by location
    location_mask = items['location'].str.contains(location, case=False, na=False)
    location_restaurants = items[location_mask].copy()
    
    if len(location_restaurants) == 0:
        raise ValueError(f"No restaurants found in location: {location}")
    
    # Apply cuisine filter if specified
    if cuisine_filter:
        if 'cuisines' in location_restaurants.columns:
            cuisine_mask = location_restaurants['cuisines'].str.contains(
                cuisine_filter, case=False, na=False
            )
            location_restaurants = location_restaurants[cuisine_mask]
    
    # Sort by popularity
    if 'popularity_score' in location_restaurants.columns:
        location_restaurants = location_restaurants.sort_values('popularity_score', ascending=False)
    
    return location_restaurants.head(top_n).reset_index(drop=True)

print("Advanced recommendation variants ready.")
"""),

    mk_md('## 5. Recommendation Examples & Testing'),
    mk_code("""
# Test the recommendation system
print("=== Testing Recommendation System ===\\n")

try:
    # Get a sample restaurant for testing
    sample_restaurants = items.dropna(subset=['name']).head(5)
    
    if len(sample_restaurants) > 0:
        test_restaurant = sample_restaurants.iloc[0]['name']
        print(f"Testing with restaurant: '{test_restaurant}'")
        
        # Basic recommendation
        recommendations = recommend_similar(test_restaurant, top_n=5)
        print(f"\\nTop 5 similar restaurants:")
        display(recommendations)
        
        # Test cuisine-based recommendations if cuisines available
        if 'cuisines' in items.columns:
            sample_cuisine = items['cuisines'].dropna().iloc[0].split(',')[0].strip()
            print(f"\\nTop restaurants for cuisine '{sample_cuisine}':")
            cuisine_recs = recommend_by_cuisine(sample_cuisine, top_n=5)
            display(cuisine_recs[['name', 'cuisines', 'location']].head())
        
        # Test location-based recommendations if location available
        if 'location' in items.columns:
            sample_location = items['location'].dropna().iloc[0]
            print(f"\\nTop restaurants in '{sample_location}':")
            location_recs = recommend_by_location(sample_location, top_n=5)
            display(location_recs[['name', 'cuisines', 'location']].head())
            
    else:
        print("No valid restaurants found for testing")
        
except Exception as e:
    print(f"Testing failed: {e}")
    print("This might be due to missing data or feature matrix issues")

print("\\n=== Recommendation System Ready ===")
print("Available functions:")
print("- recommend_similar(restaurant_name, top_n=10)")
print("- recommend_by_cuisine(cuisine_type, top_n=10)")
print("- recommend_by_location(location, top_n=10)")
"""),
]
write_nb(NB_DIR / '03_model_training.ipynb', mt_cells, name='03_model_training.ipynb')

# 04_evaluation.ipynb
me_cells = [
    mk_md('# Comprehensive Recommendation System Evaluation'),
    mk_md('## Overview\nThis notebook implements multiple evaluation strategies for the recommendation system including content-based metrics, diversity analysis, and business relevance assessments.'),
    
    mk_code(f"""
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

OUT_DIR = Path(r"{OUT_DIR}")
DATA_PATH = Path(r"{DATA_PATH}")

print("Loading evaluation data...")
items = pd.read_csv(OUT_DIR / 'items.csv')
X = joblib.load(OUT_DIR / 'features_csr.joblib')
feature_info = joblib.load(OUT_DIR / 'feature_info.joblib')
raw_data = pd.read_csv(DATA_PATH, low_memory=False)

print(f"Items: {{len(items)}}")
print(f"Feature matrix: {{X.shape}}")
print(f"Raw data: {{raw_data.shape}}")
"""),

    mk_md('## 1. Content-Based Evaluation Metrics'),
    mk_code("""
# Normalize features for similarity computation
X_normalized = normalize(X, norm='l2')

def compute_precision_at_k(k_values=[5, 10, 20], sample_size=200):
    \"\"\"Compute Precision@K using cuisine overlap as ground truth\"\"\"
    
    # Prepare data for evaluation
    if 'cuisines' not in raw_data.columns:
        print("Warning: No cuisines column found for evaluation")
        return {}
    
    # Create mapping between items and raw data
    key_col = 'url' if ('url' in raw_data.columns and 'url' in items.columns) else 'name'
    
    raw_eval = raw_data.copy()
    items_eval = items.copy()
    
    raw_eval['eval_key'] = raw_eval[key_col].astype(str).str.lower().str.strip()
    items_eval['eval_key'] = items_eval[key_col].astype(str).str.lower().str.strip()
    
    # Merge to get cuisine information
    eval_data = items_eval.merge(
        raw_eval[['eval_key', 'cuisines']], 
        on='eval_key', 
        how='inner'
    )
    
    print(f"Evaluation dataset size: {len(eval_data)}")
    
    def parse_cuisines(cuisine_str):
        if pd.isna(cuisine_str):
            return set()
        return set([c.strip().lower() for c in str(cuisine_str).split(',') if c.strip()])
    
    results = {}
    sample_data = eval_data.sample(min(sample_size, len(eval_data)), random_state=42)
    
    for K in k_values:
        precisions = []
        
        for _, row in sample_data.iterrows():
            query_idx = int(row['_item_id'])
            query_cuisines = parse_cuisines(row['cuisines'])
            
            if len(query_cuisines) == 0:
                continue
            
            # Get similarities
            query_vec = X_normalized[query_idx]
            similarities = (X_normalized @ query_vec.T).toarray().ravel()
            similarities[query_idx] = -1  # Exclude self
            
            # Get top-K recommendations
            top_indices = np.argpartition(-similarities, range(K))[:K]
            
            # Calculate precision
            matches = 0
            for rec_idx in top_indices:
                rec_row = eval_data[eval_data['_item_id'] == rec_idx]
                if len(rec_row) > 0:
                    rec_cuisines = parse_cuisines(rec_row.iloc[0]['cuisines'])
                    if query_cuisines & rec_cuisines:  # Intersection
                        matches += 1
            
            precisions.append(matches / K)
        
        results[f'Precision@{K}'] = np.mean(precisions) if precisions else 0.0
        print(f"Precision@{K}: {results[f'Precision@{K}']:.3f} (n={len(precisions)})")
    
    return results

# Compute precision metrics
precision_results = compute_precision_at_k()
"""),

    mk_md('## 2. Diversity and Coverage Analysis'),
    mk_code("""
def analyze_recommendation_diversity(sample_size=100, top_k=10):
    \"\"\"Analyze diversity of recommendations\"\"\"
    
    sample_items = items.sample(min(sample_size, len(items)), random_state=42)
    
    all_recommendations = []
    cuisine_diversity = []
    location_diversity = []
    
    for _, row in sample_items.iterrows():
        query_idx = int(row['_item_id'])
        
        # Get recommendations
        query_vec = X_normalized[query_idx]
        similarities = (X_normalized @ query_vec.T).toarray().ravel()
        similarities[query_idx] = -1
        
        top_indices = np.argpartition(-similarities, range(top_k))[:top_k]
        rec_items = items[items['_item_id'].isin(top_indices)]
        
        all_recommendations.extend(top_indices)
        
        # Analyze cuisine diversity
        if 'cuisines' in items.columns:
            cuisines = []
            for _, rec in rec_items.iterrows():
                if pd.notna(rec['cuisines']):
                    cuisines.extend([c.strip() for c in rec['cuisines'].split(',')])
            cuisine_diversity.append(len(set(cuisines)))
        
        # Analyze location diversity  
        if 'location' in items.columns:
            locations = rec_items['location'].dropna().nunique()
            location_diversity.append(locations)
    
    # Calculate metrics
    total_items = len(items)
    unique_recommendations = len(set(all_recommendations))
    coverage = unique_recommendations / total_items
    
    results = {
        'catalog_coverage': coverage,
        'avg_cuisine_diversity': np.mean(cuisine_diversity) if cuisine_diversity else 0,
        'avg_location_diversity': np.mean(location_diversity) if location_diversity else 0,
        'total_unique_recs': unique_recommendations,
        'total_catalog_size': total_items
    }
    
    print("=== Diversity Analysis ===")
    print(f"Catalog Coverage: {coverage:.3f}")
    print(f"Average Cuisine Diversity per Recommendation Set: {results['avg_cuisine_diversity']:.2f}")
    print(f"Average Location Diversity per Recommendation Set: {results['avg_location_diversity']:.2f}")
    
    return results

diversity_results = analyze_recommendation_diversity()
"""),

    mk_md('## 3. Similarity Distribution Analysis'),
    mk_code("""
def analyze_similarity_distribution(sample_size=500):
    \"\"\"Analyze the distribution of similarity scores\"\"\"
    
    sample_indices = np.random.choice(len(items), min(sample_size, len(items)), replace=False)
    
    all_similarities = []
    top_similarities = []
    
    for query_idx in sample_indices:
        query_vec = X_normalized[query_idx]
        similarities = (X_normalized @ query_vec.T).toarray().ravel()
        similarities[query_idx] = -1  # Exclude self
        
        all_similarities.extend(similarities[similarities >= 0])
        top_similarities.append(np.max(similarities))
    
    # Create visualizations
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    
    # Overall similarity distribution
    axes[0].hist(all_similarities, bins=50, alpha=0.7, edgecolor='black')
    axes[0].set_title('Distribution of All Similarity Scores')
    axes[0].set_xlabel('Cosine Similarity')
    axes[0].set_ylabel('Frequency')
    axes[0].axvline(np.mean(all_similarities), color='red', linestyle='--', 
                   label=f'Mean: {np.mean(all_similarities):.3f}')
    axes[0].legend()
    
    # Top similarity distribution
    axes[1].hist(top_similarities, bins=30, alpha=0.7, edgecolor='black', color='orange')
    axes[1].set_title('Distribution of Highest Similarity Scores')
    axes[1].set_xlabel('Max Cosine Similarity')
    axes[1].set_ylabel('Frequency')
    axes[1].axvline(np.mean(top_similarities), color='red', linestyle='--',
                   label=f'Mean: {np.mean(top_similarities):.3f}')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()
    
    print("=== Similarity Analysis ===")
    print(f"Mean similarity score: {np.mean(all_similarities):.4f}")
    print(f"Std similarity score: {np.std(all_similarities):.4f}")
    print(f"Mean top similarity: {np.mean(top_similarities):.4f}")
    print(f"Min top similarity: {np.min(top_similarities):.4f}")
    print(f"Max top similarity: {np.max(top_similarities):.4f}")
    
    return {
        'mean_similarity': np.mean(all_similarities),
        'std_similarity': np.std(all_similarities),
        'mean_top_similarity': np.mean(top_similarities),
        'min_top_similarity': np.min(top_similarities),
        'max_top_similarity': np.max(top_similarities)
    }

similarity_stats = analyze_similarity_distribution()
"""),

    mk_md('## 4. Business Relevance Metrics'),
    mk_code("""
def evaluate_business_metrics():
    \"\"\"Evaluate business-relevant aspects of recommendations\"\"\"
    
    results = {}
    
    # Price diversity in recommendations
    if 'cost_for_two' in items.columns:
        sample_items = items.dropna(subset=['cost_for_two']).sample(min(100, len(items)), random_state=42)
        
        price_spreads = []
        for _, row in sample_items.iterrows():
            query_idx = int(row['_item_id'])
            query_price = row['cost_for_two']
            
            # Get recommendations
            query_vec = X_normalized[query_idx]
            similarities = (X_normalized @ query_vec.T).toarray().ravel()
            similarities[query_idx] = -1
            
            top_indices = np.argpartition(-similarities, range(10))[:10]
            rec_items = items[items['_item_id'].isin(top_indices)]
            rec_prices = rec_items['cost_for_two'].dropna()
            
            if len(rec_prices) > 0:
                price_spread = rec_prices.std() / rec_prices.mean() if rec_prices.mean() > 0 else 0
                price_spreads.append(price_spread)
        
        results['avg_price_diversity'] = np.mean(price_spreads) if price_spreads else 0
        print(f"Average Price Diversity (CV): {results['avg_price_diversity']:.3f}")
    
    # Rating quality of recommendations
    if 'rate_num' in items.columns:
        sample_items = items.dropna(subset=['rate_num']).sample(min(100, len(items)), random_state=42)
        
        avg_rec_ratings = []
        for _, row in sample_items.iterrows():
            query_idx = int(row['_item_id'])
            
            # Get recommendations
            query_vec = X_normalized[query_idx]
            similarities = (X_normalized @ query_vec.T).toarray().ravel()
            similarities[query_idx] = -1
            
            top_indices = np.argpartition(-similarities, range(10))[:10]
            rec_items = items[items['_item_id'].isin(top_indices)]
            rec_ratings = rec_items['rate_num'].dropna()
            
            if len(rec_ratings) > 0:
                avg_rec_ratings.append(rec_ratings.mean())
        
        results['avg_recommendation_rating'] = np.mean(avg_rec_ratings) if avg_rec_ratings else 0
        print(f"Average Rating of Recommendations: {results['avg_recommendation_rating']:.2f}")
    
    # Popularity bias analysis
    if 'votes' in items.columns:
        # Calculate popularity percentiles
        items_with_votes = items.dropna(subset=['votes'])
        popularity_percentiles = items_with_votes['votes'].quantile([0.2, 0.5, 0.8]).to_dict()
        
        sample_items = items_with_votes.sample(min(100, len(items_with_votes)), random_state=42)
        
        popularity_distributions = {'low': 0, 'medium': 0, 'high': 0}
        
        for _, row in sample_items.iterrows():
            query_idx = int(row['_item_id'])
            
            # Get recommendations
            query_vec = X_normalized[query_idx]
            similarities = (X_normalized @ query_vec.T).toarray().ravel()
            similarities[query_idx] = -1
            
            top_indices = np.argpartition(-similarities, range(10))[:10]
            rec_items = items[items['_item_id'].isin(top_indices)]
            
            for _, rec in rec_items.iterrows():
                if 'votes' in rec and pd.notna(rec['votes']):
                    votes = rec['votes']
                    if votes <= popularity_percentiles[0.2]:
                        popularity_distributions['low'] += 1
                    elif votes <= popularity_percentiles[0.8]:
                        popularity_distributions['medium'] += 1
                    else:
                        popularity_distributions['high'] += 1
        
        total_recs = sum(popularity_distributions.values())
        if total_recs > 0:
            for category in popularity_distributions:
                popularity_distributions[category] /= total_recs
        
        results['popularity_distribution'] = popularity_distributions
        print("Popularity Distribution in Recommendations:")
        for category, ratio in popularity_distributions.items():
            print(f"  {category.capitalize()}: {ratio:.3f}")
    
    return results

business_metrics = evaluate_business_metrics()
"""),

    mk_md('## 5. Evaluation Summary & Recommendations'),
    mk_code("""
def generate_evaluation_summary():
    \"\"\"Generate comprehensive evaluation summary\"\"\"
    
    print("\\n" + "="*60)
    print("           RECOMMENDATION SYSTEM EVALUATION SUMMARY")
    print("="*60)
    
    # Content Quality
    print("\\n📊 CONTENT QUALITY METRICS:")
    if precision_results:
        for metric, value in precision_results.items():
            print(f"  • {metric}: {value:.3f}")
    
    # Diversity & Coverage
    print("\\n🎯 DIVERSITY & COVERAGE:")
    print(f"  • Catalog Coverage: {diversity_results['catalog_coverage']:.3f}")
    print(f"  • Avg Cuisine Diversity: {diversity_results['avg_cuisine_diversity']:.2f}")
    print(f"  • Avg Location Diversity: {diversity_results['avg_location_diversity']:.2f}")
    
    # Similarity Quality
    print("\\n📈 SIMILARITY DISTRIBUTION:")
    print(f"  • Mean Similarity: {similarity_stats['mean_similarity']:.4f}")
    print(f"  • Mean Top Similarity: {similarity_stats['mean_top_similarity']:.4f}")
    print(f"  • Similarity Range: [{similarity_stats['min_top_similarity']:.3f}, {similarity_stats['max_top_similarity']:.3f}]")
    
    # Business Metrics
    print("\\n💼 BUSINESS RELEVANCE:")
    if 'avg_recommendation_rating' in business_metrics:
        print(f"  • Avg Recommendation Rating: {business_metrics['avg_recommendation_rating']:.2f}/5.0")
    if 'avg_price_diversity' in business_metrics:
        print(f"  • Price Diversity (CV): {business_metrics['avg_price_diversity']:.3f}")
    
    # Recommendations for improvement
    print("\\n🚀 RECOMMENDATIONS FOR IMPROVEMENT:")
    
    if precision_results and precision_results.get('Precision@10', 0) < 0.3:
        print("  • Consider tuning feature weights to improve content similarity")
    
    if diversity_results['catalog_coverage'] < 0.1:
        print("  • Low catalog coverage - consider popularity debiasing techniques")
    
    if similarity_stats['mean_top_similarity'] < 0.3:
        print("  • Low similarity scores - review feature engineering approach")
    
    if business_metrics.get('avg_recommendation_rating', 0) < 3.5:
        print("  • Consider adding quality filters to recommendations")
    
    print("\\n✅ EVALUATION COMPLETE")
    print("="*60)

# Generate final summary
generate_evaluation_summary()

# Save evaluation results
evaluation_results = {
    'precision_metrics': precision_results,
    'diversity_metrics': diversity_results,
    'similarity_stats': similarity_stats,
    'business_metrics': business_metrics,
    'feature_info': feature_info
}

joblib.dump(evaluation_results, OUT_DIR / 'evaluation_results.joblib')
print(f"\\nEvaluation results saved to: {OUT_DIR / 'evaluation_results.joblib'}")
"""),
]
write_nb(NB_DIR / '04_evaluation.ipynb', me_cells, name='04_evaluation.ipynb')

print('Notebooks generated in', NB_DIR)
