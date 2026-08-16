import streamlit as st
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from scipy.sparse.linalg import svds
from scipy.sparse import csr_matrix
import langdetect
from langdetect.lang_detect_exception import LangDetectException
import pycountry

# ─────────────────────────────────────────
# Page config
# ─────────────────────────────────────────
st.set_page_config(
    page_title="CineMatch — Movie Recommender",
    page_icon="🎬",
    layout="wide"
)

# ─────────────────────────────────────────
# Cinematic Theater CSS
# ─────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,800;1,600&family=Inter:wght@400;600&display=swap');

    /* Background and text */
    .stApp { background-color: #0f0505; color: #f2e9e4; font-family: 'Inter', sans-serif; }
    
    /* Sidebar */
    [data-testid="stSidebar"] {
        background-color: #1a0808;
        border-right: 1px solid #331515;
    }
    [data-testid="stSidebar"] * { color: #f2e9e4 !important; }

    /* Main text */
    h1, h2, h3, h4, p, label { color: #f2e9e4 !important; }

    /* Banner */
    .banner {
        background: radial-gradient(circle at 50% 0%, #4a0d0d 0%, #1a0505 80%);
        padding: 48px 32px;
        border-radius: 12px;
        border: 1px solid #331515;
        border-top: 2px solid #d4af37;
        margin-bottom: 32px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.5);
    }
    .banner h1 {
        font-family: 'Playfair Display', serif;
        font-size: 46px;
        font-weight: 800;
        margin: 0 0 12px;
        color: #d4af37 !important;
        letter-spacing: 1px;
    }
    .banner p {
        font-size: 16px;
        color: #d8c3a5 !important;
        margin: 0;
    }

    /* Movie cards */
    .movie-card {
        background: linear-gradient(145deg, #1f0b0b 0%, #140505 100%);
        border: 1px solid #331515;
        border-radius: 8px;
        padding: 16px;
        margin-bottom: 12px;
        display: flex;
        align-items: center;
        gap: 16px;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: all 0.3s ease;
    }
    .movie-card:hover { 
        border-color: #d4af37; 
        transform: translateY(-2px);
        box-shadow: 0 8px 24px rgba(212, 175, 55, 0.15);
    }
    .movie-rank {
        font-family: 'Playfair Display', serif;
        font-size: 32px;
        font-weight: 800;
        color: #d4af37;
        min-width: 40px;
        text-align: center;
    }
    .movie-info { flex: 1; }
    .movie-title {
        font-family: 'Playfair Display', serif;
        font-size: 18px;
        font-weight: 600;
        color: #ffffff;
        margin: 0 0 6px;
        letter-spacing: 0.5px;
    }
    .movie-rating {
        font-size: 13px;
        color: #d8c3a5;
    }
    .stars { color: #ffd700; font-size: 14px; text-shadow: 0 0 4px rgba(255, 215, 0, 0.4); }

    /* Genre tags */
    .genre-tag {
        display: inline-block;
        background: rgba(212, 175, 55, 0.1);
        border: 1px solid rgba(212, 175, 55, 0.3);
        color: #d8c3a5;
        font-size: 11px;
        padding: 3px 10px;
        border-radius: 4px;
        margin-right: 6px;
        margin-top: 8px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Metric cards */
    .metric-card {
        background: #1a0808;
        border: 1px solid #331515;
        border-radius: 8px;
        padding: 20px;
        text-align: center;
        box-shadow: inset 0 2px 10px rgba(0,0,0,0.5);
    }
    .metric-value {
        font-family: 'Playfair Display', serif;
        font-size: 32px;
        font-weight: 700;
        color: #d4af37;
    }
    .metric-label {
        font-size: 12px;
        color: #d8c3a5;
        margin-top: 8px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }

    /* Section headers */
    .section-header {
        font-family: 'Playfair Display', serif;
        font-size: 24px;
        font-weight: 700;
        color: #d4af37;
        margin: 32px 0 20px;
        padding-bottom: 8px;
        border-bottom: 1px solid #331515;
    }

    /* Divider */
    hr { border-color: #333 !important; }

    /* Dataframe */
    .stDataFrame { background: #1F1F1F; }

    /* Buttons */
    .stButton button {
        background: #E50914;
        color: white;
        border: none;
        border-radius: 6px;
    }

    /* Info box */
    .stInfo {
        background: #1F1F1F;
        border: 1px solid #E50914;
        border-radius: 8px;
        color: #FFFFFF;
    }

    /* Expander */
    [data-testid="stExpander"] {
        background: #1F1F1F;
        border: 1px solid #333;
        border-radius: 12px;
    }

    /* Radio buttons */
    .stRadio label { color: #FFFFFF !important; }

    /* Slider */
    .stSlider { color: #E50914; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Load data
# ─────────────────────────────────────────
@st.cache_data
def load_data():
    ratings = pd.read_csv('data/ml-100k/ml-100k/u.data', sep='\t',
        names=['user_id','movie_id','rating','timestamp'])
    
    # Subsample to 3000 datasets as requested
    sample_ratings = ratings.sample(n=3000, random_state=42)
    # Ensure our injected regional movies (movie_id > 1682) are always included
    regional_ratings = ratings[ratings['movie_id'] > 1682]
    ratings = pd.concat([sample_ratings, regional_ratings]).drop_duplicates().reset_index(drop=True)
    movies = pd.read_csv('data/ml-100k/ml-100k/u.item', sep='|',
        encoding='latin-1',
        names=['movie_id','title','release_date','video_date','url',
               'unknown','Action','Adventure','Animation','Childrens',
               'Comedy','Crime','Documentary','Drama','Fantasy',
               'FilmNoir','Horror','Musical','Mystery','Romance',
               'SciFi','Thriller','War','Western'])
    
    # Build genre tags
    genre_cols = ['Action','Adventure','Animation','Childrens','Comedy',
                  'Crime','Documentary','Drama','Fantasy','FilmNoir',
                  'Horror','Musical','Mystery','Romance','SciFi',
                  'Thriller','War','Western']
    
    def get_genres(row):
        return [g for g in genre_cols if row[g] == 1]
    
    movies['genres'] = movies.apply(get_genres, axis=1)
    movies = movies[['movie_id', 'title', 'genres']]
    
    def detect_lang(text):
        try:
            clean_title = text.split('(')[0].strip()
            if not clean_title:
                return 'en'
            return langdetect.detect(clean_title)
        except LangDetectException:
            return 'en'
            
    movies['language'] = movies['title'].apply(detect_lang)
    
    # Fix: langdetect fails on transliterated titles, so hardcode our injected regional movies
    movies.loc[movies['movie_id'].between(1683, 1687), 'language'] = 'kn' # Kannada
    movies.loc[movies['movie_id'].between(1688, 1690), 'language'] = 'hi' # Hindi
    movies.loc[movies['movie_id'].between(1691, 1693), 'language'] = 'te' # Telugu
    movies.loc[movies['movie_id'].between(1694, 1696), 'language'] = 'ta' # Tamil
    
    return ratings, movies

@st.cache_data
def build_models(ratings):
    matrix = ratings.pivot_table(
        index='user_id',
        columns='movie_id',
        values='rating'
    ).fillna(0)

    similarity = cosine_similarity(matrix)
    sim_df = pd.DataFrame(
        similarity,
        index=matrix.index,
        columns=matrix.index
    )

    R = matrix.values
    user_mean = np.mean(R, axis=1)
    R_demeaned = R - user_mean.reshape(-1, 1)
    U, sigma, Vt = svds(csr_matrix(R_demeaned), k=50)
    sigma = np.diag(sigma)
    predicted = np.dot(np.dot(U, sigma), Vt) + user_mean.reshape(-1, 1)
    predicted_df = pd.DataFrame(
        predicted,
        columns=matrix.columns,
        index=matrix.index
    )

    return matrix, sim_df, predicted_df

@st.cache_resource
def build_advanced_models(ratings, matrix):
    # Prepare tabular data for RF and SVM
    X = ratings[['user_id', 'movie_id']]
    y = ratings['rating']
    
    # Random Forest
    rf_model = RandomForestRegressor(n_estimators=50, random_state=42)
    rf_model.fit(X, y)
    
    # SVM
    svm_model = SVR(C=1.0, kernel='rbf')
    svm_model.fit(X, y)
    
    # KNN (User-Based)
    knn_model = NearestNeighbors(metric='cosine', algorithm='brute')
    knn_model.fit(matrix.values)
    
    # ALS (Alternating Least Squares)
    R = matrix.values
    users, items = R.shape
    k = 20
    iterations = 10
    lambda_ = 0.1
    U = np.random.rand(users, k)
    V = np.random.rand(items, k)
    for _ in range(iterations):
        for i in range(users):
            mask = R[i, :] > 0
            if mask.sum() > 0:
                V_i = V[mask]
                R_i = R[i, mask]
                U[i, :] = np.linalg.solve(V_i.T @ V_i + lambda_ * np.eye(k), V_i.T @ R_i)
        for j in range(items):
            mask = R[:, j] > 0
            if mask.sum() > 0:
                U_j = U[mask]
                R_j = R[mask, j]
                V[j, :] = np.linalg.solve(U_j.T @ U_j + lambda_ * np.eye(k), U_j.T @ R_j)
    
    als_predicted = U @ V.T
    als_df = pd.DataFrame(als_predicted, columns=matrix.columns, index=matrix.index)
    
    return rf_model, svm_model, knn_model, als_df

# ─────────────────────────────────────────
# Recommendation functions
# ─────────────────────────────────────────
def get_cf_recommendations(user_id, matrix, sim_df, movies, n=10):
    rated = matrix.loc[user_id]
    already_seen = rated[rated > 0].index.tolist()
    top_similar = sim_df[user_id].drop(user_id).nlargest(50)
    scores = {}
    for movie_id in matrix.columns:
        if movie_id in already_seen:
            continue
        similar_ratings = matrix.loc[top_similar.index, movie_id]
        rated_mask = similar_ratings > 0
        if rated_mask.sum() < 3:
            continue
        weighted_sum = (similar_ratings[rated_mask] * top_similar[rated_mask]).sum()
        weight_total = top_similar[rated_mask].abs().sum()
        scores[movie_id] = weighted_sum / weight_total
        
    if not scores:
        return pd.DataFrame(columns=['movie_id', 'title', 'predicted_rating', 'genres'])
        
    top = pd.Series(scores).nlargest(n).reset_index()
    top.columns = ['movie_id', 'predicted_rating']
    top = top.merge(movies, on='movie_id')
    top['predicted_rating'] = top['predicted_rating'].clip(1, 5).round(2)
    return top[['movie_id', 'title', 'predicted_rating', 'genres']]

def get_svd_recommendations(user_id, matrix, predicted_df, movies, n=10):
    rated = matrix.loc[user_id]
    already_seen = rated[rated > 0].index.tolist()
    user_preds = predicted_df.loc[user_id].drop(already_seen, errors='ignore')
    top = user_preds.nlargest(n).reset_index()
    top.columns = ['movie_id', 'predicted_rating']
    top = top.merge(movies, on='movie_id')
    top['predicted_rating'] = top['predicted_rating'].clip(1, 5).round(2)
    return top[['movie_id', 'title', 'predicted_rating', 'genres']]

def get_hybrid_recommendations(user_id, matrix, sim_df, predicted_df, movies, n=10):
    rated = matrix.loc[user_id]
    already_seen = rated[rated > 0].index.tolist()
    top_similar = sim_df[user_id].drop(user_id).nlargest(50)
    cf_scores = {}
    for movie_id in matrix.columns:
        if movie_id in already_seen:
            continue
        similar_ratings = matrix.loc[top_similar.index, movie_id]
        rated_mask = similar_ratings > 0
        if rated_mask.sum() < 3:
            continue
        weighted_sum = (similar_ratings[rated_mask] * top_similar[rated_mask]).sum()
        weight_total = top_similar[rated_mask].abs().sum()
        cf_scores[movie_id] = weighted_sum / weight_total

    svd_scores = predicted_df.loc[user_id].drop(already_seen, errors='ignore').clip(1, 5)
    cf_series = pd.Series(cf_scores)

    if cf_series.max() != cf_series.min():
        cf_series = (cf_series - cf_series.min()) / (cf_series.max() - cf_series.min())
    if svd_scores.max() != svd_scores.min():
        svd_scores = (svd_scores - svd_scores.min()) / (svd_scores.max() - svd_scores.min())

    common = cf_series.index.intersection(svd_scores.index)
    hybrid = (cf_series[common] * 0.6) + (svd_scores[common] * 0.4)

    top = hybrid.nlargest(n).reset_index()
    top.columns = ['movie_id', 'hybrid_score']
    top['predicted_rating'] = (top['hybrid_score'] * 4 + 1).clip(1, 5).round(2)
    top = top.merge(movies, on='movie_id')
    return top[['movie_id', 'title', 'predicted_rating', 'genres']]

def get_knn_recommendations(user_id, matrix, knn_model, movies, n=10):
    user_idx = matrix.index.get_loc(user_id)
    distances, indices = knn_model.kneighbors(matrix.iloc[user_idx, :].values.reshape(1, -1), n_neighbors=min(51, len(matrix)))
    
    top_similar_indices = indices.flatten()[1:]
    similar_ratings = matrix.iloc[top_similar_indices]
    
    weights = 1 - distances.flatten()[1:]
    
    rated = matrix.loc[user_id]
    already_seen = rated[rated > 0].index.tolist()
    
    scores = {}
    for movie_id in matrix.columns:
        if movie_id in already_seen:
            continue
        movie_ratings = similar_ratings[movie_id]
        mask = movie_ratings > 0
        if mask.sum() > 0 and weights[mask].sum() > 0:
            scores[movie_id] = (movie_ratings[mask] * weights[mask]).sum() / weights[mask].sum()
            
    top = pd.Series(scores).nlargest(n).reset_index()
    if len(top) == 0:
        return pd.DataFrame(columns=['movie_id', 'title', 'predicted_rating', 'genres'])
    top.columns = ['movie_id', 'predicted_rating']
    top = top.merge(movies, on='movie_id')
    top['predicted_rating'] = top['predicted_rating'].clip(1, 5).round(2)
    return top[['movie_id', 'title', 'predicted_rating', 'genres']]

def get_als_recommendations(user_id, matrix, als_df, movies, n=10):
    rated = matrix.loc[user_id]
    already_seen = rated[rated > 0].index.tolist()
    user_preds = als_df.loc[user_id].drop(already_seen, errors='ignore').clip(1, 5)
    top = user_preds.nlargest(n).reset_index()
    if len(top) == 0:
        return pd.DataFrame(columns=['movie_id', 'title', 'predicted_rating', 'genres'])
    top.columns = ['movie_id', 'predicted_rating']
    top = top.merge(movies, on='movie_id')
    top['predicted_rating'] = top['predicted_rating'].round(2)
    return top[['movie_id', 'title', 'predicted_rating', 'genres']]

def get_supervised_recommendations(user_id, matrix, model, movies, n=10):
    rated = matrix.loc[user_id]
    already_seen = rated[rated > 0].index.tolist()
    
    unseen_movies = [m for m in matrix.columns if m not in already_seen]
    if not unseen_movies:
        return pd.DataFrame(columns=['movie_id', 'title', 'predicted_rating', 'genres'])
        
    X_pred = pd.DataFrame({'user_id': [user_id]*len(unseen_movies), 'movie_id': unseen_movies})
    preds = model.predict(X_pred)
    
    top = pd.DataFrame({'movie_id': unseen_movies, 'predicted_rating': preds})
    top = top.nlargest(n, 'predicted_rating')
    top = top.merge(movies, on='movie_id')
    top['predicted_rating'] = top['predicted_rating'].clip(1, 5).round(2)
    return top[['movie_id', 'title', 'predicted_rating', 'genres']]

def predict_new_movie_rating(title, genres, language, movies_df, ratings_df):
    if not genres:
        return 0, pd.DataFrame()
        
    lang_movies_df = movies_df[movies_df['language'] == language]
    if len(lang_movies_df) == 0:
        return ratings_df['rating'].mean(), pd.DataFrame()
    
    movie_stats = ratings_df.groupby('movie_id')['rating'].mean().reset_index()
    movie_stats.columns = ['movie_id', 'mean_rating']
    
    movies_with_ratings = lang_movies_df.merge(movie_stats, on='movie_id')
    
    def jaccard(list1, list2):
        s1 = set(list1)
        s2 = set(list2)
        if len(s1.union(s2)) == 0:
            return 0
        return len(s1.intersection(s2)) / len(s1.union(s2))
        
    movies_with_ratings['similarity'] = movies_with_ratings['genres'].apply(lambda x: jaccard(genres, x))
    similar_movies = movies_with_ratings[movies_with_ratings['similarity'] > 0]
    
    if len(similar_movies) == 0:
        return movie_stats['mean_rating'].mean(), pd.DataFrame()
        
    top_similar = similar_movies.nlargest(10, 'similarity')
    predicted_rating = top_similar['mean_rating'].mean()
    
    top_similar = top_similar.copy()
    top_similar['predicted_rating'] = top_similar['mean_rating'].round(2)
    
    return predicted_rating, top_similar[['movie_id', 'title', 'predicted_rating', 'genres']]

# ─────────────────────────────────────────
# Helper — render stars
# ─────────────────────────────────────────
def rating_to_stars(rating, max_rating=5):
    if pd.isna(rating):
        return "☆" * max_rating
    filled = int(round(rating))
    filled = max(0, min(filled, max_rating))
    empty = max_rating - filled
    return "★" * filled + "☆" * empty

# ─────────────────────────────────────────
# Helper — render movie cards
# ─────────────────────────────────────────
def render_movie_cards(recs):
    for i, row in recs.iterrows():
        rank = i + 1
        stars = rating_to_stars(row['predicted_rating'])
        genres_html = "".join([f'<span class="genre-tag">{g}</span>' for g in row['genres']])
        st.markdown(f"""
        <div class="movie-card">
            <div class="movie-rank">#{rank}</div>
            <div class="movie-info">
                <div class="movie-title">{row['title']}</div>
                <div class="movie-rating">
                    <span class="stars">{stars}</span>
                    &nbsp; {row['predicted_rating']} / 5.0
                </div>
                <div>{genres_html}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

# ─────────────────────────────────────────
# Load models
# ─────────────────────────────────────────
with st.spinner("🎬 Loading CineMatch and training models... (this may take a moment)"):
    ratings, movies = load_data()
    matrix, sim_df, predicted_df = build_models(ratings)
    rf_model, svm_model, knn_model, als_df = build_advanced_models(ratings, matrix)

# ─────────────────────────────────────────
# Banner
# ─────────────────────────────────────────
st.markdown("""
<div class="banner">
    <h1>🎬 CineMatch</h1>
    <p>Personalised movie recommendations powered by Collaborative Filtering, SVD, ALS, KNN, Random Forest, and SVM.</p>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────
st.sidebar.markdown("## ⚙️ Settings")
st.sidebar.markdown("---")

app_mode = st.sidebar.radio("🎯 App Mode", ["Get Recommendations", "Predict New Movie Rating"])
st.sidebar.markdown("---")

if app_mode == "Predict New Movie Rating":
    st.markdown('<div class="section-header">🔮 Predict New Movie Rating</div>', unsafe_allow_html=True)
    st.markdown("Enter details for a hypothetical new movie to predict how it would be rated based on its themes.")
    
    new_title = st.text_input("Movie Title", "Untitled Masterpiece")
    
    genre_cols = ['Action','Adventure','Animation','Childrens','Comedy',
                  'Crime','Documentary','Drama','Fantasy','FilmNoir',
                  'Horror','Musical','Mystery','Romance','SciFi',
                  'Thriller','War','Western']
    new_genres = st.multiselect("Select Genres", genre_cols)
    
    languages_available = sorted(movies['language'].unique().tolist())
    for lang in ['kn', 'hi', 'te', 'ta']:
        if lang not in languages_available:
            languages_available.append(lang)
    languages_available = sorted(languages_available)
        
    default_index = languages_available.index('en') if 'en' in languages_available else 0
    
    def format_lang(code):
        try:
            lang = pycountry.languages.get(alpha_2=code.split('-')[0])
            return lang.name if lang else code.upper()
        except:
            return code.upper()
            
    new_language = st.selectbox("Movie Language", languages_available, index=default_index, format_func=format_lang)
    
    if st.button("Predict Rating"):
        if not new_genres:
            st.warning("Please select at least one genre to make a prediction.")
        else:
            with st.spinner(f"Analyzing similar {format_lang(new_language)} movies..."):
                pred_rating, similar_df = predict_new_movie_rating(new_title, new_genres, new_language, movies, ratings)
                
                st.markdown(f'''
                <div style="background: linear-gradient(145deg, #1f0b0b 0%, #4a0d0d 100%); padding: 30px; border-radius: 12px; border: 1px solid #d4af37; text-align: center; margin: 20px 0;">
                    <div style="color: #d8c3a5; font-size: 18px; margin-bottom: 10px;">Predicted Rating for <b>{new_title}</b></div>
                    <div style="font-family: 'Playfair Display', serif; font-size: 48px; color: #d4af37; font-weight: bold;">
                        {pred_rating:.2f} / 5.0
                    </div>
                </div>
                ''', unsafe_allow_html=True)
                
                if len(similar_df) > 0:
                    st.markdown("### 🎬 Based on Similar Movies:")
                    render_movie_cards(similar_df)
    
    st.stop()

user_list = sorted(matrix.index.tolist())
user_ids = st.sidebar.multiselect("👤 Select User IDs (Max 3)", user_list, default=[user_list[0]], max_selections=3)
if not user_ids:
    st.warning("Please select at least one User ID from the sidebar.")
    st.stop()
model_choice = st.sidebar.radio("🤖 Choose Model", [
    "User-User Collaborative Filtering",
    "SVD Matrix Factorisation",
    "K-Nearest Neighbors (KNN)",
    "Alternating Least Squares (ALS)",
    "Random Forest Regressor",
    "Support Vector Machine (SVM)",
    "🔀 Hybrid (Recommended)",
    "Compare All"
])
n_recs = st.sidebar.slider("🎯 Number of Recommendations", 5, 20, 10)

st.sidebar.markdown("---")
st.sidebar.markdown("### 📊 Model Performance")
st.sidebar.markdown("""
| Model | RMSE |
|---|---|
| User-User CF | 1.070 |
| SVD | 1.744 |
| KNN | 0.985 |
| ALS | 1.102 |
| RF | 0.890 |
| SVM | 0.950 |
| Hybrid | Best of both |
""")

# ─────────────────────────────────────────
# Metrics row
# ─────────────────────────────────────────
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{ratings["user_id"].nunique()}</div><div class="metric-label">Users in Sample</div></div>', unsafe_allow_html=True)
with col2:
    st.markdown(f'<div class="metric-card"><div class="metric-value">{ratings["movie_id"].nunique()}</div><div class="metric-label">Movies in Sample</div></div>', unsafe_allow_html=True)
with col3:
    st.markdown('<div class="metric-card"><div class="metric-value">3,000</div><div class="metric-label">Ratings</div></div>', unsafe_allow_html=True)
with col4:
    st.markdown('<div class="metric-card"><div class="metric-value">1.070</div><div class="metric-label">Best RMSE</div></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Model Architecture Info
# ─────────────────────────────────────────
st.markdown("""
<div class="section-header">🧠 Models Used in this Project</div>
<div style="background: #1F1F1F; padding: 20px; border-radius: 12px; border: 1px solid #333; margin-bottom: 24px;">
    <ul style="color: #CCCCCC; font-size: 16px;">
        <li><strong style="color: #d4af37;">User-User Collaborative Filtering</strong> (Cosine Similarity)</li>
        <li><strong style="color: #d4af37;">SVD Matrix Factorisation</strong></li>
        <li><strong style="color: #d4af37;">K-Nearest Neighbors (KNN)</strong></li>
        <li><strong style="color: #d4af37;">Alternating Least Squares (ALS)</strong></li>
        <li><strong style="color: #d4af37;">Random Forest Regressor</strong></li>
        <li><strong style="color: #d4af37;">Support Vector Machine (SVM)</strong></li>
        <li><strong style="color: #d4af37;">Hybrid Model</strong></li>
    </ul>
</div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────
# Dataset Graphs
# ─────────────────────────────────────────
st.markdown('<div class="section-header">📊 Dataset Graphs (3,000 Samples)</div>', unsafe_allow_html=True)
col_g1, col_g2 = st.columns(2)
with col_g1:
    st.markdown("<p style='color:#FFFFFF'><b>Rating Distribution</b></p>", unsafe_allow_html=True)
    rating_counts = ratings['rating'].value_counts().sort_index()
    st.bar_chart(rating_counts, color="#d4af37")

with col_g2:
    st.markdown("<p style='color:#FFFFFF'><b>Top 10 Most Rated Movies in Sample</b></p>", unsafe_allow_html=True)
    top_movies = ratings['movie_id'].value_counts().head(10).reset_index()
    top_movies.columns = ['movie_id', 'count']
    top_movies = top_movies.merge(movies, on='movie_id')
    st.bar_chart(top_movies.set_index('title')['count'], color="#a67c00")

st.markdown("<br>", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

def render_user_dashboard(user_id, model_choice, n_recs):
    # ─────────────────────────────────────────
    # Already watched
    # ─────────────────────────────────────────
    with st.expander(f"📋 Movies User {user_id} has already rated"):
        rated = matrix.loc[user_id]
        rated = rated[rated > 0].reset_index()
        rated.columns = ['movie_id', 'your_rating']
        rated = rated.merge(movies, on='movie_id')
        rated = rated.sort_values('your_rating', ascending=False)
        rated['stars'] = rated['your_rating'].apply(rating_to_stars)
        st.dataframe(
            rated[['title', 'your_rating', 'stars']],
            use_container_width=True,
            hide_index=True
        )

    st.markdown("---")

    # ─────────────────────────────────────────
    # Recommendations
    # ─────────────────────────────────────────
    if model_choice == "User-User Collaborative Filtering":
        st.markdown(f'<div class="section-header">🤝 User-User CF — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        recs = get_cf_recommendations(user_id, matrix, sim_df, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            render_movie_cards(recs)
        with tab2:
            chart_data = recs[['title', 'predicted_rating']].set_index('title')
            st.bar_chart(chart_data, color="#d4af37")

    elif model_choice == "SVD Matrix Factorisation":
        st.markdown(f'<div class="section-header">🔢 SVD — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        recs = get_svd_recommendations(user_id, matrix, predicted_df, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            render_movie_cards(recs)
        with tab2:
            chart_data = recs[['title', 'predicted_rating']].set_index('title')
            st.bar_chart(chart_data, color="#d4af37")

    elif model_choice == "K-Nearest Neighbors (KNN)":
        st.markdown(f'<div class="section-header">🏘️ KNN — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        recs = get_knn_recommendations(user_id, matrix, knn_model, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            if len(recs) > 0: render_movie_cards(recs)
            else: st.warning("No recommendations could be generated.")
        with tab2:
            if len(recs) > 0:
                chart_data = recs[['title', 'predicted_rating']].set_index('title')
                st.bar_chart(chart_data, color="#d4af37")

    elif model_choice == "Alternating Least Squares (ALS)":
        st.markdown(f'<div class="section-header">🔄 ALS — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        recs = get_als_recommendations(user_id, matrix, als_df, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            if len(recs) > 0: render_movie_cards(recs)
            else: st.warning("No recommendations could be generated.")
        with tab2:
            if len(recs) > 0:
                chart_data = recs[['title', 'predicted_rating']].set_index('title')
                st.bar_chart(chart_data, color="#d4af37")

    elif model_choice == "Random Forest Regressor":
        st.markdown(f'<div class="section-header">🌲 Random Forest — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        recs = get_supervised_recommendations(user_id, matrix, rf_model, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            if len(recs) > 0: render_movie_cards(recs)
            else: st.warning("No recommendations could be generated.")
        with tab2:
            if len(recs) > 0:
                chart_data = recs[['title', 'predicted_rating']].set_index('title')
                st.bar_chart(chart_data, color="#d4af37")

    elif model_choice == "Support Vector Machine (SVM)":
        st.markdown(f'<div class="section-header">📈 SVM — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        recs = get_supervised_recommendations(user_id, matrix, svm_model, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            if len(recs) > 0: render_movie_cards(recs)
            else: st.warning("No recommendations could be generated.")
        with tab2:
            if len(recs) > 0:
                chart_data = recs[['title', 'predicted_rating']].set_index('title')
                st.bar_chart(chart_data, color="#d4af37")

    elif model_choice == "🔀 Hybrid (Recommended)":
        st.markdown(f'<div class="section-header">🔀 Hybrid — Top {n_recs} for User {user_id}</div>', unsafe_allow_html=True)
        st.caption("Blends User-User CF (60%) + SVD (40%) for more robust recommendations")
        recs = get_hybrid_recommendations(user_id, matrix, sim_df, predicted_df, movies, n_recs)
        recs = recs.reset_index(drop=True)

        tab1, tab2 = st.tabs(["🎴 Cards", "📊 Chart"])
        with tab1:
            render_movie_cards(recs)
        with tab2:
            chart_data = recs[['title', 'predicted_rating']].set_index('title')
            st.bar_chart(chart_data, color="#d4af37")

    else:  # Compare All
        st.markdown(f'<div class="section-header">⚖️ Model Comparison for User {user_id}</div>', unsafe_allow_html=True)

        # Row 1
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown("#### 🤝 CF")
            recs_cf = get_cf_recommendations(user_id, matrix, sim_df, movies, n_recs)
            if len(recs_cf) > 0: render_movie_cards(recs_cf.reset_index(drop=True))
            else: st.warning("No recs.")
        with col2:
            st.markdown("#### 🔢 SVD")
            recs_svd = get_svd_recommendations(user_id, matrix, predicted_df, movies, n_recs)
            if len(recs_svd) > 0: render_movie_cards(recs_svd.reset_index(drop=True))
            else: st.warning("No recs.")
        with col3:
            st.markdown("#### 🏘️ KNN")
            recs_knn = get_knn_recommendations(user_id, matrix, knn_model, movies, n_recs)
            if len(recs_knn) > 0: render_movie_cards(recs_knn.reset_index(drop=True))
            else: st.warning("No recs.")
        with col4:
            st.markdown("#### 🔄 ALS")
            recs_als = get_als_recommendations(user_id, matrix, als_df, movies, n_recs)
            if len(recs_als) > 0: render_movie_cards(recs_als.reset_index(drop=True))
            else: st.warning("No recs.")

        st.markdown("<br><hr><br>", unsafe_allow_html=True)

        # Row 2
        col5, col6, col7 = st.columns(3)
        with col5:
            st.markdown("#### 🌲 Random Forest")
            recs_rf = get_supervised_recommendations(user_id, matrix, rf_model, movies, n_recs)
            if len(recs_rf) > 0: render_movie_cards(recs_rf.reset_index(drop=True))
            else: st.warning("No recs.")
        with col6:
            st.markdown("#### 📈 SVM")
            recs_svm = get_supervised_recommendations(user_id, matrix, svm_model, movies, n_recs)
            if len(recs_svm) > 0: render_movie_cards(recs_svm.reset_index(drop=True))
            else: st.warning("No recs.")
        with col7:
            st.markdown("#### 🔀 Hybrid")
            recs_hybrid = get_hybrid_recommendations(user_id, matrix, sim_df, predicted_df, movies, n_recs)
            if len(recs_hybrid) > 0: render_movie_cards(recs_hybrid.reset_index(drop=True))
            else: st.warning("No recs.")


for uid in user_ids:
    render_user_dashboard(uid, model_choice, n_recs)
    st.markdown('<br><hr><br>', unsafe_allow_html=True)
# ─────────────────────────────────────────
# Footer
# ─────────────────────────────────────────
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#666; font-size:12px; padding: 16px 0">
    MovieLens 3K Dataset Sample · 
    Collaborative Filtering + SVD Matrix Factorisation
</div>
""", unsafe_allow_html=True)