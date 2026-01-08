import pandas as pd

def load_and_pivot_data(ratings_path, movies_path):
    """
    Loads MovieLens data and pivots it into a User-Item matrix.
    Only keeps movies with at least 50 ratings to ensure rule quality.
    """
    print("📂 Loading MovieLens Data...")
    ratings = pd.read_csv(ratings_path)
    movies = pd.read_csv(movies_path)
    
    # Merge to get Movie Titles
    df = pd.merge(ratings, movies, on='movieId')
    
    # Filter: Only keep popular movies (Noise Reduction)
    # Apriori struggles with 9,000+ columns, so we keep the top ~500 most rated
    movie_counts = df.groupby('title')['rating'].count()
    popular_movies = movie_counts[movie_counts > 50].index
    
    df_filtered = df[df['title'].isin(popular_movies)]
    
    print(f"   Filtered down to {len(popular_movies)} popular movies.")
    
    # Pivot: User x Movie Matrix
    # We define a "Like" as a rating >= 3.0
    df_filtered['liked'] = df_filtered['rating'].apply(lambda x: 1 if x >= 3.0 else 0)
    
    basket = df_filtered.pivot_table(
        index='userId', 
        columns='title', 
        values='liked', 
        fill_value=0
    )
    
    # Ensure binary (sometimes pivot aggregates)
    basket = basket.applymap(lambda x: 1 if x > 0 else 0)
    
    print(f"   Basket Matrix Shape: {basket.shape}")
    return basket