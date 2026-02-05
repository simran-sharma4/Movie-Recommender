import pandas as pd
import ast
import difflib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

df = pd.read_csv('tmdb_5000_movies.csv')

df = df.reset_index(drop=True)

def parse_genres(genres_str):
    if pd.isna(genres_str):
        return ''
    genres = ast.literal_eval(genres_str)
    return ' '.join([genre['name'] for genre in genres])

df['genres_parsed'] = df['genres'].apply(parse_genres)


df['overview'] = df['overview'].fillna('')
df['tagline'] = df['tagline'].fillna('')


df['content'] = df['genres_parsed'] + ' ' + df['overview'] + ' ' + df['tagline']


tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(df['content'])

cosine_sim = linear_kernel(tfidf_matrix, tfidf_matrix)

indices = pd.Series(df.index, index=df['title'])
indices = indices[~indices.index.duplicated(keep='first')]

# Recommendation Function

def get_recommendations(title, top_n=10):
    title = title.strip()
    
    # Check exact match
    if title not in indices:
        # Suggest close matches using difflib
        close_matches = difflib.get_close_matches(title, df['title'].tolist(), n=5, cutoff=0.6)
        if close_matches:
            return None, f"\nMovie not found. Did you mean:\n" + "\n".join([f"  • {m}" for m in close_matches])
        else:
            return None, "\nSorry, movie not found in the database."
    
    # Get index and similarity scores
    idx = indices[title]
    sim_scores = sorted(list(enumerate(cosine_sim[idx])), key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n + 1]  # exclude the movie itself
    
    movie_indices = [i[0] for i in sim_scores]
    recommendations = df.iloc[movie_indices][['title', 'vote_average', 'release_date']].copy()
    
    # Extract year from release_date
    recommendations['year'] = pd.to_datetime(recommendations['release_date'], errors='coerce').dt.year
    recommendations['year'] = recommendations['year'].fillna('Unknown').astype(str)
    
    # Final columns for display
    recommendations = recommendations[['title', 'year', 'vote_average']]
    
    return recommendations, None

if __name__ == "__main__":
    print("="*60)
    print("    MOVIE RECOMMENDATION SYSTEM (Content-Based)")
    print("="*60)
    print("Enter a movie title to get similar movie suggestions.")
    print("Type 'quit' to exit.\n")
    
    while True:
        user_input = input("Enter movie title: ")
        
        if user_input.lower() == 'quit':
            print("\nThank you for using the recommender! Goodbye!")
            break
        
        recs, error = get_recommendations(user_input, top_n=10)
        
        if error:
            print(error + "\n")
        else:
            print(f"\nTop 10 recommendations for '{user_input}':\n")
            for i, row in recs.iterrows():
                print(f"{i+1:2}. {row['title']} ({row['year']}) — Rating: {row['vote_average']:.1f}")
            print()
