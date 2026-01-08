from src.data_loader import load_and_pivot_data
from src.apriori_model import train_association_model
from src.recommender import get_cold_start_recs

def main():
    # 1. Load Data
    # Ensure you have 'movies.csv' and 'ratings.csv' in the data folder!
    try:
        basket = load_and_pivot_data('data/ratings.csv', 'data/movies.csv')
    except FileNotFoundError:
        print("❌ Error: Please download 'movies.csv' and 'ratings.csv' from MovieLens Small dataset.")
        return

    # 2. Train Model
    rules = train_association_model(basket)
    
    # 3. Interactive Loop
    print("\n🍿 COLD START RECOMMENDER READY")
    print("   (Type 'exit' to quit)")
    
    # List a few available movies for the user to try
    sample_movies = list(basket.columns[:5])
    print(f"   Try movies like: {sample_movies}")

    while True:
        user_input = input("\n👉 Enter a movie you liked (exact title): ")
        if user_input.lower() == 'exit':
            break
            
        # Try to find recommendations
        if user_input not in basket.columns:
            print("   ⚠️ Movie not found in popular list. Check spelling or try another.")
            continue
            
        recommendations = get_cold_start_recs(user_input, rules)
        
        if not recommendations:
            print("   ⚠️ No strong rules found for this movie yet.")
        else:
            print(f"   🎬 Because you watched '{user_input}', you might like:")
            for movie, conf, lift in recommendations:
                print(f"      - {movie} (Confidence: {conf:.0%}, Lift: {lift:.2f}x)")

if __name__ == "__main__":
    main()