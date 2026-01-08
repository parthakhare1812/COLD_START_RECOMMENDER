def get_cold_start_recs(movie_name, rules, top_n=3):
    """
    Input: "Toy Story (1995)"
    Output: ["Aladdin (1992)", "Lion King, The (1994)"]
    """
    # Filter rules where the antecedent contains the input movie
    # Note: antecedents are frozensets, so we check for membership
    recs = rules[rules['antecedents'].apply(lambda x: movie_name in x)]
    
    if recs.empty:
        return []
    
    # Sort by Confidence (Likelihood of watching B given A)
    # We could also use Lift (Strength of connection)
    sorted_recs = recs.sort_values(by='confidence', ascending=False)
    
    # Extract unique recommendations
    results = []
    seen = set()
    
    for _, row in sorted_recs.iterrows():
        cons = list(row['consequents'])[0] # Get the recommended movie
        if cons not in seen and cons != movie_name:
            results.append((cons, row['confidence'], row['lift']))
            seen.add(cons)
            if len(results) >= top_n:
                break
                
    return results