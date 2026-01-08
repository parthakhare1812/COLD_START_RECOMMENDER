from mlxtend.frequent_patterns import apriori, association_rules
import pandas as pd

def train_association_model(basket_df):
    """
    Runs Apriori to find movie patterns.
    """
    print("🧠 Training Apriori Model (Identifying Patterns)...")
    
    # 1. Frequent Itemsets
    # min_support=0.07 means: "Only look at movies that appear in 7% of users' watchlists"
    frequent_itemsets = apriori(basket_df, min_support=0.07, use_colnames=True)
    
    if frequent_itemsets.empty:
        raise ValueError("No itemsets found! Try lowering min_support.")

    # 2. Association Rules
    # Metric 'lift' > 1.0 means the movies are correlated (not independent)
    rules = association_rules(frequent_itemsets, metric="lift", min_threshold=1.2)
    
    # Sort by Lift (Strength of association)
    rules = rules.sort_values(by='lift', ascending=False)
    
    print(f"   Found {len(rules)} association rules.")
    return rules