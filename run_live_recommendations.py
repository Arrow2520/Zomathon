import pandas as pd
import numpy as np
import lightgbm as lgb
from collections import defaultdict
from itertools import combinations

print("Initializing Recommendation Engine...")

users = pd.read_csv("dataset/synthetic_zomato_users.csv")
menu = pd.read_csv("dataset/final_zomato_menu_clean.csv")
orders = pd.read_csv("dataset/orders.csv")
logs = pd.read_csv("dataset/cart_interaction_logs.csv")

menu_lookup = menu.drop_duplicates(subset=["Item_Name"]).set_index("Item_Name")

print("Building Item Affinity Matrix...")
order_lists = orders.groupby('order_id')['item_id'].apply(list)
co_occurrence = defaultdict(int)
item_frequency = defaultdict(int)

for items in order_lists:
    unique_items = set(items)
    for item in unique_items:
        item_frequency[item] += 1
    for item_a, item_b in combinations(unique_items, 2):
        co_occurrence[(item_a, item_b)] += 1
        co_occurrence[(item_b, item_a)] += 1

total_orders = len(order_lists)
item_affinity_map = defaultdict(list)

for (item_a, item_b), pair_count in co_occurrence.items():
    lift = (pair_count / total_orders) / (
                (item_frequency[item_a] / total_orders) * (item_frequency[item_b] / total_orders))
    item_affinity_map[item_a].append((item_b, lift))

for item in item_affinity_map:
    item_affinity_map[item] = sorted(item_affinity_map[item], key=lambda x: x[1], reverse=True)


def get_candidates(cart_items, top_k=20):
    candidates = {}
    for item in cart_items:
        if item in item_affinity_map:
            for reco_item, score in item_affinity_map[item]:
                if reco_item not in cart_items:
                    candidates[reco_item] = candidates.get(reco_item, 0) + score
    sorted_candidates = sorted(candidates.items(), key=lambda x: x[1], reverse=True)
    return [item for item, score in sorted_candidates[:top_k]]


print("Training Context-Aware LightGBM Model...")
logs["current_cart_items"] = logs["current_cart_items"].astype(str).str.split(" | ")
logs["current_cart_categories"] = logs["current_cart_categories"].astype(str).str.split(" | ")

training = logs.merge(users.drop(columns=['user_segment', 'city']), on="user_id", how="left")
menu_features = menu.add_prefix("candidate_")
training = training.merge(menu_features, left_on="recommended_item", right_on="candidate_Item_Name", how="left")


def build_cart_features(row):
    cats = row["current_cart_categories"]
    return pd.Series({
        "cart_size": len(row["current_cart_items"]),
        "has_main": int("Main" in cats),
        "has_drink": int("Beverage" in cats),
        "has_dessert": int("Dessert" in cats),
        "unique_categories": len(set(cats)),
        "price_relative_to_cart": row["recommended_price"] / (row["current_cart_value"] + 1)
    })


training = pd.concat([training, training.apply(build_cart_features, axis=1)], axis=1)

features = [
    "user_segment", "city", "recommended_category_l1", "recommended_category_l2",
    "cart_size", "has_main", "has_drink", "has_dessert", "unique_categories",
    "price_relative_to_cart", "candidate_Item_Price", "candidate_Item_Votes",
    "avg_order_value", "dessert_affinity", "beverage_affinity"
]

X = pd.get_dummies(training[features], drop_first=True)
y = training["is_accepted"].astype(int)

TRAINING_COLUMNS = X.columns

train_data = lgb.Dataset(X, label=y)
model = lgb.train({"objective": "binary", "verbose": -1}, train_data, num_boost_round=100)

def get_live_recommendations(user_id, current_cart_items):
    user_data = users[users['user_id'] == user_id].iloc[0]

    cart_cats = [menu_lookup.loc[i, 'Level_1_Category'] if i in menu_lookup.index else 'Unknown' for i in
                 current_cart_items]
    cart_value = sum([menu_lookup.loc[i, 'Item_Price'] for i in current_cart_items if i in menu_lookup.index])

    candidates = get_candidates(current_cart_items, top_k=20)
    if not candidates:
        return pd.DataFrame()  

    inference_df = pd.DataFrame({'recommended_item': candidates})
    cand_features = menu.drop_duplicates(subset=["Item_Name"]).add_prefix("candidate_")
    inference_df = inference_df.merge(cand_features, left_on="recommended_item", right_on="candidate_Item_Name",
                                      how="left")

    inference_df['user_segment'] = user_data['user_segment']
    inference_df['city'] = user_data['city']
    inference_df['avg_order_value'] = user_data['avg_order_value']
    inference_df['dessert_affinity'] = user_data['dessert_affinity']
    inference_df['beverage_affinity'] = user_data['beverage_affinity']

    inference_df['cart_size'] = len(current_cart_items)
    inference_df['has_main'] = int("Main" in cart_cats)
    inference_df['has_drink'] = int("Beverage" in cart_cats)
    inference_df['has_dessert'] = int("Dessert" in cart_cats)
    inference_df['unique_categories'] = len(set(cart_cats))

    inference_df['recommended_category_l1'] = inference_df['candidate_Level_1_Category']
    inference_df['recommended_category_l2'] = inference_df['candidate_Level_2_Category']
    inference_df['recommended_price'] = inference_df['candidate_Item_Price']
    inference_df['price_relative_to_cart'] = inference_df['recommended_price'] / (cart_value + 1)

    X_inf = inference_df[features].copy()
    X_inf = pd.get_dummies(X_inf)
    X_inf = X_inf.reindex(columns=TRAINING_COLUMNS, fill_value=0)

    inference_df['ai_score'] = model.predict(X_inf)
    final_recos = inference_df.sort_values(by='ai_score', ascending=False)

    return final_recos[['recommended_item', 'recommended_category_l1', 'recommended_price', 'ai_score']].head(5)


if __name__ == "__main__":
    print("\n" + "="*50)
    print(" LIVE SYSTEM TEST - REGULAR VS COLD START ")
    print("="*50)

    premium_user = users[users['user_segment'] == 'Premium Professional']['user_id'].iloc[0]
    print(f"\nTEST 1: User {premium_user} (Premium Professional - High Budget/Affinities)")
    cart = ["Margherita Pizza", "Pepsi 500ML"]
    print(f"CART STATE: {cart}")
    recos = get_live_recommendations(premium_user, cart)
    print("CSAO Rail Recommendations:")
    print(recos.to_string(index=False) if not recos.empty else "No recommendations found.")

    print("\n" + "-"*50)

    cold_start_user = users[users['user_segment'] == 'Cold Start']['user_id'].iloc[0]
    print(f"\nTEST 2: User {cold_start_user} (Cold Start - BRAND NEW USER, NO HISTORY!)")
    cart = ["Chicken Hakka Noodles", "Pepsi 500ML"]
    print(f"CART STATE: {cart}")
    recos = get_live_recommendations(cold_start_user, cart)
    print("CSAO Rail Recommendations:")
    print(recos.to_string(index=False) if not recos.empty else "No recommendations found.")