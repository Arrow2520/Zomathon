import pandas as pd
import numpy as np
import random

print("Simulating Cart Interactions (The State Machine)...")

df_users = pd.read_csv('dataset/synthetic_zomato_users.csv')
df_menu = pd.read_csv('dataset/final_zomato_menu_clean.csv')

df_users['dessert_affinity'] = df_users['dessert_affinity'].fillna(0.1)
df_users['beverage_affinity'] = df_users['beverage_affinity'].fillna(0.1)

menu_grouped = dict(tuple(df_menu.groupby('Restaurant_Name')))
valid_restaurants = list(menu_grouped.keys())

NUM_SESSIONS = 10000
interaction_logs = []

np.random.seed(42)
random.seed(42)

for i in range(NUM_SESSIONS):
    user = df_users.sample(1).iloc[0]
    rest_name = random.choice(valid_restaurants)
    rest_menu = menu_grouped[rest_name]
    
    mains = rest_menu[rest_menu['Level_1_Category'].isin(['Main', 'Combo'])]
    if mains.empty: mains = rest_menu
        
    base_item = mains.sample(1).iloc[0]
    cart_items = [base_item['Item_Name']]
    cart_cats = [base_item['Level_1_Category']]
    cart_value = base_item['Item_Price']
    
    candidates = rest_menu[~rest_menu['Item_Name'].isin(cart_items)]
    
    for step in range(2):
        if candidates.empty: break
            
        add_ons = candidates[candidates['Level_1_Category'].isin(['Beverage', 'Dessert', 'Side', 'Snack'])]
        if add_ons.empty: add_ons = candidates
            
        cand = add_ons.sample(1).iloc[0]
        
        prob = 0.05
        
        if cand['Level_1_Category'] == 'Dessert': prob += user['dessert_affinity']
        elif cand['Level_1_Category'] == 'Beverage': prob += user['beverage_affinity']
        else: prob += 0.2
            
        if 'Curries' in base_item['Level_2_Category'] and cand['Level_2_Category'] == 'Indian Breads': prob += 0.4
        if 'Fast Food' in base_item['Level_2_Category'] and cand['Level_1_Category'] == 'Beverage': prob += 0.3
            
        price_ratio = cand['Item_Price'] / cart_value if cart_value > 0 else 1
        if price_ratio > 0.6: prob -= 0.4
        elif price_ratio < 0.2: prob += 0.1
            
        prob = max(0.01, min(0.95, prob))
        is_accepted = 1 if random.random() < prob else 0
        
        interaction_logs.append({
            'session_id': f"S_{str(i).zfill(6)}",
            'user_id': user['user_id'],
            'user_segment': user['user_segment'],
            'step': step + 1,
            'current_cart_items': " | ".join(cart_items),
            'current_cart_categories': " | ".join(cart_cats),
            'current_cart_value': round(cart_value, 2),
            'recommended_item': cand['Item_Name'],
            'recommended_category_l1': cand['Level_1_Category'],
            'recommended_category_l2': cand['Level_2_Category'],
            'recommended_price': cand['Item_Price'],
            'acceptance_probability_calc': round(prob, 3),
            'is_accepted': is_accepted
        })
        
        if is_accepted == 1:
            cart_items.append(cand['Item_Name'])
            cart_cats.append(cand['Level_1_Category'])
            cart_value += cand['Item_Price']
            candidates = candidates[~candidates['Item_Name'].isin(cart_items)]

df_logs = pd.DataFrame(interaction_logs)
df_logs.to_csv('cart_interaction_logs.csv', index=False)
print(f"Generated {len(df_logs)} sequential cart logs.")