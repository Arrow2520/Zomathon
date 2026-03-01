import pandas as pd
import numpy as np
import random

print("Generating Synthetic User Personas...")

df_menu = pd.read_csv('dataset/final_zomato_menu_clean.csv')
cities = df_menu['City'].dropna().unique().tolist()

segments = ['Budget Student', 'Premium Professional', 'Family Weekend Orderer', 'Late Night Snacker', 'Cold Start']
segment_probs = [0.35, 0.25, 0.20, 0.15, 0.05]

NUM_USERS = 15000
users_data = []

np.random.seed(42)
random.seed(42)

for i in range(NUM_USERS):
    user_id = f"U_{str(i).zfill(5)}"
    segment = np.random.choice(segments, p=segment_probs)
    city = np.random.choice(cities)
    
    if segment == 'Cold Start':
        users_data.append({
            'user_id': user_id, 'city': city, 'user_segment': segment,
            'avg_order_value': np.nan, 'order_frequency_per_month': np.nan,
            'dessert_affinity': np.nan, 'beverage_affinity': np.nan, 'cold_start_flag': 1
        })
        continue

    if segment == 'Budget Student':
        aov = round(np.random.uniform(150, 300), 2)
        freq = np.random.randint(8, 20)
        dessert_aff = round(np.random.uniform(0.1, 0.3), 2) 
        bev_aff = round(np.random.uniform(0.3, 0.6), 2)
        
    elif segment == 'Premium Professional':
        aov = round(np.random.uniform(500, 1200), 2)
        freq = np.random.randint(4, 12)
        dessert_aff = round(np.random.uniform(0.5, 0.8), 2)
        bev_aff = round(np.random.uniform(0.6, 0.9), 2)
        
    elif segment == 'Family Weekend Orderer':
        aov = round(np.random.uniform(600, 1500), 2)
        freq = np.random.randint(2, 6)
        dessert_aff = round(np.random.uniform(0.6, 0.9), 2)
        bev_aff = round(np.random.uniform(0.4, 0.7), 2)
        
    elif segment == 'Late Night Snacker':
        aov = round(np.random.uniform(200, 500), 2)
        freq = np.random.randint(5, 15)
        dessert_aff = round(np.random.uniform(0.6, 0.95), 2)
        bev_aff = round(np.random.uniform(0.7, 0.95), 2)

    users_data.append({
        'user_id': user_id, 'city': city, 'user_segment': segment,
        'avg_order_value': aov, 'order_frequency_per_month': freq,
        'dessert_affinity': dessert_aff, 'beverage_affinity': bev_aff,
        'cold_start_flag': 0
    })

df_users = pd.DataFrame(users_data)
df_users.to_csv('synthetic_zomato_users.csv', index=False)
print(f"Generated {len(df_users)} user profiles.")