import pandas as pd
import re

print("Cleaning and Categorizing Menu Data...")

df = pd.read_csv('dataset/enhanced_zomato_dataset_clean.csv')

def refined_categorize(row):
    item = str(row['Item_Name']).lower()
    
    if any(word in item for word in ['combo', 'thali', 'platter', 'meal', 'bento', 'box', '+', 'with']):
        if 'pizza' in item and 'pepsi' in item:
            return "Combo", "Fast Food Combo"
        return "Combo", "Combo Meal"
        
    if any(re.search(r'\b' + w + r'\b', item) for w in ['ice cream', 'sundae', 'gelato', 'kulfi', 'falooda', 'cake', 'brownie', 'cheesecake', 'mousse', 'pastry', 'croissant', 'tart', 'puff', 'gulab jamun', 'rasgulla', 'halwa', 'sweet', 'mithai', 'jalebi', 'rasmalai', 'rabdi', 'nutella', 'waffle', 'pancake', 'chocolate', 'choco', 'dessert', 'donut', 'doughnut']):
        return "Dessert", "Sweets"
        
    if any(re.search(r'\b' + w + r'\b', item) for w in ['coke', 'pepsi', 'sprite', 'fanta', 'shake', 'mojito', 'coffee', 'tea', 'drink', 'water', 'soda', 'lassi', 'beverage', 'juice', 'cooler', 'lemonade', 'crush', 'mocktail', 'frappe']):
        return "Beverage", "Cold/Hot Drinks"
        
    if any(re.search(r'\b' + w + r'\b', item) for w in ['roti', 'naan', 'paratha', 'kulcha', 'chapati', 'phulka']):
        return "Side", "Indian Breads"
    if any(re.search(r'\b' + w + r'\b', item) for w in ['fries', 'wedges', 'garlic bread', 'nachos', 'samosa', 'kachori', 'pakoda', 'chaat', 'momos', 'kebab', 'tikka', 'popcorn', 'wings', 'nuggets', 'cutlet', 'bhel', 'pav bhaji', 'chilli', 'manchurian', 'sev', 'poori', 'puri', 'roll', 'wrap', 'tacos', 'salad', 'soup', 'papad', 'raita', 'chunks', 'strips', 'shots', 'bites']):
        return "Snack", "Fast Food/Sides"
        
    if any(re.search(r'\b' + w + r'\b', item) for w in ['pizza', 'burger', 'sandwich', 'biryani', 'pulao', 'rice', 'khichdi', 'fried rice', 'jeera rice', 'masala', 'paneer', 'curry', 'dal', 'makhani', 'korma', 'gravy', 'handi', 'kadai', 'chole', 'rajma', 'pasta', 'noodles', 'chowmein', 'maggi', 'dosa', 'idli', 'penne', 'spaghetti', 'macaroni', 'curries', 'chicken', 'mutton', 'fish', 'prawn']):
        return "Main", "Mains"
        
    return "Main", "Uncategorized"

df['Level_1_Category'], df['Level_2_Category'] = zip(*df.apply(refined_categorize, axis=1))

cols_to_keep = [
    'Restaurant_Name', 'City', 'Item_Name', 'Cuisine', 
    'Level_1_Category', 'Level_2_Category', 'Prices', 
    'Is_Bestseller', 'Votes', 'Delivery_Rating'
]
df_clean = df[cols_to_keep].copy()

df_clean.rename(columns={
    'Prices': 'Item_Price',
    'Votes': 'Item_Votes',
    'Delivery_Rating': 'Restaurant_Delivery_Rating'
}, inplace=True)

df_clean = df_clean.drop_duplicates(subset=["Item_Name"])

df_clean.to_csv('final_zomato_menu_clean.csv', index=False)
print(f"Successfully cleaned menu. Saved {len(df_clean)} unique items.")