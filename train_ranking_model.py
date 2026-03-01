import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_score, classification_report

print("Loading datasets...")
users = pd.read_csv("dataset/synthetic_zomato_users.csv")
menu = pd.read_csv("dataset/final_zomato_menu_clean.csv")
logs = pd.read_csv("dataset/cart_interaction_logs.csv")

print("Parsing cart states...")
logs["current_cart_items"] = logs["current_cart_items"].astype(str).str.split(" | ")
logs["current_cart_categories"] = logs["current_cart_categories"].astype(str).str.split(" | ")

print("Merging User Personas and Menu Features...")
training = logs.merge(users.drop(columns=['user_segment', 'city']), on="user_id", how="left")

menu_features = menu.add_prefix("candidate_")
training = training.merge(menu_features, left_on="recommended_item", right_on="candidate_Item_Name", how="left")

print("Engineering cart context features...")
def build_cart_features(row):
    categories = row["current_cart_categories"]
    return pd.Series({
        "cart_size": len(row["current_cart_items"]),
        "has_main": int("Main" in categories),
        "has_drink": int("Beverage" in categories),
        "has_dessert": int("Dessert" in categories),
        "unique_categories": len(set(categories)),
        "price_relative_to_cart": row["recommended_price"] / (row["current_cart_value"] + 1)
    })

cart_features = training.apply(build_cart_features, axis=1)
training = pd.concat([training, cart_features], axis=1)

training["label"] = training["is_accepted"].astype(int)

features_to_use = [
    "user_segment", "city", "recommended_category_l1", "recommended_category_l2",
    "cart_size", "has_main", "has_drink", "has_dessert", "unique_categories",
    "price_relative_to_cart", "candidate_Item_Price", "candidate_Item_Votes",
    "avg_order_value", "dessert_affinity", "beverage_affinity"
]

X = training[features_to_use]
y = training["label"]

X = pd.get_dummies(X, drop_first=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("\nTraining LightGBM Ranking Model...")
train_data = lgb.Dataset(X_train, label=y_train)
test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

params = {
    "objective": "binary",
    "metric": "auc",
    "boosting_type": "gbdt",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_depth": 5,
    "verbose": -1
}

model = lgb.train(
    params,
    train_data,
    valid_sets=[train_data, test_data],
    num_boost_round=200,
    callbacks=[lgb.early_stopping(stopping_rounds=20)]
)

print("\n=== FINAL MODEL EVALUATION ===")
y_pred_prob = model.predict(X_test)
y_pred_class = (y_pred_prob > 0.5).astype(int)

auc = roc_auc_score(y_test, y_pred_prob)
precision = precision_score(y_test, y_pred_class)

print(f"Test AUC (Area Under Curve): {auc:.4f} (Goal: > 0.75)")
print(f"Test Precision: {precision:.4f} (Accuracy of positive recommendations)")
print("\nClassification Report:")
print(classification_report(y_test, y_pred_class))

print("\nTop 5 Most Important Features driving Recommendations:")
importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importance()
}).sort_values(by='Importance', ascending=False)
print(importance.head())

print("\n" + "="*50)
print("BUSINESS IMPACT EVALUATION (AOV) 🚀 ")
print("="*50)

results = pd.DataFrame({
    'base_cart_value': X_test['current_cart_value'] if 'current_cart_value' in X_test.columns else training.loc[X_test.index, 'current_cart_value'],
    'recommended_price': X_test['candidate_Item_Price'],
    'actual_accepted': y_test,
    'model_predicts_show': y_pred_class
})

baseline_aov = results['base_cart_value'].mean()

results['revenue_gained'] = np.where(
    (results['model_predicts_show'] == 1) & (results['actual_accepted'] == 1),
    results['recommended_price'],
    0
)
results['new_cart_value'] = results['base_cart_value'] + results['revenue_gained']
new_aov = results['new_cart_value'].mean()

aov_lift_abs = new_aov - baseline_aov
aov_lift_pct = (aov_lift_abs / baseline_aov) * 100

print(f"1. Baseline AOV (No Rail):          ₹{baseline_aov:.2f}")
print(f"2. New AOV (Smart ML Rail):         ₹{new_aov:.2f}")
print("-" * 50)
print(f"MODEL AOV LIFT:                 +₹{aov_lift_abs:.2f} per order")
print(f"PERCENTAGE LIFT:                 +{aov_lift_pct:.2f}%")

dumb_annoyance = len(results[results['actual_accepted'] == 0])
smart_annoyance = len(results[(results['model_predicts_show'] == 1) & (results['actual_accepted'] == 0)])
annoyance_reduction = ((dumb_annoyance - smart_annoyance) / dumb_annoyance) * 100

print(f"\nUX METRIC: 'Annoyance Reduction'")
print(f"- Bad recommendations blocked:      {dumb_annoyance - smart_annoyance} popups prevented")
print(f"- Reduction in user fatigue:        {annoyance_reduction:.1f}% decrease in rejected popups")
print("="*50)