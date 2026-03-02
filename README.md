# Zomathon  
## Problem Statement 2: Cart Super Add-On (CSAO) Rail Recommendation System

**Team Name:** Databaez  

---

# 1. Executive Summary

Optimizing cart value through add-on recommendations is a delicate balance. Legacy rule-based systems often fail by ignoring real-time context, resulting in **“Recommendation Fatigue”** and cart abandonment.

To solve this, our team engineered a **Session-Based, Context-Aware, Two-Stage Machine Learning Recommendation Engine**. By mathematically modeling user affinities alongside real-time cart states, our system accurately predicts high-converting add-ons while strictly adhering to a **300ms latency budget**.

## Core Results

- **Business Impact:** Projected **+8.21% Average Order Value (AOV) Lift** (+₹26.11 per order)  
- **UX Protection:** Suppressed 50,000+ irrelevant popups, achieving a **93.3% reduction in user fatigue**  
- **Model Performance:** Validation **AUC = 0.93**, **Precision = 0.825**  
- **System Latency:** End-to-end inference in **< 50ms**

---

# 2. Ideation & Problem Formulation 

We framed this challenge not as a standard Matrix Factorization problem, but as a **Sequential, Context-Aware Classification Task**.

The core challenges outlined in the prompt—incomplete meal patterns, price sensitivity, and dynamic context—cannot be solved with static recommendations. We architected a system that recalculates the mathematical “friction” of an item every time the cart state changes.

For example:
- A ₹100 add-on to a ₹500 cart → low-friction “yes”
- The same ₹100 add-on to a ₹150 cart → high rejection probability

We deliberately prioritized **Precision over Recall**.

The UI constraint of *Non-intrusiveness* mandates that we only display the CSAO rail when we have high mathematical confidence in user acceptance, thereby protecting the Cart-to-Order (C2O) conversion metric.

---

# 3. Data Preparation & Feature Engineering 

Because no historical data was provided, we engineered a **logic-driven synthetic data pipeline** that mimics real-world food delivery dynamics.

## Menu Taxonomy

We applied a strict Regex-based NLP engine to **123,000+ Zomato menu items**, establishing a multi-level taxonomy:

- **Level 1:** Main / Beverage / Dessert  
- **Level 2:** Fast Food / Sweets  

This enables the model to understand meal completion logic (e.g., Curries require Indian Breads).

## Behavioral Personas

We generated **15,000 users** divided into distinct archetypes:

- Budget Student  
- Premium Professional  
- Late Night Snacker  
- Family Orderer  
- Cold Start  

Each persona was mathematically assigned:
- AOV budgets  
- Time preferences  
- Dessert affinity  
- Beverage affinity  

## Cart Simulator (State Machine)

We simulated **20,000 cart sessions**.

The target variable `is_accepted` was dynamically calculated using probabilities derived from:
- Hidden user affinities  
- Meal completion logic  
- Real-time price friction  

---

## Contextual Features Engineered

### 1. Price Relative to Cart

\[
\text{price\_relative\_to\_cart} = \frac{\text{candidate\_price}}{\text{current\_cart\_value} + 1}
\]

Measures economic friction.

### 2. Sequential Cart Flags

- `has_main`
- `has_drink`
- `cart_size`

These track real-time evolution of the cart.

---

# 4. Model Architecture & The “AI Edge”

To satisfy the strict 200–300ms latency budget at peak scale, we implemented an **industry-standard Two-Stage Architecture**.

---

## Stage 1: Candidate Generation (Retrieval — < 5ms)

We cannot run complex ML algorithms on 120,000 menu items instantly.

Stage 1 uses an **offline-calculated Affinity Matrix** based on statistical Lift:

\[
Lift(A, B) = \frac{P(A \cap B)}{P(A) \times P(B)}
\]

When a user adds an item:
- An **O(1) memory lookup**
- Instantly fetches top 20 correlated candidates

---

## Stage 2: Dynamic Ranking (LightGBM — < 40ms)

The 20 candidates are passed to a **Light Gradient Boosting Machine (LightGBM)** model.

LightGBM integrates:
- Historical user affinities
- Live session context
- Economic friction features

The model outputs:
- Acceptance probability (0.0 → 1.0)
- Top 5 ranked items rendered on the CSAO Rail

### Sequential Logic Handling

If user adds “Pepsi”:
- `has_drink` flips from 0 → 1
- LightGBM deprioritizes beverages
- Re-routes scoring toward desserts

---

# 5. Model Evaluation & Optimization 

Validated on a **20% temporally isolated holdout set (~78,000 interactions).**

## Metrics

- **Test AUC:** 0.9298  
- **Test Precision:** 0.8254  

This ensures:
- 4 out of 5 shown recommendations are relevant
- Minimal UX disruption

---

## Feature Importance Insights

Top predictive features:

1. `avg_order_value` (historical budget constraint)  
2. `price_relative_to_cart` (real-time economic friction)  
3. `dessert_affinity` & `beverage_affinity` (personalization)

Key Insight:  
**Context > Generic Food Preference**

---

# 6. System Design & Production Readiness 

## Latency Budget (< 50ms)

- Stage 1 Retrieval: 2–5ms (Redis / in-memory cache)
- Stage 2 Feature Alignment + LightGBM Inference: 30–40ms

---

## Cold Start Handling

Our architecture handles brand-new users natively.

- Stage 1: Purely cart-based (no history required)
- Stage 2: LightGBM processes NaN gracefully

If user history is missing:
- Model shifts weight entirely to:
  - Cart context
  - Economic friction

Ensuring safe, logical first-order recommendations.

---

# 7. Business Impact & A/B Testing Design 

## Financial Impact (AOV Lift)

Compared to baseline (no rail):

- Incremental AOV lift: **+₹26.11 per order**
- Percentage Lift: **+8.21%**
- Achieved without discounts

---

## Product UX Protection (Annoyance Reduction)

By optimizing for **Precision (0.82)**:

- Suppressed 50,000+ irrelevant popups
- 93.3% reduction in user fatigue
- Protected Cart-to-Order conversion

---

## Proposed A/B Testing Framework

- **Routing:** 90% Control, 10% Treatment  
- **Primary Metric:** AOV Lift per session  
- **Guardrail Metric:** Cart Abandonment Rate  

### Kill Switch Rule

If:

Treatment Abandonment Rate > Control + 0.5%

→ Automatically disable experiment

---

# 8. Acknowledgements & Data Attribution

The foundational dataset (`enhanced_zomato_dataset_clean.csv`) was built upon the **Zomato Restaurant Dataset** publicly available on Kaggle:

https://www.kaggle.com/datasets/gaurav/kumar2525/zomato-restaurant-dataset

Credits to the original author for curating static menu and pricing data.

All user behavioral data, temporal variables, and sequential cart interaction logs were synthetically generated and modeled by our team.