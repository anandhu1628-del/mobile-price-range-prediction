# 📱 Mobile Price Range Prediction

A machine learning classification project that predicts a mobile phone's **price range** (low, medium, high or very high) from its specifications, such as RAM, battery power, screen resolution, camera, and 3G/4G/WiFi support. The project includes a full data analysis report, compares four classifiers and looks at which features drive price. The best model, **KNN**, reached **95% accuracy**.

---

## 📌 Problem Statement

- **Task 1:** Prepare a complete data analysis report on the given data.
- **Task 2:** Predict a mobile's price range from its specifications, such as battery power, 3G, WiFi, Bluetooth and RAM.
- **Task 3:** Explain how the model can help the business grow, using factors including feature importance.

---

## 📂 Dataset

- **File:** `datasets_11167_15520_train.csv`
- **Size:** 2,000 phones × 21 columns, with no missing values and no duplicates
- **Target:** `price_range`: 0 = Low, 1 = Medium, 2 = High, 3 = Very High
- **Class balance:** perfectly balanced, with 500 phones in each price range

| Feature | Description |
|---|---|
| `battery_power` | Battery capacity (mAh) |
| `ram` | RAM (MB) |
| `int_memory` | Internal memory (GB) |
| `px_height`, `px_width` | Screen resolution (pixels) |
| `sc_h`, `sc_w` | Screen height and width (cm) |
| `pc`, `fc` | Primary and front camera (MP) |
| `clock_speed`, `n_cores` | Processor speed and number of cores |
| `mobile_wt`, `m_dep` | Weight and depth |
| `talk_time` | Longest talk time on one charge |
| `blue`, `wifi`, `three_g`, `four_g`, `dual_sim`, `touch_screen` | Yes/no features |

---

## 🛠️ Tech Stack

- **Language:** Python
- **Libraries:** pandas, NumPy, Matplotlib, Seaborn, scikit-learn, pickle
- **Environment:** Jupyter Notebook

---

## 🔄 Project Workflow

1. **Basic checks:** shape, data types, summary statistics, and missing-value and duplicate checks
2. **Exploratory data analysis:** price range compared with battery, RAM, resolution, screen size, cameras, memory, and 3G/4G
3. **Correlation analysis:** heatmap of all features
4. **Model building:** 80/20 train-test split, trained Logistic Regression, KNN, Decision Tree and Random Forest
5. **Evaluation:** accuracy, classification reports and confusion matrices
6. **Hyperparameter tuning:** GridSearchCV and RandomizedSearchCV for the Decision Tree and Random Forest
7. **Feature importance:** from the Decision Tree and Random Forest models
8. **Model saving:** saved the best model as `mobile_knn.pkl` and used it to predict a sample phone

---

## 📊 Key EDA Insights

- **RAM is the strongest driver of price.** Low-range phones average under 1,000 MB of RAM; very-high-range phones average over 3,000 MB.
- **Battery power** rises gradually with price range.
- **Pixel resolution** is higher in the expensive ranges, but it doesn't rise steadily from one range to the next.
- **Screen size, cameras and internal memory** are similar across all price ranges, so they have little effect on price.
- **4G phones** are most common in the very high price range.
- **Correlated feature pairs:** pixel height and width, screen height and width, front and primary camera, and 3G and 4G.

---

## 🤖 Model Performance

Test set: 400 phones (20%)

| Model | Accuracy |
|---|---|
| Logistic Regression | 0.63 |
| Decision Tree | 0.83 |
| Decision Tree (tuned, GridSearchCV) | 0.85 |
| Decision Tree (tuned, RandomizedSearchCV) | 0.85 |
| Random Forest | 0.89 |
| Random Forest (tuned, GridSearchCV) | 0.89 |
| Random Forest (tuned, RandomizedSearchCV) | 0.89 |
| **KNN (k = 10)** | **0.95** |

**Best model:** KNN Classifier with `k = 10`, at **95% accuracy**. It correctly classified every low-range phone in the test set (100% recall) and had 100% precision for very-high-range phones.

---

## 🔑 Feature Importance

From the Random Forest model:

| Rank | Feature | Note |
|---|---|---|
| 1 | `ram` | By far the most important, with an importance of about 0.47 |
| 2 | `battery_power` | |
| 3 | `px_height` | |
| 4 | `px_width` | |
| 5 | `mobile_wt` | |

The yes/no features (WiFi, 4G, Bluetooth, dual SIM, touch screen) have almost no effect on price range.

### 💼 Business Value
- **Product planning:** RAM, battery and screen resolution are the specifications that most move a phone into a higher price range, so upgrades to these give the best return.
- **Pricing new models:** the model can suggest the right price range for a new phone from its specifications before launch.
- **Competitive positioning:** compare a phone's predicted price range with competitors' phones that have similar specifications.

---

## 🔮 Making Predictions

```python
import pickle
import pandas as pd

with open("mobile_knn.pkl", "rb") as f:
    model = pickle.load(f)

phone = pd.DataFrame({
    "battery_power": [1500], "blue": [1], "clock_speed": [2.2], "dual_sim": [1],
    "fc": [5], "four_g": [1], "int_memory": [62], "m_dep": [0.6],
    "mobile_wt": [190], "n_cores": [8], "pc": [13], "px_height": [1300],
    "px_width": [1500], "ram": [3800], "sc_h": [15], "sc_w": [8],
    "talk_time": [20], "three_g": [1], "touch_screen": [1], "wifi": [1]
})

print(model.predict(phone))   # [3] → Very High price range
```

---

## 📁 Repository Structure

```
├── Mobile_Price_Prediction.ipynb      # EDA, model building, tuning, feature importance
├── datasets_11167_15520_train.csv     # Dataset
├── mobile_knn.pkl                     # Saved KNN model (optional)
└── README.md
```

---

## ▶️ How to Run

```bash
git clone https://github.com/anandhu1628-del/mobile-price-range-prediction.git
cd mobile-price-range-prediction
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
jupyter notebook Mobile_Price_Prediction.ipynb
```

---

## 🚀 Future Improvements

- Scale the features with StandardScaler. KNN and Logistic Regression are sensitive to scale, and Logistic Regression in particular would likely improve a lot.
- Use cross-validation to choose `k` for KNN, instead of the test set
- Try SVM and gradient boosting models (XGBoost, LightGBM)
- Deploy the model as a web app with Streamlit

---

## 🙋 Author

**Anandhu**
- GitHub: [anandhu1628-del](https://github.com/anandhu1628-del)
