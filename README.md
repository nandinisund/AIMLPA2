# What Drives the Price of a Used Car?

**Practical Application II, UC Berkeley Professional Certificate in Machine Learning & Artificial Intelligence**

📓 **Notebook:** [used_car_price_drivers.ipynb](used_car_price_drivers.ipynb)

## Overview

A used car dealership wants to know **what consumers value in a used car** so it can choose better inventory. Using 426,880 used car listings from Kaggle, I followed the **CRISP-DM** process (business understanding, data understanding, data preparation, modeling, evaluation and deployment). I built several cross-validated regression models to find which vehicle attributes make a car more or less expensive and by how much.

## 1. Business understanding

**Business question:** Which car attributes drive used car prices, and how should a dealer use this to choose inventory?

**Data problem:** I set this up as a **supervised regression** task.

- **Target:** `log(price)`. Prices are heavily skewed, so the log scale lets effects read as percentages.
- **Features:** 12 attributes: age, odometer, manufacturer, condition, cylinders, fuel, title status, transmission, drive, type, paint color and state.
- **Goal:** Find the model with the lowest **cross-validated RMSE**, then read its coefficients and feature importance to rank and size the price drivers.

## 2. Data understanding and 3. Data preparation

| Issue found | How I handled it |
|---|---|
| Prices of $0 (8% of rows) up to $3.7 billion | Kept listings priced between $1,000 and $100,000 |
| Odometer readings of 0 and up to 10 million miles | Kept 1 to 300,000 miles |
| Model years back to 1900 (classic cars) | Kept model year 1990 or later |
| About 30% of rows were re-posts of the same car | Removed duplicate listings |
| `size` was missing for 72% of rows, and `model` had about 30k messy free-text values | Dropped `size` and `model`. Also dropped `id`, `VIN` and `region` |
| 30–42% of `condition`, `cylinders`, `drive` and `paint_color` values were missing | Kept these rows and labeled the missing values `"unknown"` |
| Skewed price; non-linear effects of age and mileage | Used a log target, added an `age` feature and tested polynomial terms |

After cleaning, **252,863 listings** remained. I split the data 80/20 into a training set and a test set. Categorical features are one-hot encoded and numeric features are standardized inside scikit-learn pipelines.

## 4. Modeling

**Metric:** The main metric is the **5-fold cross-validated RMSE on log(price)**. It is the same squared-error loss the models minimize, and on a log scale it measures *relative* error, which matches how dealers think about margin. I also report R² and dollar errors on the test set.

| # | Model | CV RMSE (log price) |
|---|---|---|
| 0 | Baseline: always predict the mean price | 0.859 |
| 1 | Linear regression on age only | 0.635 |
| 2 | Multiple linear regression, all features | 0.426 |
| **3** | **Ridge + polynomial age/mileage terms (GridSearchCV: degree 1–5, alpha)** | **0.407** ✅ |
| 4 | Lasso (GridSearchCV over alpha, 40k-row sample) | 0.417 |
| 5 | Forward sequential feature selection (40k-row sample) | 0.417 |
| 6 | PCA + linear regression (GridSearchCV over components, 40k-row sample) | 0.429 |

![Model comparison](images/model_comparison.png)

## 5. Evaluation

I scored the selected **Ridge + polynomial model** once on the held-out test set:

- **R² = 0.78.** The 12 attributes explain about 78% of the variation in price.
- **Test RMSE = 0.406.** This matches the CV score, so the model generalizes and is not overfitted.
- **Median error is about 20%,** or roughly **$2,550** per car. The mean absolute error is about $4,500.

Forward selection and permutation importance gave the same ranking of drivers. Refitting the model on each CV fold changed every headline effect by less than one percentage point.

![Permutation importance](images/permutation_importance.png)

## 6. Findings for dealers

### What drives used car prices (each effect holds all other attributes equal)

| Rank | Driver | Effect on price |
|---|---|---|
| 1 | **Age** | About **−6.6% per year**. A typical car loses about a third of its value in 5 years |
| 2 | **Mileage** | About **−4% per 10,000 miles** |
| 3 | **Fuel** | **Diesel ≈ +98%** vs gas (mostly heavy-duty trucks). Hybrid and electric show no premium |
| 4 | **Brand** | **Lexus +38%, Toyota +19%**, Acura +17%, compared with **Nissan −15%, Kia −19%, Mitsubishi −22%** (all vs Ford) |
| 5 | **Engine** | 6 cylinders +20%, **8 cylinders +49%** vs 4 cylinders |
| 6 | **Type** | **Pickup/truck ≈ +38%**, SUV +14% vs sedan |
| 7 | **Drive** | **4WD +30%**, RWD +24% vs front-wheel drive |
| 8 | **Condition** | Excellent or like-new ≈ +10%. **Fair ≈ −41%** vs good |
| – | Title | Rebuilt −22%, **salvage −29%**, missing −47% vs clean |
| – | Paint color, transmission | Negligible |

![Category effects](images/category_effects.png)
![Brand effects](images/manufacturer_effects.png)
![Depreciation](images/depreciation_curves.png)

### Recommendations

1. **Buy younger, lower-mileage cars.** Age and mileage matter most, and cars lose value fastest in their first years. Cars that are 3–6 years old with average or low miles offer the best balance of purchase cost and resale value.
2. **Stock more trucks, pickups, 4WD and V6/V8 models.** They sell for 20–50% more than comparable sedans and front-wheel-drive cars. Diesel trucks command the highest premium.
3. **Favor brands that hold their value,** such as Toyota, Lexus, Acura and the German luxury brands. Don't overpay for brands that sell at a discount, such as Nissan, Kia, Hyundai, Chrysler and Mitsubishi.
4. **Recondition cars from "good" to "excellent"** to add about 10% to the price. Only buy fair-condition cars at about a 40% discount.
5. **Avoid salvage, rebuilt or missing titles** unless they are discounted by 25–50%.
6. **Ignore paint color.** It has almost no effect on price.
7. **Use the model as a pricing guide.** Flag cars listed well below their predicted value as buying opportunities, and cars priced above it as likely slow sellers.

### Next steps

- Add trim, options and accident or service history (for example, by decoding the VIN), plus a cleaned `model` field. Missing details like these cause most of the remaining error.
- Test non-linear models, such as gradient-boosted trees, to improve pricing accuracy. Keep the linear model to explain the drivers.
- Retrain the model regularly on recent listings, because used car prices changed sharply in 2021–22. Consider separate models for regional markets.

## Repository structure

```
├── README.md                       # Summary of findings (this file)
├── used_car_price_drivers.ipynb    # Full CRISP-DM analysis
├── requirements.txt                # Python dependencies
├── data/
│   └── vehicles.csv                # Kaggle used-car dataset (zipped vehicles.csv)
└── images/                         # Figures used in this README
```

