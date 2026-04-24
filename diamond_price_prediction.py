import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import pickle

#Load Dataset
df = pd.read_csv("diamonds.csv")

#Data PreProcessing
print("Shape:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nData Types:\n", df.dtypes)
print("\nMissing Values:\n", df.isnull().sum())
print("\nBasic Statistics:\n", df.describe())

#Data Cleaning
print(f"\nRows before removing zero dimensions: {len(df)}")
df = df[(df['x'] != 0) & (df['y'] != 0) & (df['z'] != 0)]
print(f"Rows after removing zero dimensions : {len(df)}")

# Remove duplicates
print(f"Duplicates found: {df.duplicated().sum()}")
df = df.drop_duplicates()
print(f"Rows after dropping duplicates: {len(df)}")

# Reset index after cleaning
df = df.reset_index(drop=True)

df['carat_original'] = df['carat'].copy()

#Feature Engineering
# Convert price from USD to INR (1 USD = 84 INR)
df['price_inr'] = df['price'] * 84

# Volume of diamond (length × width × depth)
df['volume'] = df['x'] * df['y'] * df['z']

# Price per carat — how expensive per unit weight
df['price_per_carat'] = df['price'] / df['carat']

# Dimension ratio — shape indicator
df['dimension_ratio'] = (df['x'] + df['y']) / (2 * df['z'])

# Carat category — weight bucket
bins   = [0, 0.5, 1.5, np.inf]
labels = ['Light', 'Medium', 'Heavy']
df['carat_category'] = pd.cut(df['carat'], bins=bins, labels=labels, right=True)

print("\nAfter Feature Engineering:")
print(df[['price_inr', 'volume', 'price_per_carat',
          'dimension_ratio', 'carat_category']].head())

#Outlier Detection and Transformation
numerical_cols_to_cap = [
    'depth', 'table', 'x', 'y', 'z',
    'volume', 'dimension_ratio', 'price_inr'
]

# --- Boxplots BEFORE capping ---
plt.figure(figsize=(18, 4))
for i, col in enumerate(numerical_cols_to_cap):
    plt.subplot(1, len(numerical_cols_to_cap), i + 1)
    sns.boxplot(y=df[col], color='skyblue')
    plt.title(col, fontsize=8)
    plt.tight_layout()
plt.suptitle("Boxplots BEFORE Outlier Capping", y=1.02)
plt.savefig("boxplots_before.png", dpi=100, bbox_inches='tight')
plt.show()

caps = {}
for col in numerical_cols_to_cap:
    Q1    = df[col].quantile(0.25)
    Q3    = df[col].quantile(0.75)
    IQR   = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    caps[col] = {'lower': lower, 'upper': upper}
    df[col]   = np.clip(df[col], lower, upper)

with open("caps.pkl", "wb") as f:
    pickle.dump(caps, f)

# --- Boxplots AFTER capping ---
plt.figure(figsize=(18, 4))
for i, col in enumerate(numerical_cols_to_cap):
    plt.subplot(1, len(numerical_cols_to_cap), i + 1)
    sns.boxplot(y=df[col], color='lightgreen')
    plt.title(col, fontsize=8)
    plt.tight_layout()
plt.suptitle("Boxplots AFTER Outlier Capping", y=1.02)
plt.savefig("boxplots_after.png", dpi=100, bbox_inches='tight')
plt.show()

#Skewness and Transformation
print("\nSkewness BEFORE transformation:")
for col in numerical_cols_to_cap:
    print(f"  {col:20s}: {df[col].skew():.3f}")

# Apply Yeo-Johnson PowerTransformer (works on negative values too)
from sklearn.preprocessing import PowerTransformer

# --- Transform FEATURES (exclude price_inr) ---
feature_cols_to_check = [c for c in numerical_cols_to_cap if c != 'price_inr']
skewed_cols = [c for c in feature_cols_to_check if abs(df[c].skew()) > 0.5]
print("\nSkewed feature columns:", skewed_cols)

pt_features = PowerTransformer(method='yeo-johnson')
df[skewed_cols] = pt_features.fit_transform(df[skewed_cols])

# Save feature transformer
with open("pt_features.pkl", "wb") as f:
    pickle.dump((pt_features, skewed_cols), f)

# --- Transform TARGET separately ---
pt_target = PowerTransformer(method='yeo-johnson')
df['price_inr'] = pt_target.fit_transform(
    df['price_inr'].values.reshape(-1, 1)
).ravel()

# Save target transformer
with open("pt_target.pkl", "wb") as f:
    pickle.dump(pt_target, f)

print("\nSkewness AFTER:")
for col in numerical_cols_to_cap:
    print(f"  {col:20s}: {df[col].skew():.3f}")

# Distribution plots after transformation
plt.figure(figsize=(18, 3))
for i, col in enumerate(numerical_cols_to_cap):
    plt.subplot(1, len(numerical_cols_to_cap), i + 1)
    plt.hist(df[col], bins=20, color='salmon', edgecolor='white')
    plt.title(col, fontsize=8)
    plt.tight_layout()
plt.suptitle("Distributions AFTER Skewness Treatment", y=1.02)
plt.savefig("distributions_after.png", dpi=100, bbox_inches='tight')
plt.show()

#EDA
# --- 1. Distribution Analysis  ---
# Plotting distributions for numerical features: price, carat, and dimensions (x, y, z)
cols_to_plot = ['price_inr', 'carat', 'x', 'y', 'z']
plt.figure(figsize=(15, 10))
for i, col in enumerate(cols_to_plot, 1):
    plt.subplot(2, 3, i)
    sns.histplot(df[col], kde=True, bins=30)
    plt.title(f'Distribution of {col}')
plt.tight_layout()
plt.show()

# --- 2. Categorical Feature Analysis ---
# Count plots for categorical features (cut, color, clarity)
cat_cols = ['cut', 'color', 'clarity']
plt.figure(figsize=(15, 5))
for i, col in enumerate(cat_cols, 1):
    plt.subplot(1, 3, i)
    sns.countplot(data=df, x=col, palette='viridis')
    plt.title(f'Count of {col}')
    plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# --- 3. Price Variation Analysis  ---
# Visualizing price variation across categorical features using boxplots
plt.figure(figsize=(18, 6))
for i, col in enumerate(cat_cols, 1):
    plt.subplot(1, 3, i)
    sns.boxplot(data=df, x=col, y='price_inr')
    plt.title(f'Price vs {col}')
plt.tight_layout()
plt.show()

# --- 4. Correlation & Relationship Analysis  ---
# Heatmap to detect multicollinearity among numerical features [cite: 268]
plt.figure(figsize=(10, 8))
numeric_df = df.select_dtypes(include=[np.number])
sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.show()

# Pairwise relationships to visualize relationships between physical dimensions and price 
# Sampling data for quicker visualization
sns.pairplot(df[['carat', 'x', 'y', 'z', 'price_inr']].sample(1000))
plt.suptitle('Pairwise Relationships', y=1.02)
plt.show()

# --- 5. Regression Analysis ---
# Carat vs. Price regression lineplot
plt.figure(figsize=(10, 6))
sns.regplot(data=df.sample(2000), x='carat', y='price_inr', scatter_kws={'alpha':0.3}, line_kws={'color':'red'})
plt.title('Regression Line: Carat vs. Price (INR)')
plt.show()

#Encoding
from sklearn.preprocessing import OrdinalEncoder

# cut: Fair < Good < Very Good < Premium < Ideal
cut_order     = ['Fair', 'Good', 'Very Good', 'Premium', 'Ideal']

# color: J (worst) → D (best)
color_order   = ['J', 'I', 'H', 'G', 'F', 'E', 'D']

# clarity: I1 (worst) → IF (best)
clarity_order = ['I1', 'SI2', 'SI1', 'VS2', 'VS1', 'VVS2', 'VVS1', 'IF']

# carat_category: Light < Medium < Heavy
carat_cat_order = ['Light', 'Medium', 'Heavy']

oe = OrdinalEncoder(
    categories=[cut_order, color_order, clarity_order, carat_cat_order]
)

df[['cut_enc', 'color_enc', 'clarity_enc', 'carat_cat_enc']] = oe.fit_transform(
    df[['cut', 'color', 'clarity', 'carat_category']]
)

with open("ordinal_encoder.pkl", "wb") as f:
    pickle.dump(oe, f)

# Drop original categorical columns (already encoded)
df.drop(columns=['cut', 'color', 'clarity', 'carat_category'], inplace=True)

# Also drop raw price (USD) — we use price_inr as target
df.drop(columns=['price'], inplace=True)

print("\nFinal columns after encoding:")
print(df.columns.tolist())
print(df.head(3))

# Save cleaned + encoded data
df.to_csv("diamonds_final.csv", index=False)

#Feature Selection using VIF
TARGET = 'price_inr'

# Separate features and target
y = df[TARGET]
X = df.drop(columns=['price_inr', 'price_per_carat'])
print("\nFeatures:", X.columns.tolist())
print("Target  :", TARGET)

# 8a. Correlation with target
corr_with_target = X.corrwith(y).abs().sort_values(ascending=False)
print("\nCorrelation with price_inr:\n", corr_with_target)

# 8b. VIF — drop features with VIF > 10 (multicollinear)
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler

# Temporarily scale to compute VIF
X_temp = StandardScaler().fit_transform(X)
vif_df = pd.DataFrame({
    'Feature': X.columns,
    'VIF'    : [variance_inflation_factor(X_temp, i) for i in range(X_temp.shape[1])]
}).sort_values('VIF', ascending=False)
print("\nVIF Table:\n", vif_df.to_string(index=False))

# Drop high-VIF features
high_vif_cols = vif_df[vif_df['VIF'] > 10]['Feature'].tolist()
print("\nDropping high-VIF columns:", high_vif_cols)
X = X.drop(columns=high_vif_cols)

print("Remaining features after VIF selection:", X.columns.tolist())

from sklearn.compose import ColumnTransformer

numerical_features = ['carat', 'depth', 'table', 'x', 'y', 'z',
                      'volume', 'price_per_carat', 'dimension_ratio']
# Keep only those that survived VIF selection
numerical_features = [c for c in numerical_features if c in X.columns]

ordinal_features   = ['cut_enc', 'color_enc', 'clarity_enc', 'carat_cat_enc']
ordinal_features   = [c for c in ordinal_features if c in X.columns]

print("\nNumerical cols to scale  :", numerical_features)
print("Ordinal cols (passthrough):", ordinal_features)

preprocessor = ColumnTransformer(transformers=[
    ('scale', StandardScaler(), numerical_features)
], remainder='passthrough')   

X_processed = preprocessor.fit_transform(X)

processed_col_names = numerical_features + ordinal_features
X_processed = pd.DataFrame(X_processed, columns=processed_col_names)

with open("preprocessor.pkl", "wb") as f:
    pickle.dump(preprocessor, f)

#Model Training
from sklearn.model_selection    import train_test_split
from sklearn.metrics            import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model       import LinearRegression
from sklearn.tree               import DecisionTreeRegressor
from sklearn.ensemble           import RandomForestRegressor
from sklearn.neighbors          import KNeighborsRegressor
from xgboost                    import XGBRegressor

X_train, X_test, y_train, y_test = train_test_split(
    X_processed, y, test_size=0.2, random_state=42
)
print(f"\nTrain size: {X_train.shape}  |  Test size: {X_test.shape}")

def evaluate_model(name, model, X_tr, X_te, y_tr, y_te):
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    mae  = mean_absolute_error(y_te, pred)
    rmse = np.sqrt(mean_squared_error(y_te, pred))
    r2   = r2_score(y_te, pred)
    print(f"\n  {name}")
    print(f"    MAE : ₹{mae:>12,.0f}")
    print(f"    RMSE: ₹{rmse:>12,.0f}")
    print(f"    R²  :  {r2:.4f}")
    return {"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2, "object": model}

print("\n" + "="*45)
print("  REGRESSION MODEL RESULTS")
print("="*45)

regression_results = []

regression_results.append(evaluate_model(
    "Linear Regression", LinearRegression(),
    X_train, X_test, y_train, y_test))

regression_results.append(evaluate_model(
    "Decision Tree", DecisionTreeRegressor(max_depth=10, random_state=42),
    X_train, X_test, y_train, y_test))

regression_results.append(evaluate_model(
    "Random Forest", RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    X_train, X_test, y_train, y_test))

regression_results.append(evaluate_model(
    "KNN", KNeighborsRegressor(n_neighbors=5),
    X_train, X_test, y_train, y_test))

regression_results.append(evaluate_model(
    "XGBoost", XGBRegressor(n_estimators=200, learning_rate=0.1,
                             max_depth=6, random_state=42, verbosity=0),
    X_train, X_test, y_train, y_test))

#ANN
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

tf.random.set_seed(42)

# Scale target for ANN stability
y_scaler = StandardScaler()
y_train_s = y_scaler.fit_transform(y_train.values.reshape(-1, 1)).ravel()
y_test_s  = y_scaler.transform(y_test.values.reshape(-1, 1)).ravel()

ann = keras.Sequential([
    layers.Dense(128, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dropout(0.2),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(32, activation='relu'),
    layers.Dense(1)
], name="ANN_Regression")

ann.compile(optimizer='adam', loss='mse', metrics=['mae'])

history = ann.fit(
    X_train, y_train_s,
    validation_split=0.1,
    epochs=50,
    batch_size=256,
    verbose=0,
    callbacks=[keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)]
)

ann_pred   = y_scaler.inverse_transform(ann.predict(X_test)).ravel()
ann_mae    = mean_absolute_error(y_test, ann_pred)
ann_rmse   = np.sqrt(mean_squared_error(y_test, ann_pred))
ann_r2     = r2_score(y_test, ann_pred)
print(f"\n  ANN (Keras/TensorFlow)")
print(f"    MAE : ₹{ann_mae:>12,.0f}")
print(f"    RMSE: ₹{ann_rmse:>12,.0f}")
print(f"    R²  :  {ann_r2:.4f}")

regression_results.append({
    "Model": "ANN", "MAE": ann_mae, "RMSE": ann_rmse, "R2": ann_r2, "object": ann
})

# ANN training loss plot
plt.figure(figsize=(8, 4))
plt.plot(history.history['loss'],     label='Train Loss')
plt.plot(history.history['val_loss'], label='Val Loss')
plt.title("ANN Training Loss"); plt.xlabel("Epoch"); plt.ylabel("MSE")
plt.legend(); plt.tight_layout()
plt.savefig("ann_loss.png", dpi=100)
plt.show()

metrics_df = pd.DataFrame([{k: v for k, v in r.items() if k != 'object'}
                            for r in regression_results])
metrics_df = metrics_df.sort_values('R2', ascending=False).reset_index(drop=True)
print("\n📊 Model Comparison:\n")
print(metrics_df.to_string(index=False))

# Bar chart comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
axes[0].bar(metrics_df['Model'], metrics_df['R2'], color='teal')
axes[0].set_title("R² Score (higher = better)")
axes[0].tick_params(axis='x', rotation=30)

axes[1].bar(metrics_df['Model'], metrics_df['RMSE'], color='salmon')
axes[1].set_title("RMSE ₹ (lower = better)")
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig("model_comparison.png", dpi=100)
plt.show()

best_ml = max([r for r in regression_results if r['Model'] != 'ANN'],
              key=lambda r: r['R2'])
print(f"\n Best ML Model: {best_ml['Model']} (R² = {best_ml['R2']:.4f})")

with open("best_regression_model.pkl", "wb") as f:
    pickle.dump(best_ml['object'], f)

ann.save("ann_model.keras")

with open("y_scaler.pkl", "wb") as f:
    pickle.dump(y_scaler, f)
