# Import core libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import warnings
warnings.filterwarnings("ignore")

# ML libraries
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.cluster import KMeans
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score
from sklearn.ensemble import RandomForestClassifier

# Load CSV file
df = pd.read_csv("C:\\Users\student.MONITOR-15\Downloads\crocodile_dataset.csv")

# First look
df.head()
df.info()
df.describe(include="all")

print(df.columns)

df.isnull().sum()

df.head()

df.columns = [c.strip().lower().replace(' ', '_').replace('/', '_').replace('(', '').replace(')', '') for c in df.columns]

# expected columns mapping (in case user used slightly different names)
expected = {
'observation_id':'observation_id',
'common_name':'common_name',
'scientific_name':'scientific_name',
'family':'family',
'genus':'genus',
'observed_length_m':'observed_length_m',
'observed_weight_kg':'observed_weight_kg',
'age_class':'age_class',
'sex':'sex',
'date_of_observation':'date_of_observation',
'country_region':'country_region',
'habitat_type':'habitat_type',
'conservation_status':'conservation_status',
'observer_name':'observer_name',
'notes':'notes'
}



# If common alternative names exist, try to map
col_map = {}
for k,v in expected.items():
    for col in df.columns:
        if col == v:
            col_map[col] = v
        # try loose match
        if col.replace(' ', '_') == v:
            col_map[col] = v


# rename to expected where possible (no-op if already matching)
# (we won't force rename unknown columns)
# Ensure datetime
if 'date_of_observation' in df.columns:
    df['date_of_observation'] = pd.to_datetime(df['date_of_observation'], dayfirst=True, errors='coerce')

# Convert numeric columns
for num in ['observed_length_m','observed_weight_kg']:
    if num in df.columns:
        df[num] = pd.to_numeric(df[num], errors='coerce')

# Observation ID to int
if 'observation_id' in df.columns:
    df['observation_id'] = pd.to_numeric(df['observation_id'], errors='coerce').astype('Int64')

print('\nDtypes after conversion:')
print(df.dtypes)

print('\nShape:', df.shape)
print('\nMissing values per column:')
print(df.isnull().sum())



# Unique counts for categorical
cat_cols = [c for c in df.columns if df[c].dtype == 'object']
print('\nCategorical columns and unique counts:')
for c in cat_cols:
    print(c, df[c].nunique())

# %% [markdown]
# 5) Feature engineering
# - Create 'threatened' binary (1 if Vulnerable/Endangered/Critically Endangered)
# - Extract year, month, season from date
# - Create length_to_weight_ratio

# %%
if 'conservation_status' in df.columns:
    threatened_states = ['Vulnerable','Endangered','Critically Endangered']
    df['conservation_status'] = df['conservation_status'].astype(str)
    df['threatened'] = df['conservation_status'].apply(lambda x: 1 if x in threatened_states else 0)
else:
    df['threatened'] = pd.NA

if 'date_of_observation' in df.columns:
    df['obs_year'] = df['date_of_observation'].dt.year
    df['obs_month'] = df['date_of_observation'].dt.month
    df['obs_day'] = df['date_of_observation'].dt.day
    # approximate season in northern hemisphere
    def month_to_season(m):
        if pd.isna(m):
            return pd.NA
        m = int(m)
        if m in [12,1,2]:
            return 'Winter'
        if m in [3,4,5]:
            return 'Spring'
        if m in [6,7,8]:
            return 'Summer'
        return 'Autumn'
    df['season'] = df['obs_month'].apply(month_to_season)

# ratio
if 'observed_length_m' in df.columns and 'observed_weight_kg' in df.columns:
    df['length_weight_ratio'] = df['observed_length_m'] / (df['observed_weight_kg'] + 1e-6)

print('\nAdded derived features: threatened, obs_year, obs_month, season, length_weight_ratio (if available)')



import math

def show_fig():
    plt.tight_layout()
    plt.show()

plot_no = 1



if 'observed_length_m' in df.columns:
    plt.figure(figsize=(8,4))
    sns.histplot(df['observed_length_m'].dropna(), bins=20)
    plt.title(f"{plot_no}. Distribution of Observed Length (m)")
    show_fig()
    plot_no += 1



# 2) Histogram: Observed Weight
if 'observed_weight_kg' in df.columns:
    plt.figure(figsize=(8,4))
    sns.histplot(df['observed_weight_kg'].dropna(), bins=20)
    plt.title(f"{plot_no}. Distribution of Observed Weight (kg)")
    show_fig()
    plot_no += 1

# 3) Boxplot: Length by Age Class
if 'observed_length_m' in df.columns and 'age_class' in df.columns:
    plt.figure(figsize=(10,5))
    sns.boxplot(x='age_class', y='observed_length_m', data=df)
    plt.title(f"{plot_no}. Observed Length by Age Class")
    show_fig()
    plot_no += 1

 # 4) Boxplot: Weight by Sex
if 'observed_weight_kg' in df.columns and 'sex' in df.columns:
    plt.figure(figsize=(10, 5))
    sns.boxplot(x='sex', y='observed_weight_kg', data=df)
    plt.title(f"{plot_no}. Observed Weight by Sex")
    show_fig()
    plot_no += 1



# 5) Countplot: Age Class
if 'age_class' in df.columns:
    plt.figure(figsize=(8,4))
    sns.countplot(x='age_class', data=df, order=df['age_class'].value_counts().index)
    plt.title(f"{plot_no}. Counts by Age Class")
    show_fig()
    plot_no += 1



# 6) Countplot: Sex
if 'sex' in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x='sex', data=df, order=df['sex'].value_counts().index)
    plt.title(f"{plot_no}. Counts by Sex")
    show_fig()
    plot_no += 1








