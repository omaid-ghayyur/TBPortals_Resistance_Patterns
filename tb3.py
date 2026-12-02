from google.colab import drive
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import tensorflow as tf
from sklearn.neural_network import MLPClassifier
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.layers import Dropout
from tensorflow.keras import regularizers
from sklearn.metrics import confusion_matrix,accuracy_score,precision_score, recall_score, f1_score, classification_report, roc_auc_score,roc_curve
from sklearn import svm
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
import xgboost as xgb
import time
import joblib


df=pd.read_csv(r"/content/drive/MyDrive/TB/TB_Portals_Patient_Cases_August_2023.csv")
df.columns


columns_to_keep = ['age_of_onset','gender','country','education','employment','case_definition','type_of_resistance','lung_localization','bactec_test','le_test','hain_test','lpaother_test','genexpert_test','outcome','treatment_status','comorbidity', 'regimen_drug','main_lineage']
df_selected = df[columns_to_keep]



print("✅ New dataset created successfully with selected columns!")
print("Shape of new dataset:", df_selected.shape)

for col in df_selected.columns:
    uniques = df_selected[col].unique()
    print(f"\n--- {col} ---")
    print(uniques)
    print(f"Total unique values: {len(uniques)}")

columns_to_drop = [
    'treatment_status'
]


df_selected = df_selected.drop(columns=columns_to_drop, errors='ignore')

df_selected.shape


df_selected["drug_list"] = df_selected["regimen_drug"].apply(lambda x: [d.strip().capitalize() for d in x.split(",")])

df_selected

from itertools import chain

all_drugs = sorted(set(chain.from_iterable(df_selected["drug_list"])))
print(len(all_drugs), "unique drugs")
print(all_drugs)

from sklearn.preprocessing import MultiLabelBinarizer

mlb = MultiLabelBinarizer()
drug_df = pd.DataFrame(mlb.fit_transform(df_selected["drug_list"]), columns=mlb.classes_)


df_selected = pd.concat([df_selected, drug_df], axis=1)

df_selected.head(2)

df_selected.columns

columns_to_drop = ['regimen_drug','drug_list','treatment_status']

df_selected = df_selected.drop(columns=columns_to_drop, errors='ignore')

df_selected.shape


df_selected["comorbidity"] = df_selected["comorbidity"].fillna("None")

df_selected["diseases_list"] = df_selected["comorbidity"].apply(lambda x: [d.strip().capitalize() for d in x.split(",")])

df_selected.columns

from itertools import chain

all_diseases = sorted(set(chain.from_iterable(df_selected["diseases_list"])))
print(len(all_diseases), "unique diseases")
print(all_diseases)

exclude_terms = ["None", "Not specified", "Others"]

true_diseases = [d for d in all_diseases if d not in exclude_terms]
print(len(true_diseases),true_diseases)

from sklearn.preprocessing import MultiLabelBinarizer
import pandas as pd

mlb = MultiLabelBinarizer()


disease_df = pd.DataFrame(
    mlb.fit_transform(df_selected["diseases_list"]),
    columns=mlb.classes_,
    index=df_selected.index
)


disease_df = disease_df.drop(columns=[c for c in disease_df.columns if c in exclude_terms])


df_selected = pd.concat([df_selected, disease_df], axis=1)

df_selected.shape

df_selected.columns

columns_to_drop = ['diseases_list','comorbidity']

df_selected = df_selected.drop(columns=columns_to_drop, errors='ignore')

df_selected.shape


for col in df_selected.columns:
    uniques = df_selected[col].unique()
    print(f"\n--- {col} ---")
    print(uniques)
    print(f"Total unique values: {len(uniques)}")

from sklearn.preprocessing import LabelEncoder
import pandas as pd

numeric_cols = ['age_of_onset']


for col in numeric_cols:
    if col in df_selected.columns:
        df_selected[col] = pd.to_numeric(df_selected[col], errors='coerce')
        df_selected[col].fillna(df_selected[col].mean(), inplace=True)


categorical_cols = df_selected.select_dtypes(include=['object']).columns
print("Columns to label encode:", list(categorical_cols))


label_mappings = {}

for col in categorical_cols:
    le = LabelEncoder()
    df_selected[col] = df_selected[col].astype(str)  
    df_selected[col] = le.fit_transform(df_selected[col])

    
    mapping = dict(zip(le.classes_, le.transform(le.classes_)))
    label_mappings[col] = mapping

    
    print(f"\nColumn: {col}")
    for label, code in mapping.items():
        print(f"  {code} → {label}")

print("\n✅ Label encoding complete for all categorical columns.")

for col in df_selected.columns:
    uniques = df_selected[col].unique()
    print(f"\n--- {col} ---")
    print(uniques)
    print(f"Total unique values: {len(uniques)}")

for col in df_selected.columns:
  print(col,df_selected[col].isnull().sum())


scaler = StandardScaler()

non_cat_cols=['age_of_onset']

df_selected[non_cat_cols] = scaler.fit_transform(df_selected[non_cat_cols])

df_selected[non_cat_cols].describe().T[['mean', 'std']]


import matplotlib.pyplot as plt
import seaborn as sns

column_name = "age_of_onset"

if column_name in df_selected.columns:
    plt.figure(figsize=(6, 3))
    sns.boxplot(x=df_selected[column_name], color='skyblue')
    plt.title(f"Boxplot of {column_name}", fontsize=12)
    plt.xlabel(column_name)
    plt.tight_layout()
    plt.show()
else:
    print(f"⚠️ Column '{column_name}' not found in df_selected.")

import numpy as np
import pandas as pd

df_no_outliers = df_selected.copy()

for col in non_cat_cols:
    Q1 = df_no_outliers[col].quantile(0.25)
    Q3 = df_no_outliers[col].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    mean_value = df_no_outliers[col].mean()

    
    df_no_outliers[col] = np.where(
        (df_no_outliers[col] < lower_bound) | (df_no_outliers[col] > upper_bound),
        mean_value,
        df_no_outliers[col]
    )

print("✅ Outliers replaced with mean for all non-categorical columns.")

import matplotlib.pyplot as plt
import seaborn as sns

column_name = "age_of_onset"

if column_name in df_no_outliers.columns:
    plt.figure(figsize=(6, 3))
    sns.boxplot(x=df_no_outliers[column_name], color='skyblue')
    plt.title(f"Boxplot of {column_name}", fontsize=12)
    plt.xlabel(column_name)
    plt.tight_layout()
    plt.show()
else:
    print(f"⚠️ Column '{column_name}' not found in df_no_outliers.")


df_no_outliers.to_csv('/content/drive/MyDrive/TB/filtered_dataset_preprocessed.csv', index=False)


from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

drug_cols = ['Amikacin', 'Aminoglycosides - injectible agents', 'Amoxicillin-clavulanate', 'Antiretroviral therapy', 'Bedaquiline', 'Capreomycin', 'Clarithromycin', 'Clofazimine', 'Cotrimoxazol preventive', 'Cycloserine', 'Delamanid', 'Ethambutol', 'Ethionamide', 'Fluoroquinolones', 'Gatifloxacin', 'Gatifloxacin 0.5', 'Imipenem-cilastatin', 'Isoniazid', 'Kanamycin', 'Levofloxacin', 'Linezolid', 'Moxifloxacin', 'Mycobutin', 'Not reported', 'Ofloxacin', 'P-aminosalicylic acid', 'Pretomanid', 'Prothionamide', 'Pyrazinamide', 'Rifampicin', 'Streptomycin', 'Terizidone']

X_drugs = df_selected[drug_cols]


kmeans = KMeans(n_clusters=5, random_state=42)
df_selected["drug_cluster"] = kmeans.fit_predict(X_drugs)

pd.crosstab(df_selected["drug_cluster"], df_selected["type_of_resistance"], normalize='index')

df_selected.head()


from mlxtend.frequent_patterns import apriori, association_rules

frequent = apriori(X_drugs, min_support=0.05, use_colnames=True)
rules = association_rules(frequent, metric="lift", min_threshold=1.0)


rules.sort_values("lift", ascending=False).head(10)


import seaborn as sns
import matplotlib.pyplot as plt

correlations = {}


for col in df_selected.columns:
    if col == 'type_of_resistance':
        continue

    
    if pd.api.types.is_numeric_dtype(df_selected[col]):
        
        corr = df_selected[col].corr(df_selected['type_of_resistance'], method='pearson')
    else:
        
        le = LabelEncoder()
        encoded_col = le.fit_transform(df_selected[col].astype(str))
        corr = pd.Series(encoded_col).corr(df_selected['type_of_resistance'], method='pearson')

    correlations[col] = corr


corr_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Pearson_Correlation'])
corr_df = corr_df.sort_values(by='Pearson_Correlation', key=abs, ascending=False)

corr_df_plot = corr_df.set_index('Feature')


plt.figure(figsize=(12, 20))  
sns.heatmap(corr_df_plot, annot=True, cmap='coolwarm', center=0)
plt.title('Pearson Correlation of Features with type_of_resistance', fontsize=16)
plt.show()
