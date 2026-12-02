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


columns_to_keep = ['age_of_onset','gender','country','education','employment','case_definition','type_of_resistance','lung_localization','bactec_test','le_test','hain_test','lpaother_test','genexpert_test','outcome','treatment_status','regimen_drug','main_lineage']

df_selected = df[columns_to_keep]


df_selected.to_csv('/content/drive/MyDrive/TB/filtered_dataset2.csv', index=False)

print("✅ New dataset created successfully with selected columns!")
print("Shape of new dataset:", df_selected.shape)

for col in df_selected.columns:
    uniques = df_selected[col].unique()
    print(f"\n--- {col} ---")
    print(uniques)
    print(f"Total unique values: {len(uniques)}")

columns_to_drop = [
    'treatment_status','regimen_drug'
]


df_selected = df_selected.drop(columns=columns_to_drop, errors='ignore')

df_selected.shape

['age_of_onset','gender','country','education','employment','case_definition','type_of_resistance','lung_localization','bactec_test','le_test','hain_test','lpaother_test','genexpert_test','outcome','treatment_status','regimen_drug','main_lineage']

numeric_cols = [
    'age_of_onset'
]

for col in numeric_cols:
    if col in df_selected.columns:
        df_selected[col] = pd.to_numeric(df_selected[col], errors='coerce')

for col in numeric_cols:
    if col in df_selected.columns:
        df_selected[col].fillna(df_selected[col].mean(), inplace=True)


categorical_cols = df_selected.select_dtypes(include=['object']).columns
print("Columns to label encode:", list(categorical_cols))


le = LabelEncoder()
for col in categorical_cols:
    df_selected[col] = df_selected[col].astype(str)  
    df_selected[col] = le.fit_transform(df_selected[col])

df_selected.describe()

for col in df_selected.columns:
    uniques = df_selected[col].unique()
    print(f"\n--- {col} ---")
    print(uniques)
    print(f"Total unique values: {len(uniques)}")

for col in df_selected.columns:
  print(col,df_selected[col].isnull().sum())


import seaborn as sns
import matplotlib.pyplot as plt

correlations = {}


for col in df_selected.columns:
    if col == 'type_of_resistance':
        continue

    
    if pd.api.types.is_numeric_dtype(df_selected[col]):
        
        corr = df_selected[col].corr(df_selected['type_of_resistance'], method='spearman')
    else:
        
        le = LabelEncoder()
        encoded_col = le.fit_transform(df_selected[col].astype(str))
        corr = pd.Series(encoded_col).corr(df_selected['type_of_resistance'], method='spearman')

    correlations[col] = corr


corr_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Spearman_Correlation'])
corr_df = corr_df.sort_values(by='Spearman_Correlation', key=abs, ascending=False)

corr_df_plot = corr_df.set_index('Feature')


plt.figure(figsize=(12, 20))  
sns.heatmap(corr_df_plot, annot=True, cmap='coolwarm', center=0)
plt.title('Spearman Correlation of Features with type_of_resistance', fontsize=16)
plt.show()

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


df_plot = df_selected.copy()



corr_matrix = df_plot.corr(method='spearman')


plt.figure(figsize=(18, 15))  
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
plt.title('Spearman Correlation Heatmap of All Features', fontsize=16)
plt.show()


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

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


df_plot = df_selected.copy()



corr_matrix = df_plot.corr(method='pearson')


plt.figure(figsize=(18, 15))  
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
plt.title('Pearson Correlation Heatmap of All Features', fontsize=16)
plt.show()


import seaborn as sns
import matplotlib.pyplot as plt

correlations = {}


for col in df_selected.columns:
    if col == 'type_of_resistance':
        continue

    
    if pd.api.types.is_numeric_dtype(df_selected[col]):
        
        corr = df_selected[col].corr(df_selected['type_of_resistance'], method='kendall')
    else:
        
        le = LabelEncoder()
        encoded_col = le.fit_transform(df_selected[col].astype(str))
        corr = pd.Series(encoded_col).corr(df_selected['type_of_resistance'], method='kendall')

    correlations[col] = corr


corr_df = pd.DataFrame(list(correlations.items()), columns=['Feature', 'Kendall_Correlation'])
corr_df = corr_df.sort_values(by='Kendall_Correlation', key=abs, ascending=False)

corr_df_plot = corr_df.set_index('Feature')


plt.figure(figsize=(12, 20))  
sns.heatmap(corr_df_plot, annot=True, cmap='coolwarm', center=0)
plt.title('Kendall Correlation of Features with type_of_resistance', fontsize=16)
plt.show()

import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder


df_plot = df_selected.copy()



corr_matrix = df_plot.corr(method='kendall')


plt.figure(figsize=(18, 15))  
sns.heatmap(corr_matrix, annot=False, cmap='coolwarm', center=0)
plt.title('Kendall Correlation Heatmap of All Features', fontsize=16)
plt.show()
