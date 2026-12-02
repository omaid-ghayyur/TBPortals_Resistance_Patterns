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


df=pd.read_csv(r"/content/drive/MyDrive/TB/filtered_dataset_preprocessed.csv")
df.columns


df.shape

comorbidity_cols = [
    'Anemia', 'Covid-19', 'Cytostatics', 'Diabetes', 'Hepatic diseases',
    'Hepatitis b', 'Hepatitis c', 'Hiv', 'Pneumoconiosis', 'Post-covid-19',
    'Psychiatric illness', 'Renal disease',
    'Systemically administered glucocorticoids', 'Tnf-α antagonists'
]

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

def cramers_v(x, y):
    confusion_matrix = pd.crosstab(x, y)
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k-1)*(r-1)) / (n-1))
    rcorr = r - ((r-1)**2) / (n-1)
    kcorr = k - ((k-1)**2) / (n-1)
    return np.sqrt(phi2corr / min((kcorr-1), (rcorr-1)))

results = {}

for col in comorbidity_cols:
    results[col] = cramers_v(df[col], df['type_of_resistance'])

correlation_df = pd.DataFrame(results.items(), columns=['Comorbidity', 'CramersV']).sort_values(by='CramersV', ascending=False)

print(correlation_df)

from scipy.stats import chi2_contingency
for col in comorbidity_cols:
    table = pd.crosstab(df[col], df['type_of_resistance'])
    chi2, p, dof, ex = chi2_contingency(table)
    print(f"{col}: p = {p:.4f}")

import seaborn as sns, matplotlib.pyplot as plt

plt.figure(figsize=(10,4))
sns.barplot(x='Comorbidity', y='CramersV', data=correlation_df, palette='viridis')
plt.xticks(rotation=45, ha='right')
plt.title('Comorbidities vs. Type of Resistance (Cramér’s V)')
plt.tight_layout()
plt.show()


from scipy.stats import pointbiserialr
import pandas as pd


df_corr = df.copy()


resistance_classes = df_corr['type_of_resistance'].unique()


results = []

for cls in resistance_classes:
    binary_target = (df_corr['type_of_resistance'] == cls).astype(int)
    for disease in comorbidity_cols:
        corr, _ = pointbiserialr(df_corr[disease], binary_target)
        results.append({
            'Resistance_Type': cls,
            'Comorbidity': disease,
            'Correlation': corr
        })

corr_df = pd.DataFrame(results)

corr_summary = (
    corr_df.groupby('Resistance_Type')
            .apply(lambda x: x.sort_values('Correlation', ascending=False))
            .reset_index(drop=True)
)

corr_summary

import seaborn as sns
import matplotlib.pyplot as plt

pivot_corr = corr_df.pivot(index='Comorbidity', columns='Resistance_Type', values='Correlation')

plt.figure(figsize=(10,6))
sns.heatmap(pivot_corr, annot=True, cmap='coolwarm', center=0)
plt.title("Comorbidity vs Type of Resistance (One-vs-Rest Correlation)")
plt.tight_layout()
plt.show()

import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

def cramers_v(confusion_matrix):
    """Compute Cramér's V statistic for categorical-categorical association."""
    chi2 = chi2_contingency(confusion_matrix)[0]
    n = confusion_matrix.sum().sum()
    phi2 = chi2 / n
    r, k = confusion_matrix.shape
    phi2corr = max(0, phi2 - ((k - 1)*(r - 1)) / (n - 1))
    rcorr = r - ((r - 1)**2) / (n - 1)
    kcorr = k - ((k - 1)**2) / (n - 1)
    return np.sqrt(phi2corr / min((kcorr - 1), (rcorr - 1)))


contingency = pd.crosstab(df['country'], df['type_of_resistance'])


cramers_v_value = cramers_v(contingency)
print(f"Overall association (Cramér's V) between Country and Type of Resistance: {cramers_v_value:.3f}")

from scipy.stats import pointbiserialr


resistance_classes = df['type_of_resistance'].unique()
countries = df['country'].unique()

results = []

for cls in resistance_classes:
    binary_target = (df['type_of_resistance'] == cls).astype(int)
    for country in countries:
        binary_country = (df['country'] == country).astype(int)
        corr, _ = pointbiserialr(binary_country, binary_target)
        results.append({
            'Country': country,
            'Resistance_Type': cls,
            'Correlation': corr
        })

country_corr_df = pd.DataFrame(results)

corr_summary = (
    country_corr_df.groupby('Resistance_Type')
                   .apply(lambda x: x.sort_values('Correlation', ascending=False).head(5))
                   .reset_index(drop=True)
)
corr_summary

import seaborn as sns
import matplotlib.pyplot as plt

pivot_corr = country_corr_df.pivot(index='Country', columns='Resistance_Type', values='Correlation')

plt.figure(figsize=(10,6))
sns.heatmap(pivot_corr, annot=True, cmap='coolwarm', center=0)
plt.title("Country vs Type of Resistance (Correlation Heatmap)")
plt.tight_layout()
plt.show()
