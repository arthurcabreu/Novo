import pandas as pd
import numpy as np
from kagglehub import KaggleDatasetAdapter
from sklearn.preprocessing import LabelEncoder
import kagglehub
from sklearn import model_selection
from sklearn.model_selection import train_test_split
from sklearn.metrics import average_precision_score
from sklearn.metrics import brier_score_loss

import sklearn.metrics

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboos


#Caminho do banco de dados
file_path = "bank.csv"

df = kagglehub.load_dataset(
    KaggleDatasetAdapter.PANDAS,
    "rouseguy/bankbalanced",
    file_path
)

df.info()
df.describe()

# 1. New Column 1: Age category
df['age_category'] = pd.cut(df['age'], bins=[0, 25, 35, 45, 55, 65, 100], labels=['<25', '25-35', '35-45', '45-55', '55-65', '65+'])
# 2. New Column 2: Balance category
df['balance_category'] = pd.cut(df['balance'], bins=[-np.inf, 0, 1000, 5000, np.inf], labels=['Negative', 'Low', 'Medium', 'High'])
# 3. New Column 3: Duration category
df['duration_category'] = pd.cut(df['duration'], bins=[0, 100, 300, 600, np.inf], labels=['Short', 'Medium', 'Long', 'Very Long'])
# 4. New Column 4: Campaign type
df['campaign_type'] = df['campaign'].apply(lambda x: 'Low' if x <= 5 else 'High')
# 5. New Column 5: Previous interaction
df['previous_interaction'] = df['previous'].apply(lambda x: 'No Interaction' if x == 0 else 'Interaction')


def encode (df):
    for col in df.columns:
        if df[col].dtype == 'object' or df[col].dtype == 'category':
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col])
    return df 
df = encode(df)

df.columns
df.info()
# Split the data into Features & Targets
X = df.drop(columns='deposit', axis=1)
y = df['deposit']

# divisão treino teste
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.3,
    random_state=42
)

models = [
    DummyClassifier(),
    LogisticRegression(max_iter=1000),
    DecisionTreeClassifier(),
    KNeighborsClassifier(),
    GaussianNB(),
    SVC(probability=True),
    RandomForestClassifier(),
    xgboost.XGBClassifier(eval_metric="logloss")
]

results = []

for model in models:

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:,1]
    else:
        y_prob = y_pred

    tn, fp, fn, tp = sklearn.metrics.confusion_matrix(y_test, y_pred).ravel()

    specificity = tn / (tn + fp)

    results.append({
        "Modelo": model.__class__.__name__,
        "Accuracy": sklearn.metrics.accuracy_score(y_test, y_pred),
        "Precision": sklearn.metrics.precision_score(y_test, y_pred),
        "Recall": sklearn.metrics.recall_score(y_test, y_pred),
        "F1": sklearn.metrics.f1_score(y_test, y_pred),
        "ROC_AUC": sklearn.metrics.roc_auc_score(y_test, y_prob),
        "LogLoss": sklearn.metrics.log_loss(y_test, y_prob),
        "Average_Precision": average_precision_score(y_test, y_prob),
        "Balanced_Accuracy": sklearn.metrics.balanced_accuracy_score(y_test, y_pred),
        "Specificity": specificity,
        "MCC": sklearn.metrics.matthews_corrcoef(y_test, y_pred),
        "Kappa": sklearn.metrics.cohen_kappa_score(y_test, y_pred),
        "Brier_Score": brier_score_loss(y_test, y_prob)
    })


pd.DataFrame(results)