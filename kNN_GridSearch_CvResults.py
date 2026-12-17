from time import time
import matplotlib.pyplot as plt # til visualisering af diagrammer, plots og confusion matrixer
import seaborn as sns # til udregning af heatmaps, fx confusion matrix
import pandas as pd # til håndtering af datasæt som DataFrame, hvor dataframes gør det nemt at manipulere og analysere data
import numpy as np # til numeriske operationer og array-manipulationer, hvor arrays bruges til at gemme og manipulere data effektivt
from sklearn.neighbors import KNeighborsClassifier # til kNN-klassifikation
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.decomposition import PCA # hjælper med at visualisere vores 11 dimensioner til 2D
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, Normalizer, MinMaxScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.experimental import enable_iterative_imputer
from sklearn.impute import SimpleImputer, IterativeImputer

# lav en timer der viser tiden det tager at køre koden
start_time = time()

# Indlæs heart-datasættet
heart = pd.read_csv("heart.csv")

# Tager alle nuller i cholesterol (og i resting BP, men der er legit kun et sted hvor der er 0) og laver dem om til NaN'er.
# de skal være NaN og ikke 0 fordi 0-værdier kan faktisk være legit i nogle kolonner (som FastingBS og OldPeak), og dem vil vi ikke impute på
heart["Cholesterol"] = heart["Cholesterol"].replace(0,np.nan)
heart["RestingBP"] = heart["RestingBP"].replace(0,np.nan)

# nonnumeric_features = [1, 2, 6, 8, 10]
# numeric_features = [0, 3, 4, 5, 7, 9]

nonnumeric_features = [1, 2, 8]
numeric_features = [0, 3, 4, 5]



#onehot encoding for kategoriske features
encoder = OneHotEncoder()
X_categorical = encoder.fit_transform(heart.iloc[:, nonnumeric_features]).toarray()
X_numerical = heart.iloc[:, numeric_features].values



# Gemmer vores matrix, som er en liste af en liste
X = np.hstack((X_numerical, X_categorical))
y = heart.iloc[:, -1].values



# Opdel data i trænings- og testdata
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42,
    stratify=y
)
# https://www.geeksforgeeks.org/machine-learning/stratified-sampling-in-machine-learning/
# Vores data er rimelig lige, men stratify gør en lille forskel

# Pipeline for kNN med RobustScaler og GridSearchCV
knn_pipe = Pipeline([
    #('imputer', SimpleImputer(strategy="median", add_indicator=True)),
    ("imputer", IterativeImputer()),
    ('scaler', StandardScaler()),
    ('knn', KNeighborsClassifier())
])
last_k = 100
params = [{'knn__n_neighbors': list(range(1, last_k+1, 2)),
         'knn__weights': ['uniform', 'distance'],
         'knn__p': [1, 2],
         'scaler': [StandardScaler(), RobustScaler()],
         "imputer": [SimpleImputer(strategy="median", add_indicator=True),
                     IterativeImputer(initial_strategy="median", add_indicator=True,
                                      random_state=43)]
}]


# Udfør grid search for at finde de bedste hyperparametre for kNN
print("Starting grid search...")
grid_search = GridSearchCV(knn_pipe, params, cv=5, scoring='accuracy', n_jobs=-1,
                           return_train_score=True)
grid_search.fit(X_train, y_train)


# Evaluering på testdata med de bedste parametre
best_model = grid_search.best_estimator_
y_pred_best = best_model.predict(X_test)
accuracy_best = accuracy_score(y_test, y_pred_best)
cm = confusion_matrix(y_test, y_pred_best)
print(f"Test accuracy with best parameters: {accuracy_best:.5f}")
print(f"Confusion matrix:\n{cm}")
print(f"Classification report:\n{classification_report(y_test, y_pred_best)}")


# Her tager vi og laver en liste af vores numeric_features' navne, så det samme på nonnumeric_features og så sætter vi vores indicator fra imputeren
kolonne_navne = list(heart.columns[numeric_features]) + list(encoder.get_feature_names_out(heart.columns[nonnumeric_features])) + ["Cholesterol_missing"]
# print(kolonne_navne)

cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
cm_percent = cm_normalized * 100


# Confusion matrix: Vis antal med navnene TN, FP, FN og TP
if cm.shape == (2, 2):
    cell_names = np.array([["TN", "FP"], ["FN", "TP"]])
    count_annotations = np.array([
        [f"{cell_names[i, j]}\n{cm[i, j]}" for j in range(2)]
        for i in range(2)
    ])
else:
    count_annotations = cm.astype(str)

# Vis begge confusion matrixer i samme vindue
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
sns.heatmap(cm, annot=count_annotations, fmt="", cmap="Blues", cbar=False, ax=axes[0])
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")
axes[0].set_title(f"Confusion Matrix (antal) - kNN, k={grid_search.best_params_['knn__n_neighbors']}")

# Vis de samme værdier som procenter af hver faktisk klasse
sns.heatmap(cm_percent, annot=True, fmt=".1f", cmap="Blues", vmin=0, vmax=100,
            cbar_kws={"label": "%"}, ax=axes[1])
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")
axes[1].set_title(f"Confusion Matrix (procent) - kNN, k={grid_search.best_params_['knn__n_neighbors']}")
plt.tight_layout()
plt.show()


# Hent de behandlede data fra pipeline'en
preprocessor = best_model[: -1]
X_train_proc = preprocessor.transform(X_train)
X_test_proc = preprocessor.transform(X_test)


# Lav kolonnenavne dynamisk, så de matcher de behandlede data fra pipeline'en
base_names = (list(heart.columns[numeric_features])
              + list(encoder.get_feature_names_out(heart.columns[nonnumeric_features])))
missing_idx = best_model.named_steps['imputer'].indicator_.features_
kolonne_navne = base_names + [f"{base_names[i]}_missing" for i in missing_idx]


# Her tager vi vores two behandlet datasæt (x_train og x_test) som vi splittede tidligere for så at sætte dem sammen i en stor csv fil
train_data = pd.DataFrame(X_train_proc, columns=kolonne_navne)
train_data["HeartDisease"] = y_train
train_data["split"] = "train"

test_data = pd.DataFrame(X_test_proc, columns=kolonne_navne)
test_data["HeartDisease"] = y_test
test_data["split"] = "test"


# Her sætter vi dem sammen og exporter det som en csv fil
big_data = pd.concat([train_data,test_data], ignore_index=True)
big_data.to_csv("heart_behandlet_gridSearch.csv", index=False)


# print de bedste parametre og score
filtered_params = {k: v for k, v in grid_search.best_params_.items() if k != 'imputer'}
print(f"Best parameters: {filtered_params}")
print(f"Best cross-validation accuracy: {grid_search.best_score_:.5f}")
cv_results = pd.DataFrame(
    grid_search.cv_results_)
cv_results.sort_values(by='mean_test_score', ascending=False, inplace=True)
print(cv_results)

# Sammenlign trænings- og valideringsscore for at vurdere overfitting.
# For hvert k vises konfigurationen med den højeste valideringsscore.
cv_results['n_neighbors'] = cv_results['params'].apply(
    lambda candidate: candidate['knn__n_neighbors'])
best_by_k = cv_results.loc[
    cv_results.groupby('n_neighbors')['mean_test_score'].idxmax()
].sort_values('n_neighbors')

plt.figure(figsize=(10, 6))
plt.plot(best_by_k['n_neighbors'], best_by_k['mean_train_score'],
         marker='o', label='Træningsscore')
plt.plot(best_by_k['n_neighbors'], best_by_k['mean_test_score'],
         marker='o', label='Valideringsscore (5-fold CV)')
plt.fill_between(best_by_k['n_neighbors'], best_by_k['mean_test_score'],
                 best_by_k['mean_train_score'], alpha=0.15,
                 label='Scoreforskel (muligt overfit)')
plt.xlabel('Antal naboer (k)')
plt.ylabel('Accuracy')
plt.title('kNN: træningsscore vs. valideringsscore')
plt.ylim(0, 1.05)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()

print("Classification Report:")
class_report = classification_report(y_test, y_pred_best, output_dict=True)


# print classification report
# https://medium.com/@Doug-Creates/plotting-scikit-learn-classification-report-for-analysis-0229447fe232
def plot_classification_report_with_support(report):
    labels = list(report.keys())[:-3]  # Exclude 'accuracy', 'macro avg', 'weighted avg'
    metrics = ['precision', 'recall', 'f1-score', 'support']
    data = np.array([[report[label][metric] for metric in metrics] for label in labels])
    fig, ax = plt.subplots(figsize=(12, 6))
    cax = ax.matshow(data, cmap='coolwarm')
    plt.xticks(range(len(metrics)), metrics)
    plt.yticks(range(len(labels)), labels)
    plt.colorbar(cax)
    # Adding the text
    for (i, j), val in np.ndenumerate(data):
        ax.text(j, i, f'{val:.2f}', ha='center', va='center', color='white')
    plt.xlabel('Metrics')
    plt.ylabel('Classes')
    plt.title('Classification Report with Support')
    plt.show()

plot_classification_report_with_support(class_report)


print(f"Køretid: {time() - start_time:.2f} sekunder")

