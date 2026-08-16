
import pandas as pd

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler



digits = load_digits()

X = digits.data
y = digits.target



X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



models = {
    "SVM": SVC(),
    "Random Forest": RandomForestClassifier(),
    "Logistic Regression": LogisticRegression(max_iter=3000),
    "GaussianNB": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier()
}



results = []

for name, model in models.items():

    # Pipeline
    pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', model)
    ])

    pipe.fit(X_train, y_train)

    # Accuracy
    score = pipe.score(X_test, y_test)

    results.append([name, score])


results_df = pd.DataFrame(results, columns=['Model', 'Accuracy'])

print(results_df)


grid = GridSearchCV(
    SVC(),
    {
        'C': [1, 10, 20],
        'kernel': ['linear', 'rbf']
    },
    cv=5
)

grid.fit(X_train, y_train)


print("\nBest Parameters:")
print(grid.best_params_)



print("\nBest Score:")
print(grid.best_score_)



