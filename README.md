# Classification algorithms on the Titanic dataset

Five scikit-learn classifiers trained on the same Titanic survival data. Each notebook loads the processed table, splits it into train and test, fits one model, and scores it with accuracy, a confusion matrix, and a classification report.

The target is `survived` (0 = died, 1 = survived).

## Data

`logi_reg.ipynb` starts from seaborn's Titanic dataset, cleans it, and writes `processed_data.csv` for the other notebooks.

Cleaning steps:

- Dropped `who`, `deck`, `embark_town`, `alive`, and `adult_male` (overlapping or mostly missing columns).
- Filled missing `age` with the column mean.
- Dropped the two rows with a missing `embarked` value.
- One-hot encoded `sex`, `embarked`, and `class`.

The saved table has 890 rows and these features:

| Feature | What it is |
|---|---|
| `pclass` | Ticket class (1, 2, 3) |
| `age` | Age in years |
| `sibsp` | Siblings and spouses aboard |
| `parch` | Parents and children aboard |
| `fare` | Ticket fare |
| `alone` | Traveling alone |
| `sex_male` | Male passenger |
| `embarked_Q`, `embarked_S` | Port of embarkation (Queenstown, Southampton) |
| `class_Second`, `class_Third` | Cabin class |

## Algorithms

| Notebook | Model | Setup | Test split | Accuracy |
|---|---|---|---|---|
| `logi_reg.ipynb` | Logistic regression | Default `LogisticRegression` | 20% | **80.3%** |
| `knn.ipynb` | K-nearest neighbors | `KNeighborsClassifier`, `k = 15` | 20% | **70.2%** |
| `naive_bayes.ipynb` | Gaussian Naive Bayes | Default `GaussianNB` | 20% | **77.0%** |
| `decision_tree.ipynb` | Decision tree | `DecisionTreeClassifier`, features scaled | 33% | **76.2%** |
| `svm.ipynb` | Support vector classifier | `SVC` with an RBF kernel, features scaled | 33% | **83.0%** |

Every split uses `random_state=42`. Decision tree and SVC scale the features with `StandardScaler` before fitting.

## Result

**SVC wins.** The RBF support vector classifier reached 83.0% accuracy, ahead of logistic regression (80.3%), Naive Bayes (77.0%), the decision tree (76.2%), and KNN (70.2%).

On the SVC test set (294 passengers) it was especially strong at picking non-survivors: precision 0.82 and recall 0.93 for class 0, with precision 0.85 for survivors.

```
              precision    recall  f1-score   support

           0       0.82      0.93      0.87       184
           1       0.85      0.66      0.74       110

    accuracy                           0.83       294
```

The decision tree and SVC used a 33% test split; the other three used 20%. The ranking above is the accuracy each notebook actually recorded.

## Run

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy seaborn scikit-learn
jupyter notebook
```

Open `logi_reg.ipynb` first if you need to regenerate `processed_data.csv`. The other notebooks read that file from this folder.
