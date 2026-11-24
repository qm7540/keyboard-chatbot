"""Evaluate the intent classifier on held-out examples.

The split is done on the hand-written examples *before* augmentation, and
any generated sentence that matches a test example is removed from the
training set. Augmentation mostly resamples the same phrasings, so splitting
after augmenting would put copies of the test sentences in the training data
and give an inflated score.

Writes figures/evaluation_confusion_matrix.png and figures/evaluation_cv_boxplot.png.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold, train_test_split  # noqa: E402

from intent_classifier import IntentClassifier, augment, base_training_data  # noqa: E402
from preprocessing import TextPreprocessor  # noqa: E402

SEED = 42


def fit_and_score(X_train, y_train, X_test, y_test, preprocessor):
    X_aug, y_aug = augment(X_train, y_train, seed=SEED, exclude=X_test)
    clf = IntentClassifier(preprocessor)
    clf.train(X_aug, y_aug)
    preds = [clf.predict(x, threshold=0.0)['intent'] for x in X_test]
    return clf, preds


def main():
    preprocessor = TextPreprocessor()
    X, y = base_training_data()
    print(f"{len(X)} hand-written examples across {len(set(y))} intents\n")

    # 1. single 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    clf, preds = fit_and_score(X_train, y_train, X_test, y_test, preprocessor)

    print(f"held-out accuracy: {accuracy_score(y_test, preds):.3f}")
    print(f"weighted F1:       {f1_score(y_test, preds, average='weighted'):.3f}\n")
    print(classification_report(y_test, preds, zero_division=0))

    labels = clf.intents
    cm = confusion_matrix(y_test, preds, labels=labels)
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.title('Intent classification confusion matrix (held-out 20%)')
    plt.ylabel('Actual intent')
    plt.xlabel('Predicted intent')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig('figures/evaluation_confusion_matrix.png', dpi=120)
    plt.close()

    # 2. stratified 10-fold cross validation, augmenting inside each fold
    X_arr, y_arr = np.array(X, dtype=object), np.array(y)
    scores = []
    for train_idx, test_idx in StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED).split(X_arr, y_arr):
        _, fold_preds = fit_and_score(list(X_arr[train_idx]), list(y_arr[train_idx]),
                                      list(X_arr[test_idx]), list(y_arr[test_idx]), preprocessor)
        scores.append(accuracy_score(y_arr[test_idx], fold_preds))
    scores = np.array(scores)
    print(f"10-fold CV accuracy: {scores.mean():.3f} ± {scores.std():.3f}")

    plt.figure(figsize=(6, 5))
    sns.boxplot(y=scores)
    plt.title('10-fold cross-validation accuracy')
    plt.ylabel('Accuracy')
    plt.tight_layout()
    plt.savefig('figures/evaluation_cv_boxplot.png', dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
