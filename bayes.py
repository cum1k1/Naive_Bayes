import numpy as np
import pandas as pd
from sklearn.datasets import load_iris # загрузка датасета
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

class GaussianNaiveBayes:
    def fit(self, X, y):
        classes, cls_counts = np.unique(y, return_counts=True)
        n_classes = len(classes)
        self.apriors = cls_counts / len(y)

        self.X_cls_mean = np.array([np.mean(X[y == c], axis=0) for c in range(n_classes)])
        self.X_stds = np.array([np.std(X[y == c], axis=0) for c in range(n_classes)])

    def pdf(self, x, mean, std):
        return (1 / (np.sqrt(2 * np.pi) * std)) * np.exp(-0.5 * ((x - mean) / std) ** 2)

    def predict(self, X):
        pdfs = np.array([self.pdf(x, self.X_cls_mean, self.X_stds) for x in X])
        posteriors = self.apriors * np.prod(pdfs, axis=2)

        return np.argmax(posteriors, axis=1)

X1, y1 = load_iris(return_X_y=True, as_frame=True)
X1_train, X1_test, y1_train, y1_test = train_test_split(X1.values, y1.values, random_state=42)

mine_clf = GaussianNaiveBayes()
mine_clf.fit(X1_train, y1_train)
mine_clf_pred_res = mine_clf.predict(X1_test)
mine_clf_accuracy = accuracy_score(y1_test, mine_clf_pred_res)

print(f'My naive Bayes classifier accucacy: {mine_clf_accuracy}')
print(mine_clf_pred_res)

sk_clf = GaussianNB()
sk_clf.fit(X1_train, y1_train)
sk_clf_pred_res = sk_clf.predict(X1_test)
sk_clf_accuracy = accuracy_score(y1_test, sk_clf_pred_res)

print(f'sklearn naive Bayes classifier accucacy: {sk_clf_accuracy}')
print(sk_clf_pred_res)

