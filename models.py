import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, precision_score, recall_score

class ModelComparison:

    def __init__(self):
        path = './depressionDataset.csv'
        df = pd.read_csv(path)
        df = df[['q1', 'q2', 'q3', 'q4', 'q5', 'q6', 'q7', 'q8', 'q9', 'q10', 'class']]

        # Handling Missing Data
        for col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

        self.split_data(df)

    def split_data(self, df):
        x = df.iloc[:, :-1].values
        y = df.iloc[:, -1].values
        self.x_train, self.x_test, self.y_train, self.y_test = train_test_split(x, y, test_size=0.4, random_state=24)# spliting dataset 60% training and 40 % tesing

    def train_model(self, classifier, name):
        model = classifier.fit(self.x_train, self.y_train)
        predictions = model.predict(self.x_test)
        cm = confusion_matrix(self.y_test, predictions)
        accuracy = (cm[0][0] + cm[1][1]) / (cm[0][0] + cm[0][1] + cm[1][0] + cm[1][1])
        precision = precision_score(self.y_test, predictions, average='weighted')
        recall = recall_score(self.y_test, predictions, average='weighted')
        return name, accuracy * 100, precision * 100, recall * 100

    def compare_models(self):
        models = [
            (SVC(), 'SVM'),
            (DecisionTreeClassifier(), 'Decision Tree'),
            (RandomForestClassifier(), 'Random Forest'),
            (GaussianNB(), 'Naive Bayes'),
            (KNeighborsClassifier(), 'KNN')
        ]
        results = [self.train_model(model, name) for model, name in models]
        self.plot_results(results, 'Accuracy', 1)
        self.plot_results(results, 'Precision', 2)
        self.plot_results(results, 'Recall', 3)

    def plot_results(self, results, metric, index):
        names, accuracies, precisions, recalls = zip(*results)
        metrics = {'Accuracy': accuracies, 'Precision': precisions, 'Recall': recalls}
        
        plt.figure(figsize=(8, 5))
        plt.bar(names, metrics[metric], color=['blue', 'green', 'red', 'purple', 'orange'])
        plt.xlabel('Models')
        plt.ylabel(f'{metric} (%)')
        plt.title(f'Comparison of {metric}')
        plt.ylim([0, 100])
        plt.show()

if __name__ == '__main__':
    comparison = ModelComparison()
    comparison.compare_models()
