
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score,classification_report, confusion_matrix

gnb = GaussianNB()


X,y = load_iris(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X,y test_size=0.5, random_state=1)

gnb.fit(X_train,y_train)
y_pred = gnb.predict(X_test)

print(accuracy_score(y_pred,y_test))
print(classification_report(y_pred,y_test))
print(confusion_matrix(y_pred,y_test))