import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pomegranate import *
from math import *
import scipy.stats as stats


#np.set_printoptions(precision=4)

#read the data file, and convert the mappings (i.e. classes) if needed
df = pd.read_csv('heart.csv') #, header = None)

#print('read success')
#print(df.shape)
#remove samples where chest pain = 4 (NaN in original data)
d = df['ca'] != 4
df = df[d]
#print(df.shape)
#remove samples where thal = 0. (NaN in original data)
d2 = df['thal'] !=0
df = df[d2]


df=df.to_numpy()
#print(df.shape)

X = df[0:296,0:13]
Y= df[0:296,-1]

#Spliting Data to Train and Test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

#Apply Standardization
from sklearn.preprocessing import StandardScaler as ss
sc = ss()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)


from sklearn import svm

#gamma=scale means the kernel coefficient is # 1/ (n_features * X.var())
svm_rbf = svm.SVC(gamma='scale',kernel='rbf', probability=True) #kernel='rbf' is default, also #'linear'
svm_linear= svm.SVC(gamma='scale',kernel='linear', probability=True)
svm_poly = svm.SVC(gamma='scale',kernel='poly', probability=True)


svm_rbf = svm_rbf.fit(X_train, y_train) #fit with train data and labels as usual
svm_linear = svm_linear.fit(X_train, y_train)
svm_poly = svm_poly.fit(X_train, y_train)


y_pred_rbf = svm_rbf.predict(X_test) #predict class of test data
y_pred_linear = svm_linear.predict(X_test)
y_pred_poly = svm_poly.predict(X_test)

X_pred_rbf = svm_rbf.predict(X_train) #predict class of test data
X_pred_linear = svm_linear.predict(X_train)
X_pred_poly = svm_poly.predict(X_train)

from sklearn.metrics import confusion_matrix

cm_test_rbf = confusion_matrix(y_pred_rbf, y_test)
cm_train_rbf = confusion_matrix(X_pred_rbf, y_train)

cm_test_linear = confusion_matrix(y_pred_linear, y_test)
cm_train_linear = confusion_matrix(X_pred_linear, y_train)

cm_test_poly = confusion_matrix(y_pred_poly, y_test)
cm_train_poly = confusion_matrix(X_pred_poly, y_train)


X_patient = np.array([57,0,1,130,236,0,0,174,0,0,1,1,2]).reshape(1,-1)
X_patient_std= sc.transform(X_patient)
X_patient2= np.array([56,1,0,112,233,0,1,123,1,2.8,1,1,3]).reshape(1,-1)
X_patient2_std= sc.transform(X_patient2)


print('************* RBF ****************')

print()
print('Accuracy for training set for SVM rbf = {}'.format((np.trace(cm_train_rbf))/len(y_train)))
print('Accuracy for test set for SVM rbf = {}'.format((np.trace(cm_test_rbf))/len(y_test)))
print('Confusion matrix for train data: \n', cm_train_rbf)
print('Confusion matrix for test data:\n ', cm_test_rbf)
print(' TEST CASE: ')
probs = svm_rbf.predict_proba(X_patient_std)
print('probability of patient 1 (rbf)', probs)

probs2 = svm_rbf.predict_proba(X_patient2_std)
print('probability of patient 2 (rbf)', probs2)


print ('************* linear ****************')

print()
print('Accuracy for training set for SVM linear = {}'.format((np.trace(cm_train_linear))/len(y_train)))
print('Accuracy for test set for SVM linear = {}'.format((np.trace(cm_test_linear))/len(y_test)))
print('Confusion matrix for train data:\n ', cm_train_linear)
print('Confusion matrix for test data:\n ',cm_test_linear)
print(' TEST CASE: ')

probs3 = svm_linear.predict_proba(X_patient_std)
print('probability of patient 1 (linear)', probs3)

probs4 = svm_linear.predict_proba(X_patient2_std)
print('probability of patient 2 (linear)', probs4)


################  Poly ##################

print ('************* poly ****************')

print()
print('Accuracy for training set for SVM poly = {}'.format((np.trace(cm_train_poly))/len(y_train)))
print('Accuracy for test set for SVM poly = {}'.format((np.trace(cm_test_poly))/len(y_test)))
print('Confusion matrix for train data:\n ',cm_train_poly)
print('Confusion matrix for test data:\n ',cm_test_poly)
print(' TEST CASE: ')

probs5 = svm_poly.predict_proba(X_patient_std)
print('probability of patient 1 (poly)', probs5)

probs6 = svm_poly.predict_proba(X_patient2_std)
print('probability of patient 2 (poly) ', probs6)