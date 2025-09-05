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

X = df[0:296,0:14]
Y= df[0:296,-1]

#selecting number of bins
from sklearn import preprocessing
est = preprocessing.KBinsDiscretizer(n_bins=5, encode='ordinal', strategy='uniform').fit(X)  # n_bins=10 #[3, 2, 2]
X_binned = est.transform(X)

#print(X_binned[1])
#print(X_binned.shape)
X_binned[:,[-1]]=X[:,[-1]] #replace with original label thats not encoded.
#print(X_binned[1])

#print(est.bin_edges_)
aaa = np.histogram(X_binned)
plt.hist(X_binned)
#plt.show()

#then replace it.  #check the X_train has some of both classes.
X = X_binned
#print('X checking')
#print(X[:,-1])
#then we can split into train and test
#print(X.shape)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)

##From this data, form a bayes net on the training data.
model = BayesianNetwork.from_samples(X_train, algorithm='exact')
#model = BayesianNetwork.from_samples(X_train, algorithm='chow-liu')
#print(model.structure)

#print("finished training Bayes net")

#to predict, we need to fill last column (the label attribute) with "None", and then pass it.
#The bayes net will then fill in this information.
num_samples = np.size(X_test,0)
B = [None] * num_samples #np.empty(3,None)
#print(B)
B = np.array(B).reshape(num_samples,1)
#print(B.shape)

#now we actually remove the last column from X and replace with None.
X_test_2 = np.hstack((X_test[:,0:13],B))
#print('x_test')
#print(X_test_2[1])
predictions = model.predict(X_test_2)
#print(predictions[0:10])
predictions = np.array(predictions)
#print('the last column..')
#print(predictions.shape)
#print(predictions[1:10,-1])
#now our y is simply the last column.
y_pred = np.array(predictions[:,-1])
y_pred = y_pred.astype(int)
#print(y_pred)
#print(y_test)

#2.a
print("**************** Accuracy - confusion matrix (2.a) **************** ")
from sklearn.metrics import confusion_matrix
cm_test = confusion_matrix(y_pred, y_test)
print(cm_test)
print('Accuracy for test set for Bayes Net (full attributes)= {}'.format((cm_test[0][0] + cm_test[1][1])/len(y_test)))


#2.b
print("**************** Probability of a selected patient (2.b) **************** ")
X_patient = np.array([57,0,1,130,236,0,0,174,0,0,1,1,2,0]).reshape(1,-1)
#print(X_patient)
X_binned_3 = est.transform(X_patient)
#print(X_binned_3.shape)
X_binned_3[:, -1] = None
predictions_t = model.predict_proba(X_binned_3)
print('predicted model', predictions_t)

#2.c
print("**************** Probability of a selected patient (2.c) **************** ")
X_patient = np.array([40,1,0,130,236,0,0,174,0,0,1,1,2,0]).reshape(1,-1)
#print(X_patient)
X_binned_3 = est.transform(X_patient)
#print(X_binned_3.shape)
X_binned_3[:, 3:14] = None
predictions_t = model.predict_proba(X_binned_3)
print('predicted model', predictions_t)

#2.d
print("**************** Probability of a selected patient (2.d) **************** ")
X_patient = np.array([40,1,0,130,236,0,0,174,0,0,1,1,2,1]).reshape(1,-1)
#print(X_patient)
X_binned_3 = est.transform(X_patient)
#print(X_binned_3.shape)
X_binned_3[:,13]=1
X_binned_3[:, 1:13] = None
predictions_t = model.predict_proba(X_binned_3)
print('predicted model', predictions_t)