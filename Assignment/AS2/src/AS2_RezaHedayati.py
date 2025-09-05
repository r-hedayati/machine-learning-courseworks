import os
os.environ["PATH"] += os.pathsep + 'D:/ElectronicSavedDocument/PyLibrary/release/bin'

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pomegranate import *
from math import *
import scipy.stats as stats
import graphviz

from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier, plot_tree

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



df_Selected = df[['oldpeak','ca','thal']]
df_1 = df[['ca','thal']] # 11 # 12
df_2 = df[['oldpeak','thal']] # 9 # 12
df_3 = df[['oldpeak','ca']] #9 #11
X_Selected = df_Selected.to_numpy()
X_1= df_1.to_numpy()
X_2= df_2.to_numpy()
X_3= df_3.to_numpy()
df=df.to_numpy()
#print(df.shape)

X = df[0:296,0:13]
Y= df[0:296,-1]

#Spliting Data to Train and Test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
X_Selected_train, X_Selected_test, y_Selected_train, y_Selected_test = train_test_split(X_Selected, Y, test_size=0.2, random_state=0)

X_1_train, X_1_test, y_1_train, y_1_test = train_test_split(X_1, Y, test_size=0.2, random_state=0)
X_2_train, X_2_test, y_2_train, y_2_test = train_test_split(X_2, Y, test_size=0.2, random_state=0)
X_3_train, X_3_test, y_3_train, y_3_test = train_test_split(X_3, Y, test_size=0.2, random_state=0)

#implementing tree
from sklearn import tree
clf = tree.DecisionTreeClassifier( max_depth=3, random_state=0) # criterion='entropy', #change the depth of the tree form 3 to 12 for different answers
clf = clf.fit(X_train, y_train)
print(X_train.shape)

#visualization of tree
feature_names={0:'age', 1:'sex', 2:'cp', 3:'trestbps', 4:'chol', 5:'fbs', 6:'restecg', 7:'thalach', 8:'exang', 9:'oldpeak', 10:'slope', 11:'ca', 12:'thal'}
c_names={0:'healthy', 1: 'heart_disease'}

dot_data = tree.export_graphviz(clf, out_file=None, feature_names= feature_names, class_names=c_names, filled=True)
graph = graphviz.Source(dot_data)
graph.render("heart_tree_3") #heart_tree_3 & #heart_tree_5 for depth=3 and 5 respectively.
#plt.show()

print("**************** Part 4.b **************** ")
# predict the test cases

for i in range(3,13):
    clf = tree.DecisionTreeClassifier(max_depth=i, random_state=0)  # criterion='entropy',
    clf = clf.fit(X_train, y_train)
    print('Depth = ', i)
    y_pred_test = clf.predict(X_test)
    #print('predicting training accuracy', i)
    y_pred_train= clf.predict(X_train)
    #print(y_pred)
    #print('true classes')
    #print(y_test)
    # Accuracy
    from sklearn.metrics import confusion_matrix

    cm_train = confusion_matrix(y_pred_train, y_train)
    print("Confusion matrix for training data (4.b) : \n", cm_train)
    cm_test = confusion_matrix(y_pred_test, y_test)
    print("Confusion matrix for test data (4.b): \n " ,cm_test)
    print()
    print('Accuracy for train set for Decision Tree (4.b) = {}'.format((np.trace(cm_train)) / len(y_train)))
    print('Accuracy for test set for Decision Tree (4.b)= {}'.format((np.trace(cm_test)) / len(y_test)))

    print()

    # Test Case:
    X_patient = np.array([57, 0, 1, 130, 236, 0, 0, 174, 0, 0.1, 1, 1, 2]).reshape(1, -1)
    pred_prob = clf.predict_proba(X_patient.reshape(1, -1))
    print('prediction probability of patient (4.b):', pred_prob)
print('**************** Part 4.b is finished ****************')


#########

print("**************** Part 4.c **************** ")
#implementing tree
from sklearn import tree


for j in range(3,13):
     xclf_Selected = tree.DecisionTreeClassifier(max_depth=j, random_state=0)
     clf_Selected = xclf_Selected.fit(X_Selected_train, y_Selected_train)
     print('Depth = ', j)
     y_pred_test_selected = xclf_Selected.predict(X_Selected_test)

     y_pred_train_selected= xclf_Selected.predict(X_Selected_train)

     # Accuracy
     from sklearn.metrics import confusion_matrix

     cm_test_selected = confusion_matrix(y_pred_test_selected, y_Selected_test)
     cm_train_selected = confusion_matrix(y_pred_train_selected,y_Selected_train)
     #print(cm_test_selected)
    # print(cm_train_selected)
     #print()
     print('Accuracy for selected train set for Decision Tree (4.c) = {}'.format((np.trace(cm_train_selected)) / len(y_Selected_train))) #y_train
     print('Accuracy for selected test set for Decision Tree (4.c)= {}'.format((np.trace(cm_test_selected)) / len(y_Selected_test))) #y_test

     # Test Case:
     X_patient = np.array([57, 0, 1, 130, 236, 0, 0, 174, 0, 0.1, 1, 1, 2]).reshape(1, -1)
     pred_prob_selected = clf.predict_proba(X_patient.reshape(1, -1))
     #print('prediction probability of patient Selected', pred_prob_selected)


print('**************** Part 4.c is finished ****************')

#########

print("**************** Part 4.d **************** ")

x1_Selected = tree.DecisionTreeClassifier(max_depth=120, random_state=0)
clf1_Selected = x1_Selected.fit(X_1_train, y_1_train)

x2_Selected = tree.DecisionTreeClassifier(max_depth=120, random_state=0)
clf2_Selected = x2_Selected.fit(X_2_train, y_2_train)

x3_Selected = tree.DecisionTreeClassifier(max_depth=120, random_state=0)
clf3_Selected = x3_Selected.fit(X_2_train, y_3_train)

# Parameters
n_classes = 2
plot_colors = "rb"
plot_step = 0.02


#plot the boundaries of DT
x_min, x_max = X_1_train[:, 0].min() - 1, X_1_train[:, 0].max() + 1
y_min, y_max = X_1_train[:, 1].min() - 1, X_1_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, plot_step),
                     np.arange(y_min, y_max, plot_step))
plt.tight_layout(h_pad=0.5, w_pad=0.5, pad=2.5)

#basically, just run the decision classifier at each point of (x[0],x[1]) minimum to max.
Z1 = clf1_Selected.predict(np.c_[xx.ravel(), yy.ravel()])
Z1 = Z1.reshape(xx.shape)
cs = plt.contourf(xx, yy, Z1, cmap=plt.cm.RdBu)

plt.xlabel(feature_names[11]+', X[11]')
plt.ylabel(feature_names[12]+', X[12]')

# Plot the training points
for i, color in zip(range(n_classes), plot_colors):
    idx = np.where(y_train == i)
    plt.scatter(X_1_train[idx, 0], X_1_train[idx, 1], c=color, label=c_names[i],
                cmap=plt.cm.RdBu, edgecolor='black', s=15)

plt.title("Decision surface using feature 11 and 12")
plt.legend(loc='lower right', borderpad=0, handletextpad=0)
plt.axis("tight")
plt.show()
###### BLOCK 1 ######
print("Decision surface 1 is printed")

#plot the boundaries of DT
x_min, x_max = X_2_train[:, 0].min() - 1, X_2_train[:, 0].max() + 1
y_min, y_max = X_2_train[:, 1].min() - 1, X_2_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, plot_step),
                     np.arange(y_min, y_max, plot_step))
plt.tight_layout(h_pad=0.5, w_pad=0.5, pad=2.5)

#basically, just run the decision classifier at each point of (x[0],x[1]) minimum to max.
Z2 = clf2_Selected.predict(np.c_[xx.ravel(), yy.ravel()])
Z2 = Z2.reshape(xx.shape)
cs2 = plt.contourf(xx, yy, Z2, cmap=plt.cm.RdBu)

plt.xlabel(feature_names[9]+', X[9]')
plt.ylabel(feature_names[12]+', X[12]')

# Plot the training points
for i, color in zip(range(n_classes), plot_colors):
    idx = np.where(y_train == i)
    plt.scatter(X_2_train[idx, 0], X_2_train[idx, 1], c=color, label=c_names[i],
                cmap=plt.cm.RdBu, edgecolor='black', s=15)

plt.title("Decision surface using feature 9 and 12")
plt.legend(loc='lower right', borderpad=0, handletextpad=0)
plt.axis("tight")
plt.show()
###### BLOCK 2 ######
print("Decision surface 1 is printed")

#plot the boundaries of DT
x_min, x_max = X_3_train[:, 0].min() - 1, X_3_train[:, 0].max() + 1
y_min, y_max = X_3_train[:, 1].min() - 1, X_3_train[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, plot_step),
                     np.arange(y_min, y_max, plot_step))
plt.tight_layout(h_pad=0.5, w_pad=0.5, pad=2.5)

#basically, just run the decision classifier at each point of (x[0],x[1]) minimum to max.
Z3 = clf3_Selected.predict(np.c_[xx.ravel(), yy.ravel()])
Z3 = Z3.reshape(xx.shape)
cs3 = plt.contourf(xx, yy, Z3, cmap=plt.cm.RdBu)

plt.xlabel(feature_names[9]+', X[9]')
plt.ylabel(feature_names[11]+', X[11]')

# Plot the training points
for i, color in zip(range(n_classes), plot_colors):
    idx = np.where(y_train == i)
    plt.scatter(X_3_train[idx, 0], X_3_train[idx, 1], c=color, label=c_names[i],
                cmap=plt.cm.RdBu, edgecolor='black', s=15)

plt.title("Decision surface using feature 9 and 11")
plt.legend(loc='lower right', borderpad=0, handletextpad=0)
plt.axis("tight")
plt.show()
###### BLOCK 3 ######
print("Decision surface 1 is printed")