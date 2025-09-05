import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pomegranate import *
from math import *
import scipy.stats as stats
from sklearn.preprocessing import StandardScaler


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
#print(df.shape)
df_Selected = df[['oldpeak','ca','thal']]
df_Question = df[['trestbps', 'chol', 'fbs', 'restecg']]
df_age =df[['age']]

df = df.to_numpy()
X_Selected = df_Selected.to_numpy()
X_Question = df_Question.to_numpy()
X_age = df_age.to_numpy()

#print(X_Selected.shape)
#print(df.shape)
#print(df.shape[0])  #number of rows
#print(df.shape[1])  #number of attributes

#print(df[1]) #first sample
X = df[0:296,0:13]
Y= df[0:296,-1]

#Spliting Data to Train and Test
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=0)
X_Selected_train, X_Selected_test, y_Selected_train, y_Selected_test = train_test_split(X_Selected, Y, test_size=0.2, random_state=0)
X_Question_train, X_Question_test, y_Question_train, y_Question_test = train_test_split(X_Question, Y, test_size=0.2, random_state=0)
X_train_age, X_test_age, y_train_age, y_test_age = train_test_split(X_age, Y, test_size=0.2, random_state=0)
#print(X_train.shape, X_test.shape)

#Apply Standardization
from sklearn.preprocessing import StandardScaler as ss
sc = ss()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

#bayesian network on your training data
from sklearn.naive_bayes import GaussianNB
gnb = GaussianNB()  #the model type, initialized with default
gnb1 = GaussianNB()
gnb2 = GaussianNB()
gnb3 = GaussianNB()

gnb.fit(X_train, y_train)  #train the model by fitting to data
gnb1.fit(X_Selected_train,y_Selected_train)
gnb2.fit(X_Question_train,y_Question_train)
gnb3.fit(X_train_age,y_train_age)

y_pred = gnb.predict(X_test)
y_pred_Selected = gnb1.predict(X_Selected_test)
y_pred_Question = gnb2.predict(X_Question_test)
y_pred_age = gnb3.predict_proba(X_test_age)


#print(y_pred_age)
#print(y_prob)
#print(y_pred)
#print(y_test)


#Confusion matrix
print("***************** CONFUSION MATRIX 1.b *****************")
from sklearn.metrics import confusion_matrix
confusion_all = confusion_matrix(y_test, y_pred)
confusion_selected = confusion_matrix(y_Selected_test,y_pred_Selected)
confusion_question = confusion_matrix(y_Question_test,y_pred_Question)

print("confusion of all attributes: ", confusion_all)
print("confusion for 3 selected attributes: ", confusion_selected)
print("confusion for 3.c attributes: ", confusion_question)


#class distributions plots
print("***************** Plot of Class Distribution 1.a  *****************")

features = ['age','sex','cp','trestbps','chol','fbs','restecg','thalach','exang','oldpeak','slope','ca','thal']

for j in range(0,13):
 for i in range(0,2):
  mu = gnb.theta_[i][j]
  #print(mu)
  sigma = gnb.sigma_[i][j]
  x = np.linspace(mu - 3*sigma, mu + 3*sigma, 100)
  plt.plot(x, stats.norm.pdf(x, mu, sigma))
 plt.title(['(Feature number, Feature name:', j+1 , features[j]])
 plt.legend(['class 0: no heart disease','class 1: has heart disease'])
 plt.figure()  #note there will be an extra unused figure at the end.
#plt.show()


#Prediction
print("***************** Probability 1.d *****************")
X_patient = np.array([57, 0, 1, 130, 236, 0, 0, 174, 0, 0.1, 1, 1, 2]).reshape(-1, 13)
X_patient2 = sc.transform(X_patient)
y_patient = gnb.predict_proba(X_patient2)
print("the probability of (not getting heart disease, getting heart disease) ", y_patient)



#Plot of probabilty of heart disease
print("***************** Plot of 1.d  *****************")
start_value=0
end_value=4
step = 0.1
case = X_patient
feature_number = 9

iteration = floor((end_value - start_value) / step)
prediction_False = []
prediction_True = []
values = []
#print(case)

for i in range(0, iteration):
 current_value = start_value + (i * step)
 case[:, feature_number] = [current_value]
 case_test = sc.transform(case)
 values.insert(i, current_value)
 current_pred = gnb.predict_proba(case_test)
 prediction_False.insert(i, current_pred[0][0])
 prediction_True.insert(i, current_pred[0][1])

plt.plot(values, prediction_True, color="green", label="TRUE")
plt.plot(values, prediction_False, color="red", label="FALSE")
plt.title("Heart disease probability for different values")
plt.xlabel("ST depression")
plt.ylabel("Heart disease probability")
plt.legend()
plt.show()