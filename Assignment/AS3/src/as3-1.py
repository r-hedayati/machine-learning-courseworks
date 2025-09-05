import os
os.environ["PATH"] += os.pathsep + 'D:/ElectronicSavedDocument/PyLibrary/release/bin'
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import graphviz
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


from keras import regularizers, optimizers
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout

#convert to one-hot
train_labels_enc = to_categorical(y_train)
test_labels_enc = to_categorical(y_test)

#parameters for neural net
num_inputs = X_train.shape[1] # Total number 0f input variables (per sample)
num_labels = train_labels_enc.shape[1] # Total number of output labels - 2.

print("**************** Part I 3.a ****************")
#Creating neural net model
model = Sequential()

model.add(Dense(128, input_shape=(num_inputs,)))
model.add(Activation('relu'))

model.add(Dense(128, kernel_regularizer=regularizers.l2(0.01)))
model.add(Activation('relu'))

model.add(Dense(num_labels))
model.add(Activation('softmax'))
model.summary()
#sgd = optimizers.SGD(lr=0.05)
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


history = model.fit(X_train, train_labels_enc, validation_split=0.3, epochs=150)
test_loss, test_acc = model.evaluate(X_test,  test_labels_enc, verbose=2)


# Plot the training cross_entropy loss
print("**************** Part I 3.b ****************")

from keras.utils import plot_model
plot_model(model, to_file='model_heart.png')

print("**************** Part I 3.c ****************")

print('\nTest loss:', test_loss)  #if loss is much higher than training, maybe overfit or model too small
print('\nTest accuracy:', test_acc)



X_patient = np.array([57,0,1,130,236,0,0,174,0,0,1,1,2]).reshape(-1,13)
X_patient_std= sc.transform(X_patient)
X_patient2= np.array([56,1,0,112,233,0,1,123,1,2.8,1,1,3]).reshape(-1,13)
X_patient2_std= sc.transform(X_patient2)


print("**************** Part I 3.d ****************")

pred_prob = model.predict_proba(X_patient_std)
print("Patient 1 disease probability: ", pred_prob)

pred_prob2 = model.predict_proba(X_patient2_std)
print("Patient 2 disease probability: ", pred_prob2)



print(history.history.keys())
#Plot it - we can see "convergence" or "not yet...weights are changing a lot still, loss still can go lower"
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])  #if validation_split>0
plt.title('Model TRAIN accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc='upper left')


# Plot training & validation loss values
plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss']) #if validation_split>0
plt.title('Model TRAIN loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc='upper left')
plt.show()