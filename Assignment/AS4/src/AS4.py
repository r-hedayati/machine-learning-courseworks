from scipy.io import loadmat
import logging, sys
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from sklearn.preprocessing import StandardScaler as ss
from sklearn.metrics import confusion_matrix, accuracy_score
from mpl_toolkits.mplot3d import Axes3D
from sklearn import svm


logging.basicConfig(stream=sys.stderr, level=logging.INFO)
from keras import regularizers, optimizers
from keras.utils import to_categorical
from keras.models import Sequential
from keras.layers import Dense, Activation, Dropout, GlobalAveragePooling1D
from keras.layers import Conv1D, Flatten



mat_data_train = loadmat('rawSensorData_train.mat')
mat_data_test = loadmat('rawSensorData_test.mat')
mat_labels = loadmat('labels.mat')

attribute_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}


def standardization_Data (dataSet, standard_scaler=None):
 #Apply Standardization

 if standard_scaler is None:
     standard_scaler = ss()
     dataSet = standard_scaler.fit_transform(dataSet)
 else:
     dataSet = standard_scaler.transform(dataSet)

 return dataSet, standard_scaler

# preparing data

acc_x_train = mat_data_train['total_acc_x_train']
acc_x_test = mat_data_test['total_acc_x_test']

acc_y_train = mat_data_train['total_acc_y_train']
acc_y_test = mat_data_test['total_acc_y_test']

acc_z_train = mat_data_train['total_acc_z_train']
acc_z_test = mat_data_test['total_acc_z_test']


gyro_x_train = mat_data_train['body_gyro_x_train']
gyro_x_test = mat_data_test['body_gyro_x_test']

gyro_y_train = mat_data_train['body_gyro_y_train']
gyro_y_test = mat_data_test['body_gyro_y_test']

gyro_z_train = mat_data_train['body_gyro_z_train']
gyro_z_test = mat_data_test['body_gyro_z_test']

train_labels = mat_labels['train_labels']
test_labels = mat_labels['test_labels']

train_labels = np.vectorize(attribute_map.get)(train_labels)
test_labels = np.vectorize(attribute_map.get)(test_labels)

print(test_labels.shape)


acc_x_train, scaler = standardization_Data(acc_x_train, None)
acc_y_train, scaler1 = standardization_Data(acc_y_train, None)
acc_z_train, scaler2 = standardization_Data(acc_z_train, None)

gyro_x_train, scaler3 = standardization_Data(gyro_x_train, None)
gyro_y_train, scaler4 = standardization_Data(gyro_y_train, None)
gyro_z_train, scaler5 = standardization_Data(gyro_z_train, None)

acc_x_test, scaler = standardization_Data(acc_x_test, scaler)
acc_y_test, scaler1 = standardization_Data(acc_y_test, scaler1)
acc_z_test, scaler2 = standardization_Data(acc_z_test, scaler2)

gyro_x_test, scaler3 = standardization_Data(gyro_x_test, scaler3)
gyro_y_test, scaler4 = standardization_Data(gyro_y_test, scaler4)
gyro_z_test, scaler5 = standardization_Data(gyro_z_test, scaler5)



data_train = np.stack((acc_x_train, acc_y_train, acc_z_train, gyro_x_train, gyro_y_train, gyro_z_train), axis=2)
data_test = np.stack((acc_x_test, acc_y_test, acc_z_test, gyro_x_test, gyro_y_test, gyro_z_test), axis =2)

print('Data train shape', data_train.shape)
print('Data test shape', data_test.shape)


# #convert to one-hot
train_labels_enc = to_categorical(train_labels)
test_labels_enc = to_categorical(test_labels)

print('Label train shape', train_labels_enc.shape)
print('Label test shape', test_labels_enc.shape)


num_timesteps = data_train.shape[1] # Total number 0f input variables (per sample)
num_attributes = data_train.shape[2] #number of channels (1)
num_labels = train_labels_enc.shape[1] # Total number of output labels - 3.

#build CNN MODEL
model = Sequential()
model.add(Conv1D(100, 10, padding='causal', activation='relu', input_shape=(num_timesteps, num_attributes)))
model.add(Activation('relu'))
#second layer
model.add(Conv1D(150, 20, padding='causal', activation='relu'))
model.add(Activation('relu'))
###after your conv layers you must "flatten" the channels to 1D for the dense to work
model.add(GlobalAveragePooling1D())
#adding dense layer
model.add(Dense(128)) #kernel_regularizer=regularizers.l2(0.01)
model.add(Activation('relu'))
model.add(Dropout(0.5))
model.add(Dense(5))
model.add(Activation('softmax'))
model.summary()  #check number of parameters in dense layer is Wx + b, output=# neurons, (param = output * input + output * b)
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


history = model.fit(data_train, train_labels_enc, validation_split=0.2, epochs=20, batch_size=256)  #you need at least like 300 epoch with a single-layer 10 neuron.
test_loss, test_acc = model.evaluate(data_test,  test_labels_enc, verbose=2)
print('\nTest loss:', test_loss)  #if loss is much higher than training, maybe overfit or model too small
print('\nTest accuracy:', test_acc)

train_loss, train_acc = model.evaluate(data_train,  train_labels_enc, verbose=2)
print('\nTrain loss:', test_loss)  #if loss is much higher than training, maybe overfit or model too small
print('\nTrain accuracy:', test_acc)

print(history.history.keys())
#Plot it - we can see "convergence"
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


train_pred = model.predict_classes(data_train)
test_pred = model.predict_classes(data_test)

confusionMatrix_train = confusion_matrix(train_pred, train_labels)
confusionMatrix_test = confusion_matrix(test_pred, test_labels)

accuracyScore_train = accuracy_score(train_pred, train_labels)
accuracyScore_test = accuracy_score(test_pred, test_labels)

print("************* part 3.c ****************")

print("-------- Train --------")
print(confusionMatrix_train)
print("ACC-SCORE: {}".format(accuracyScore_train))
print("-------- Test --------")
print(confusionMatrix_test)
print("ACC-SCORE: {}".format(accuracyScore_test))


print("************* part 3.d ****************")
y_pred = model.predict_proba(data_test[0:5])
print('Predicted results:\n ',y_pred)
print('Actual labels:\n ', test_labels[0:5])