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
from keras.layers import Dense, Activation, Dropout

def plotSamples(samples, axis):
    length = len(samples)
    for index in range(0, length):
        plt.plot(1, 5, index + 1)
        plt.plot(axis[samples[index], :])
        plt.title("A Sample from Accelorometer `x` for class {}".format(index))
        plt.ylabel("gravity")
        plt.xlabel("Sampling Window ID")
        plt.show()


def plotMeanColor (x, y, z, readings_color):

    colors = ['red', 'green', 'cyan', 'blue', 'yellow']
    figure = plt.figure()
    chart = Axes3D(figure)

    chart.scatter(x, y, z, c=readings_color, cmap=matplotlib.colors.ListedColormap(colors))
    chart.set_xlabel("Accelerometer x mean value")
    chart.set_ylabel("Accelerometer y mean value")
    chart.set_zlabel("Accelerometer z mean value")

    x = [patches.Patch(color='red', label='Laying')
        , patches.Patch(color='green', label='Sitting')
        , patches.Patch(color='cyan', label='Climbing_Stiars')
        , patches.Patch(color='blue', label='Standing')
        , patches.Patch(color='yellow', label='Walking')]

    plt.legend(handles=x)
    plt.show()

mat_data_train = loadmat('rawSensorData_train.mat')
mat_data_test = loadmat('rawSensorData_test.mat')
mat_labels = loadmat('labels.mat')

attribute_map = {1: 0, 2: 1, 3: 2, 4: 3, 5: 4}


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

label_train = mat_labels['train_labels']
label_test = mat_labels['test_labels']

label_train = np.vectorize(attribute_map.get)(label_train)
label_test = np.vectorize(attribute_map.get)(label_test)

print("************* part 3.1.a ****************")

indexes = []
for i in range(0, 5):
    temp = np.where(label_train == i)[0][0]
    indexes.append(temp)
plotSamples(indexes, acc_x_train)

# mean of data
acc_x_train_mean = np.mean(acc_x_train, axis=1)
acc_x_test_mean = np.mean(acc_x_test, axis=1)

acc_y_train_mean = np.mean(acc_y_train, axis=1)
acc_y_test_mean = np.mean(acc_y_test, axis=1)

acc_z_train_mean = np.mean(acc_z_train, axis=1)
acc_z_test_mean = np.mean(acc_z_test, axis=1)

gyro_x_train_mean = np.mean(gyro_x_train, axis=1)
gyro_x_test_mean = np.mean(gyro_x_test, axis=1)

gyro_y_train_mean = np.mean(gyro_y_train, axis=1)
gyro_y_test_mean = np.mean(gyro_y_test, axis=1)

gyro_z_train_mean = np.mean(gyro_z_train, axis=1)
gyro_z_test_mean = np.mean(gyro_z_test, axis=1)



# std of data

acc_x_train_std = np.std(acc_x_train, axis=1)
acc_x_test_std = np.std(acc_x_test, axis=1)

acc_y_train_std = np.std(acc_y_train, axis=1)
acc_y_test_std = np.std(acc_y_test, axis=1)

acc_z_train_std = np.std(acc_z_train, axis=1)
acc_z_test_std = np.std(acc_z_test, axis=1)

gyro_x_train_std = np.std(gyro_x_train, axis=1)
gyro_x_test_std = np.std(gyro_x_test, axis=1)

gyro_y_train_std = np.std(gyro_y_train, axis=1)
gyro_y_test_std = np.std(gyro_y_test, axis=1)

gyro_z_train_std = np.std(gyro_z_train, axis=1)
gyro_z_test_std = np.std(gyro_z_test, axis=1)


plotMeanColor(acc_x_train_mean, acc_y_train_mean, acc_z_train_mean, label_train[:,0])

train_data = np.column_stack((acc_x_train_mean, acc_y_train_mean, acc_z_train_mean, acc_x_train_std, acc_y_train_std, acc_z_train_std,
                      gyro_x_train_mean, gyro_y_train_mean, gyro_z_train_mean, gyro_x_train_std, gyro_y_train_std, gyro_z_train_std))
test_data = np.column_stack((acc_x_test_mean, acc_y_test_mean, acc_z_test_mean, acc_x_test_std, acc_y_test_std, acc_z_test_std,
                      gyro_x_test_mean, gyro_y_test_mean, gyro_z_test_mean, gyro_x_test_std, gyro_y_test_std, gyro_z_test_std))


#Apply Standardization
from sklearn.preprocessing import StandardScaler as ss
sc = ss()
train_data = sc.fit_transform(train_data)
test_data = sc.transform(test_data)



# creating neural network

#convert to one-hot
train_labels_enc = to_categorical(label_train)
test_labels_enc = to_categorical(label_test)

num_inputs = 12
num_labels = 5

model = Sequential()

model.add(Dense(128, input_shape=(num_inputs,)))
model.add(Activation('relu'))

model.add(Dense(128, kernel_regularizer=regularizers.l2(0.01)))  #just to demonstrate regularization, Dense(10) is also fine
model.add(Activation('relu'))

model.add(Dense(num_labels))
model.add(Activation('softmax'))
model.summary()
#sgd = optimizers.SGD(lr=0.05)
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])


history = model.fit(train_data, train_labels_enc, validation_split=0.3, epochs=30)
test_loss, test_acc = model.evaluate(test_data,  test_labels_enc, verbose=2)
print('\nTest loss: ', test_loss)  #if loss is much higher than training, maybe overfit or model too small
print('\nTest accuracy: ', test_acc)

train_loss, train_acc = model.evaluate(train_data, train_labels_enc, verbose=2)
print('\nTrain loss: ', train_loss)  #if loss is much higher than training, maybe overfit or model too small
print('\nTrain accuracy: ', train_acc)



plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])  # if validation_split>0
plt.title('Model TRAIN accuracy')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc='upper left')

plt.figure()
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])  # if validation_split>0
plt.title('Model TRAIN loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['Train', 'Val'], loc='upper left')
plt.show()

labels_train_pred = model.predict_classes(train_data)
labels_test_pred = model.predict_classes(test_data)
conf_mat_train = confusion_matrix(labels_train_pred, label_train)
acc_score_train = accuracy_score(labels_train_pred, label_train)
conf_mat_test = confusion_matrix(labels_test_pred, label_test)
acc_score_test = accuracy_score(labels_test_pred, label_test)
print("************* part 4.c (confusion matrix (Neural network)) ****************")
print("-------- Train --------")
print(conf_mat_train)
print("Accuracy: {}".format(acc_score_train))
print("-------- Test --------")
print(conf_mat_test)
print("Accuracy: {}".format(acc_score_test))



svm_rbf = svm.SVC(gamma='scale',kernel='rbf', probability=True) #kernel='rbf' is default, also #'linear'
svm_rbf = svm_rbf.fit(train_data, label_train) #fit with train data and labels as usual
y_pred_rbf = svm_rbf.predict(test_data) #predict class of test data
X_pred_rbf = svm_rbf.predict(train_data) #predict class of test data

conf_mat_train_rbf = confusion_matrix(X_pred_rbf , label_train )
acc_score_train = accuracy_score(X_pred_rbf, label_train)
conf_mat_test_rbf = confusion_matrix(y_pred_rbf, label_test)
acc_score_test = accuracy_score(y_pred_rbf, label_test)
print("************* part 6.a (confusion matrix (SVM)) ****************")
print("-------- Train --------")
print(conf_mat_train_rbf)
print("Accuracy: {}".format(acc_score_train))
print("-------- Test --------")
print(conf_mat_test_rbf)
print("Accuracy: {}".format(acc_score_test))