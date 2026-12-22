# -*- coding: utf-8 -*-
"""
Created on Fri May 28 11:36:50 2021

@author: Boxuan Zhang, Frederik Bialek, Jessica Romeis, Andres Mejia-Wille, Juan Camilo Cobo
"""



import sys
import numpy as np
from PIL import Image
import os
import pandas as pd
import random
from matplotlib import pyplot 
from keras.models import load_model
from keras.models import Sequential
from keras.layers import Conv2D
from keras.layers import MaxPooling2D
from keras.layers import Dense
from keras.layers import Flatten
from tensorflow.keras.optimizers import SGD
from keras.callbacks import ModelCheckpoint
from sklearn.preprocessing import OneHotEncoder
import datetime
from scipy.ndimage import convolve



random.seed(42) 



"""
"""
"""
LOAD DATASET
"""
"""
"""


"""
Define a gauss filter for the bluring convolution
"""
def gauss2d(sigma, fsize):
    m, n = fsize[0], fsize[1]
    x = np.arange (-m / 2 + 0.5, m / 2)
    y = np.arange (-n / 2 + 0.5, n / 2)
    X, Y = np.meshgrid(x, y, sparse = True)
    g = np.exp(-(X ** 2 + Y ** 2) / (2 * sigma ** 2))
    return g / np.sum(g)


"""
Get dataset_X from a single image
"""
def single_image_extraction(path, subset_locations, n_subset, subset_size, GF, sigma, fsize, TS, threshold):
    # read a image, product a array for gray scale image:
    image = Image.open(path)                                                   # open the image with 'path'
    image_array = np.array(image)                                              # convert the image into a array with RGB Channel
    gray_array = np.dot(image_array,[0.2990, 0.5870, 0.1140])                  # convert the RGB array into a gray value image      
    # create a matrix for dataset_X of a single image:
    subsets_matrix = np.zeros((n_subset, subset_size, subset_size))            # define an array to store image subsets  
    # get dataset_X of each subset in a single image:
    for i in range(0, n_subset):                                               # do the extraction 6 times
        # make subset:        
        a = int(subset_locations[2*i+1] - subset_size/2)                       # compute the upper boudary of the subset
        b = int(subset_locations[2*i+1] + subset_size/2)                       # compute the lower boudary of the subset
        c = int(subset_locations[2*i] - subset_size/2)                         # compute the left boudary of the subset
        d = int(subset_locations[2*i] + subset_size/2)                         # compute the right boudary of the subset
        subset = gray_array[a:b, c:d]                                          # get the subset                      
        # normalize subset:     
        subset = (subset - np.min(subset))/(np.max(subset) - np.min(subset))   # normalize the subtset, set each pixel value between 0 and 1
        # bluring convolution:
        if GF:             
             gauss_filter = gauss2d(sigma, (fsize,fsize))                      # create a gauss filter for the bluring convolution
             subset = convolve(subset, gauss_filter, mode='mirror') 
        # make dataset_X from a subset:
        subsets_matrix[i, :, :] = subset                                       # store the subset in the defined array
    # binarize the subsets:
    if TS: 
        subsets_matrix[subsets_matrix < threshold] = 0
        subsets_matrix[subsets_matrix >= threshold] = 1
    return subsets_matrix


"""
Get dataset_X from all images
"""
def dataset_X_extraction(root_path_X, subset_locations_reference, subset_locations_with_displacement,\
                         n_subset, subset_size, GF, sigma, fsize, TS, threshold):   
    # get the paths of all images, also the number of images, then compute the total subset number:       
    list_of_paths = os.listdir(root_path_X)                                    # store the path of each single image of a folder in a list     
    image_number, = np.shape(list_of_paths)                                    # get the amount of the images of the folder
    X_number = (image_number-1) * n_subset                                     # compute the total amount of subsets
    # create a matrix for dataset_X of all images:
    dataset_X = np.zeros((X_number, subset_size, subset_size, 2))              # define an array to store the data set X, which contants all of the subsets with corresponding subsets without displacement 
    # get dataset_X of all images:
    dataset_X_ref = single_image_extraction(root_path_X+'/'+list_of_paths[image_number-1],\
                                            subset_locations_reference, n_subset, subset_size,\
                                            GF, sigma, fsize, TS, threshold)        # get the corresponding subsets without displacement 
    for i in range(0, image_number-1):
        dataset_X_temp = single_image_extraction(root_path_X+'/'+list_of_paths[i],\
                                                 subset_locations_with_displacement[i], n_subset, subset_size,\
                                                 GF, sigma, fsize, TS, threshold)   # get the subsets with displacement
        dataset_X[i*n_subset:(i+1)*n_subset, :, :, 0] = dataset_X_temp         # store the subsets with displacement in the defined array
        dataset_X[i*n_subset:(i+1)*n_subset, :, :, 1] = dataset_X_ref          # store the corresponding subsets without displacement in the defined array
    return dataset_X

    
"""
Get total dataset_X in 4 directions
"""
def dataset_X_all_directions(dataset_X):
    # clockwise 0 degree, +x direction:
    dataset_X_total = dataset_X                                                  # define a final data set X with 4 directions, store the original data set X
    # clockwise 180 degree, -x direction:
    dataset_X_temp = np.rot90(dataset_X, 2, axes=(1, 2))                         # rotate the original subsets clockwise 180 degree
    dataset_X_total = np.concatenate((dataset_X_total, dataset_X_temp), axis=0)  # store the rotated subsets
    # clockwise -90 degree, +y direction:
    dataset_X_temp = np.rot90(dataset_X, 1, axes=(1, 2))                         # rotate the original subsets clockwise -90 degree
    dataset_X_total = np.concatenate((dataset_X_total, dataset_X_temp), axis=0)  # store the rotated subsets
    # clockwise 90 degree, -y direction:
    dataset_X_temp = np.rot90(dataset_X, -1, axes=(1, 2))                        # rotate the original subsets clockwise 90 degree
    dataset_X_total = np.concatenate((dataset_X_total, dataset_X_temp), axis=0)  # store the rotated subsets
    return dataset_X_total


"""
Separate dataset_Y in ten's digit, unit's digit and first digit after the decimal point
"""
def dataset_Y_separation(path_Y):
    # read dataset_Y from excel table, enforce the matrix to a vector:
    dataset_Y = pd.read_excel(path_Y)                                          # read the data set Y from a excel file
    dataset_Y = dataset_Y.iloc[:,:-2].to_numpy()                               # store the displacements information in a array
    # get size of array dataset_Y:
    H, W = np.shape(dataset_Y)                                                 # get the size of the array
    # create three arrays to store ten's digit, unit's digit and first digit after the decimal point:
    dataset_Y_1, dataset_Y_2, dataset_Y_3 = np.zeros((H,W)), np.zeros((H,W)), np.zeros((H,W))    # define 3 arrays for 3 output data set Y
    #  get the values of the three arrays:
    for i in range(0,H):                                                       # for each row
        for j in range(0,W):                                                   # for each column
            if(dataset_Y[i,j]<0):                                              # if the displacement is negativ:
                dataset_Y_1[i,j] = -int(-dataset_Y[i,j] % 100 / 10)            # get the ten's digit of displacement and store it in dataset_Y_1
                dataset_Y_2[i,j] = -int(-dataset_Y[i,j] % 10)                  # get the unit's digit of displacement and store it in dataset_Y_2
                dataset_Y_3[i,j] = -int(-dataset_Y[i,j] % 1 / 0.1)             # get the first digit after the decimal point of displacement and store it in dataset_Y_3
            else:                                                              # if the displacement is positiv:
                dataset_Y_1[i,j] = int(dataset_Y[i,j] % 100 / 10)              # get the ten's digit of displacement and store it in dataset_Y_1
                dataset_Y_2[i,j] = int(dataset_Y[i,j] % 10)                    # get the unit's digit of displacement and store it in dataset_Y_2
                dataset_Y_3[i,j] = int(dataset_Y[i,j] % 1 / 0.1)               # get the first digit after the decimal point of displacement and store it in dataset_Y_3
    return dataset_Y_1, dataset_Y_2, dataset_Y_3


"""
Get total dataset_Y in 4 directions, and encode it
"""
def dataset_Y_preparation(dataset_Y):
    # create a array for dataset_Y in all directions:
    dataset_Y_flatten = dataset_Y.flatten()                                    # convert the original data set Y into a list
    Y_number, = np.shape(dataset_Y_flatten)                                    # get the anount of displacement
    dataset_Y_total = np.zeros(Y_number*2)                                     # define an array to store the final data set Y
    # get total dataset_Y in all directions:
    for i in range(0,int(Y_number/2)):                                         # separate the data Y into x and y directions, and generate the full data set in four directions
        # data Y in +x direction: 
        dataset_Y_total[i] = dataset_Y_flatten[i*2]                            # store the displacements in x direction in the data set Y
        # data Y in -x direction:
        dataset_Y_total[i+int(Y_number/2)] = -dataset_Y_flatten[i*2]           # store the displacements in -x direction in the data set Y
        # data Y in +y direction:
        dataset_Y_total[i+Y_number] = dataset_Y_flatten[i*2 + 1]               # store the displacements in y direction in the data set Y
        # data Y in -y direction:
        dataset_Y_total[i+int(Y_number/2)*3] = -dataset_Y_flatten[i*2 + 1]     # store the displacements in -y direction in the data set Y
    # set all negative values into 0:
    for i in range(0,Y_number*2):
        if (dataset_Y_total[i] < 0):
            dataset_Y_total[i] = 0                                             # for all the displacements, if the value is negative, convert it into 0
    # one-hot encoder:
    dataset_Y_total = OneHotEncoder().fit_transform(dataset_Y_total.reshape(Y_number*2,1)).todense()       # do one-hot encoding to all the data Y
    return dataset_Y_total


"""
Separate dataset in training dataset and validation dataset
"""
def dataset_separation(dataset_X, dataset_Y, training_amount):
    # create arrays for storing values:
    size, subset_size, subset_size, mm = np.shape(dataset_X)                         # get the size of the array that stored data set X
    size, class_amount = np.shape(dataset_Y)                                         # get the size of the array that stored data set Y
    X_train = np.zeros((int(size*training_amount), subset_size, subset_size, 2))     # define an array to store the training data set X
    X_test = np.zeros((int(size*(1-training_amount)), subset_size, subset_size, 2))  # define an array to store the test data set X
    Y_train = np.zeros((int(size*training_amount), class_amount))                    # define an array to store the training data set Y
    Y_test = np.zeros((int(size*(1-training_amount)), class_amount))                 # define an array to store the test data set Y
    # create a array for random index:       
    random_index = random.sample(range(0,size), size)                                # generate the index for selection randomly
    # implement the separation:
    for i in range(0, int(size*training_amount)):                                    # select training data based one the first training amount of random index
        X_train[i] = dataset_X[random_index[i]]                                      # select training data set X
        Y_train[i] = dataset_Y[random_index[i]]                                      # select training data set Y
    for i in range(0, int(size*(1-training_amount))):                                # select test data based one the other random index
        X_test[i] = dataset_X[random_index[int(size*training_amount)+i]]             # select test data set X  
        Y_test[i] = dataset_Y[random_index[int(size*training_amount)+i]]             # select test data set Y
    return X_train, Y_train, X_test, Y_test


"""
Load dataset
"""
def load_dataset(root_path_X, dataset_Y, subset_locations_reference, subset_locations_with_displacement,\
                 n_subset, subset_size, GF, sigma, fsize, TS, threshold, training_amount):
    dataset_X = dataset_X_extraction(root_path_X, subset_locations_reference, subset_locations_with_displacement,\
                                     n_subset, subset_size, GF, sigma, fsize, TS, threshold)                          # get the data set X 
    dataset_X_total = dataset_X_all_directions(dataset_X)                                                             # get the final data set X in all four directions
    dataset_Y_total = dataset_Y_preparation(dataset_Y)                                                                # get the final data set Y in all four directions
    X_train, Y_train, X_test, Y_test = dataset_separation(dataset_X_total, dataset_Y_total, training_amount)          # separate the dataset into training data set and test data set
    return X_train, Y_train, X_test, Y_test
   


"""
"""
"""
CNN MODEL AND MODEL EVALUATION
"""
"""
"""


"""
Create CNN model 
"""
def define_model_CNN(subset_size, class_amount):
    model = Sequential()                                                       # set the model method as sequential
    model.add(Conv2D(16, (5, 5), activation='relu', kernel_initializer='he_uniform', padding='same', input_shape=(subset_size, subset_size, 2)))   # set the first convolutional layer  
    model.add(Conv2D(16, (5, 5), activation='relu', kernel_initializer='he_uniform', padding='same'))                                              # add a convolutional layer
    model.add(MaxPooling2D((2, 2)))                                                                                                                # add a pooling layer
    model.add(Conv2D(32, (5, 5), activation='relu', kernel_initializer='he_uniform', padding='same'))   # add a convolutional layer
    model.add(Conv2D(32, (5, 5), activation='relu', kernel_initializer='he_uniform', padding='same'))   # add a convolutional layer
    model.add(MaxPooling2D((2, 2)))                                                                     # add a pooling layer
    model.add(Conv2D(64, (5, 5), activation='relu', kernel_initializer='he_uniform', padding='same'))   # add a convolutional layer
    model.add(Conv2D(64, (5, 5), activation='relu', kernel_initializer='he_uniform', padding='same'))   # add a convolutional layer
    model.add(MaxPooling2D((2, 2)))                                                                     # add a pooling layer
    model.add(Flatten())                                                       # prepare for fully connected layer
    model.add(Dense(64, activation='relu', kernel_initializer='he_uniform'))   # add a fully connected layer
    model.add(Dense(32, activation='relu', kernel_initializer='he_uniform'))   # add a fully connected layer
    model.add(Dense(16, activation='relu', kernel_initializer='he_uniform'))   # add a fully connected layer
    model.add(Dense(class_amount, activation='softmax'))                                  # definte the activition function to get output
    opt = SGD(lr=0.001, momentum=0.9)                                                     # define the optimization parameters
    model.compile(optimizer=opt, loss='categorical_crossentropy', metrics=['accuracy'])   # optimize the model 
    return model


"""
Present Results, evaluate the model, generate a graphic evaluation
"""
def summarize_diagnostics(history, filename):
 	pyplot.subplots_adjust(hspace=0.35)                                        # adjust the subplot location
    # plot loss:
 	pyplot.subplot(211)                                                        # plot the fisrt subplot for Cross Entropy Loss
 	pyplot.title('Cross Entropy Loss')                                         # difine the title
 	pyplot.plot(history.history['loss'], color='blue', label='train')          # plot the Cross Entropy Loss of training
 	pyplot.plot(history.history['val_loss'], color='orange', label='test')     # plot the Cross Entropy Loss of validation
 	# plot accuracy:
 	pyplot.subplot(212)                                                        # plot the second subplot for Classification Accuracy
 	pyplot.title('Classification Accuracy')                                    # difine the title
 	pyplot.plot(history.history['accuracy'], color='blue', label='train')      # plot the Classification Accuracy of training
 	pyplot.plot(history.history['val_accuracy'], color='orange', label='test') # plot the Classification Accuracy of validation
 	# save plot to file:
 	pyplot.savefig(filename + '.png')                                          # save the plot
 	pyplot.close()



"""
"""
"""
DISPLACEMENT PREDICTION
"""
"""
"""
  

"""
Single CNN prediction, get the number of ten's digit, unit's digit or first digit after the decimal point
"""
def prediction_single_CNN(root_path_X, subset_locations_reference, subset_locations_with_displacement,\
                          n_subset, subset_size, GF, sigma, fsize, TS, threshold, name_CNN):
    # load CNN models:
    CNN = load_model(name_CNN)                                                 # load a trained model to do the prediction
    # load dataset:
    dataset_X = dataset_X_extraction(root_path_X, subset_locations_reference, subset_locations_with_displacement,\
                                     n_subset, subset_size, GF, sigma, fsize, TS, threshold)    # get the data set X to do the prediction
    dataset_X_total = dataset_X_all_directions(dataset_X)                                       # get the final data set X in all four directions to do the prediction                                       
    # prediction:
    predict_x = CNN.predict(dataset_X_total) 
    classes = np.argmax(predict_x, axis=1)                                     # make prediction
    # classes calculation:
    size, = np.shape(classes)                                                  # get the amount of prediction
    subset_amount = int(size/4)                                                # compute the amount of subset
    image_amount = int(size/24)                                                # compute the amount of image
    classes_X = classes[0:subset_amount] - classes[subset_amount:subset_amount*2]                     # compute the prediction in x direction
    classes_Y = classes[subset_amount*2:subset_amount*3] - classes[subset_amount*3:subset_amount*4]   # compute the prediction in y direction
    # generate output of classes:
    classes_collection = np.zeros((image_amount, 12))                          # define an array to store the predictions
    for i in range(0, image_amount):                                           # for all images
        for j in range(0, n_subset):                                           # for all subsets
            classes_collection[i, j*2] = classes_X[i*n_subset+j]               # store the predictions in x direction
            classes_collection[i, j*2+1] = classes_Y[i*n_subset+j]             # store the predictions in y direction
    return classes_collection


"""
Displacement prediction
"""
def prediction(root_path_X, subset_locations_reference, n_subset, subset_size_1, subset_size_2, subset_size_3,\
               GF, sigma, fsize, TS, threshold, name_CNN1, name_CNN2, name_CNN3):
    # calculate the amount of images:
    list_of_paths = os.listdir(root_path_X)                                    # get the list of data X paths
    image_mount, = np.shape(list_of_paths)                                     # get the amount of images
    # calculate the displacements by ten's digit:
    subset_locations_with_displacement_1 = np.tile(subset_locations_reference, (image_mount-1, 1))                                     # get the original subset location for the ten's digit prediction
    classes_collection_1 = prediction_single_CNN(root_path_X, subset_locations_reference, subset_locations_with_displacement_1,\
                                                 n_subset, subset_size_1, GF, sigma, fsize, TS, threshold, name_CNN1)                  # make the ten's digit prediction
    # calculate the displacements by unit's digit: 
    subset_locations_with_displacement_2 = subset_locations_with_displacement_1 + classes_collection_1*10                              # get the original subset location for the unit's digit prediction
    classes_collection_2 = prediction_single_CNN(root_path_X, subset_locations_reference, subset_locations_with_displacement_2,\
                                                 n_subset, subset_size_2, GF, sigma, fsize, TS, threshold, name_CNN2)                  # make the unit's digit prediction
    # calculate the displacements by first digit after the decimal point: 
    subset_locations_with_displacement_3 = subset_locations_with_displacement_2 + classes_collection_2                                 # get the original subset location for the first digit after the decimal point prediction
    classes_collection_3 = prediction_single_CNN(root_path_X, subset_locations_reference, subset_locations_with_displacement_3,\
                                                 n_subset, subset_size_3, GF, sigma, fsize, TS, threshold, name_CNN3)                  # make the first digit after the decimal point prediction
    #calculate the results of prediction:
    result = classes_collection_1*10 + classes_collection_2 + classes_collection_3*0.1      # compute the displacements from the three predictons
    return result



"""
"""
"""
MAIN CODE
"""
"""
"""

task_number = 0

"""
Dataset Generator
"""
if (task_number == 0):
    # define the parameters to generate the dataset:
    root_path_X = 'Training/Trainingsdaten_CNN_X'
    list_of_paths = os.listdir(root_path_X)                                        # get the list of data X paths
    image_number, = np.shape(list_of_paths)                                        # get the amount of images
    path_Y = 'Training/Trainingsdaten_CNN_Y.xlsx'
    subset_locations_reference = np.array([758,565,1158,985,1628,1493,295,1241,764,1751,279,1723])
    subset_amount = 6
    subset_size = 50
    Gauss_Filter = False
    sigma = 1.4
    fsize = 5
    Binarizing = False
    threshold = 0.45
    training_amount = 3/4
    # get dataset_Y of ten's digit, unit's digit and first digit after the decimal point:
    dataset_Y_1, dataset_Y_2, dataset_Y_3 = dataset_Y_separation(path_Y)           # separate the original data set Y into ten's digit, unit's digit and first digit after the decimal point
    # culculate the subset locations for different CNN:
    subset_locations_with_displacement_1 = np.tile(subset_locations_reference, (image_number-1, 1))   # get the locations of the subsets with displacement
    subset_locations_with_displacement_2 = subset_locations_with_displacement_1 + dataset_Y_1*10      # compute the locations of the subsets with diplacement (only unit's digit and first digit after the decimal point)
    subset_locations_with_displacement_3 = subset_locations_with_displacement_2 + dataset_Y_2         # compute the locations of the subsets with diplacement (only first digit after the decimal point)
    # generate the dataset for ten's digit:
    X_train_1, Y_train_1, X_test_1, Y_test_1 = load_dataset(root_path_X, dataset_Y_1, subset_locations_reference,\
                                                  subset_locations_with_displacement_1, subset_amount, subset_size,\
                                                  Gauss_Filter, sigma, fsize, Binarizing, threshold, training_amount)
    # generate the dataset for unit's digit:
    X_train_2, Y_train_2, X_test_2, Y_test_2 = load_dataset(root_path_X, dataset_Y_2, subset_locations_reference,\
                                                  subset_locations_with_displacement_2, subset_amount, subset_size,\
                                                  Gauss_Filter, sigma, fsize, Binarizing, threshold, training_amount)
    # generate the dataset for first digit after the decimal point
    X_train_3, Y_train_3, X_test_3, Y_test_3 = load_dataset(root_path_X, dataset_Y_3, subset_locations_reference,\
                                                  subset_locations_with_displacement_3, subset_amount, subset_size,\
                                                  Gauss_Filter, sigma, fsize, Binarizing, threshold, training_amount)
    # save the datasets in a npz file:
    np.savez('Datasets_50x50_F_F.npz',\
              xtr1 = X_train_1, ytr1 = Y_train_1, xte1 = X_test_1, yte1 = Y_test_1,\
              xtr2 = X_train_2, ytr2 = Y_train_2, xte2 = X_test_2, yte2 = Y_test_2,\
              xtr3 = X_train_3, ytr3 = Y_train_3, xte3 = X_test_3, yte3 = Y_test_3)


"""
Training 
"""
if (task_number == 1):
    # define the model name:
    filename = 'CNN3_100'
    filepath = filename + '.h5'    
    # set a clock:
    starttime = datetime.datetime.now()   
    # load dataset:
    datasets = np.load('Datasets_50x50_F_F.npz')
    X_train = datasets['xtr1']
    Y_train = datasets['ytr1']
    X_test = datasets['xte1']
    Y_test = datasets['yte1']
    subset_size = np.shape(X_train)[1]
    amount_size, class_amount = np.shape(Y_test)  
    # CNN model creating:
    CNN = define_model_CNN(subset_size, class_amount) 
    # CNN model training and save the best model:  
    checkpoint = ModelCheckpoint(filepath, monitor='val_accuracy', verbose=1, save_best_only=True, mode='max')
    callbacks_list = [checkpoint]   
    history = CNN.fit(X_train, Y_train, epochs=100, batch_size=64, validation_data=(X_test, Y_test), callbacks=callbacks_list, verbose=1)      
    # culculate the training time cost:
    endtime = datetime.datetime.now()
    print('\n'*3)
    print('Time cost for single image Prediction:')
    print(endtime - starttime)  
    # CNN model evaluating:
    summarize_diagnostics(history, filename)   
    CNN = load_model(filepath)
    _, acc = CNN.evaluate(X_test, Y_test, verbose=1)
    print('\n'*3)
    print('Accuracy of Validation:')
    print('%.3f' % (acc * 100.0) + '%')
 
    
"""
Prediction Evaluating
"""
if (task_number == 2):
    # set a clock:
    starttime = datetime.datetime.now()
    # initialization for prediction, the subset parameters with order of x1,y1,x2,y2,x3,y3,x1S,y1S,x2S,y2S,x3S,y3S:
    root_path_X = 'Evaluating/Trainingsdaten_CNN_X'
    subset_locations_reference = np.array([758,565,1158,985,1628,1493,295,1241,764,1751,279,1723])
    subset_size_1 = 80
    subset_size_2 = 80
    subset_size_3 = 80
    name_CNN1 = 'Tuning/Models/CNN1_93.h5'
    name_CNN2 = 'Tuning/Models/CNN2_93.h5'
    name_CNN3 = 'Tuning/Models/CNN3_93.h5'
    subset_amount = 6
    Gauss_Filter = False
    sigma = 1.4
    fsize = 5
    Binarizing = False
    threshold = 0.45
    # prediction:
    result = prediction(root_path_X, subset_locations_reference, subset_amount, subset_size_1, subset_size_2, subset_size_3,\
                        Gauss_Filter, sigma, fsize, Binarizing, threshold, name_CNN1, name_CNN2, name_CNN3)
    # culculate the average time cost:
    endtime = datetime.datetime.now()
    list_of_paths = os.listdir(root_path_X)
    image_number, = np.shape(list_of_paths)
    print('\n'*3)
    print('Time cost for single image Prediction:')
    print((endtime - starttime)/(image_number-1))    
    # culculate the average error in percent:
    path_Y = 'Evaluating/Trainingsdaten_CNN_Y.xlsx'
    dataset_Y = pd.read_excel(path_Y)
    dataset_Y = dataset_Y.iloc[:,:-2].to_numpy()    
    mean_error = np.mean(np.abs((result - dataset_Y)/dataset_Y))
    print('\n'*3)
    print('Average error in percent:')
    print('%.3f' % (mean_error * 100.0) + '%')    
    # culculate the first 10 maximal errors in pixels:
    max_errors = np.abs(result - dataset_Y).flatten()
    max_errors = np.sort(max_errors)
    print('\n'*3)
    print('Maximal errors in pixels:')
    for i in range(0,10):
        print('%.2f' % (max_errors[-1-i]) + 'Pixels')
        print('\n')
    
   
"""
Prediction
"""
if (task_number == 3):
    starttime = datetime.datetime.now()
    # initialization for prediction, the subset parameters with order of x1,y1,x2,y2,x3,y3,x1S,y1S,x2S,y2S,x3S,y3S:
    root_path_X = 'Prediction'
    subset_locations_reference = np.array([1350,817,874,314,1751,91,124,1521,235,803,437,1696])
    subset_size_1 = 46
    subset_size_2 = 94
    subset_size_3 = 82
    name_CNN1 = 'Tuning/Models/CNN1_05.h5'
    name_CNN2 = 'Tuning/Models/CNN2_17.h5'
    name_CNN3 = 'Tuning/Models/CNN3_14.h5'
    subset_amount = 6
    Gauss_Filter = False
    sigma = 1.4
    fsize = 5
    Binarizing = False
    threshold = 0.45
    # Prediction, out put the result in a array with order of x1,y1,x2,y2,x3,y3,x1S,y1S,x2S,y2S,x3S,y3S:
    result = prediction(root_path_X, subset_locations_reference, subset_amount, subset_size_1, subset_size_2, subset_size_3,\
                        Gauss_Filter, sigma, fsize, Binarizing, threshold, name_CNN1, name_CNN2, name_CNN3)
    endtime = datetime.datetime.now()
    print('\n'*3)
    print('Time cost for single image Prediction:')
    print(endtime - starttime)        
    print('\n'*3)
    print('Result of prediction:')
    print(result)

