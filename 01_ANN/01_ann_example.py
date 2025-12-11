#%% import required libraries (Gerekli kutuphaneleri iceriye aktaralım)
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 
import tensorflow 
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical # kategorik verilere cevirme
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint 
from tensorflow.keras.models import Sequential # sirali model
from tensorflow.keras.layers import Dense # bagli katmanlar
from tensorflow.keras.models import load_model # load model

import warnings 
warnings.filterwarnings("ignore")


import logging 
#%% load dataset 
def load_dataset():
    try:
        (X_train, y_train), (X_test, y_test) = mnist.load_data()
        logging.info("MNIST Dataset Loaded")
        return X_train, y_train, X_test, y_test
    except Exception as err:
        logging.error(f"[ERROR] An Unexpected Error Occured: {err}")

def show_some_images(X_train,
                     y_train, 
                     plot: bool = False, num_image: int = 6):
    
    if X_train is None or y_train is None:
        logging.warning("[WARNING] X_train or y_train cannot be empty")
        
    if not isinstance(plot, bool):
        logging.warning("[WARNING]'plot' argument must be a boolean")
    
    if not isinstance(num_image, int):
        logging.warning("[WARNING] 'num_image' argument must be an integer")
    if plot:
        logging.info("[INFO] MNIST data is being visualized.")
        plt.figure(figsize = (10, 5))
        for idx in range(num_image):
            plt.subplot(2, 3, idx + 1)    
            plt.imshow(X_train[idx], cmap = "gray")
            plt.title(f"Index: {idx}, label: {y_train[idx]}")
            plt.axis("off")
        plt.show()

def normalize_images(X_train, X_test, y_train, y_test):
    if X_train is None or X_test is None or y_train is None or y_test is None:
        logging.warning("[WARNING] 'X_train', 'X_test', 'y_train' or 'y_test' cannot be empty")
    
    try:
        # divide by 255
        X_train = X_train.reshape((X_train.shape[0], X_train.shape[1] * X_train.shape[2])).astype('float32') / 255
        X_test = X_test.reshape((X_test.shape[0], X_test.shape[1] * X_test.shape[2])).astype('float32') / 255
        
        # to categorical = apply one hot encoding
        y_train = to_categorical(y_train, 10) # 10: num_classes
        y_test = to_categorical(y_test, 10)
        return X_train, X_test, y_train, y_test
    except Exception as err:
        logging.error(f"[ERROR] An unexpected error occured: {err}")


def create_model(input_shape: int | tuple = 784, num_classes:int = 10):
    if not isinstance(input_shape, (int, tuple)):
        logging.warning("[WARNING] 'input_shape' argument must be an integer or a tuple")
    
    if not isinstance(num_classes, int):
        logging.warning("[WARNING] 'num_classes' argument must be an integer")
        
    model = Sequential()
    # first layer : 512 cell, Relu activation function, input_size = 28*28
    model.add(Dense(512, activation = 'relu', input_shape = (input_shape, )))    
    
    # second layer: 256 cell , activation tanh or relu
    model.add(Dense(256, activation = 'tanh'))
    
    # output layer => activation = softmax
    model.add(Dense(10, activation = 'softmax'))
    # show summary of model
    model.summary()   
    # compile model : optimizer => adam , loss => categorical_crossentropy , metric => accuracy
    history = model.compile(
        optimizer = 'adam',
        loss = 'categorical_crossentropy',
        metrics= ['accuracy']
    )
    
    return model

def setup_early_stopping():
    """Overfitting riskinin onune gecmek icin erken durdurma callback'ini olusturur """

    try:
        early_stopping = EarlyStopping(
            monitor = 'val_loss',
            patience = 3,
            restore_best_weights = True

        )
        logging.info("EarlyStopping callback successfully initialized.")
        return early_stopping
    except Exception as err:    
        logging.error(f"[ERR] An unexpected error occured: {err}")
        return None


def setup_checkpoint():
    try:
        checkpoint = ModelCheckpoint(
            "ann_best_model.h5", 
            monitor = 'val_loss',
            save_best_only = True
        )
        logging.info("ModelCheckpoint callback successfully initialized.")
        return checkpoint
    except Exception as err:
        logging.error(f"[ERR] An unexpected error occured: {err}")


# model training
def train_model(model, 
                X_train, 
                y_train,
                callbacks: list, 
                epochs: int = 10,
                batch_size: int = 64,
                validation_split:float = 0.2,
                ):

    if model is None:
        logging.warning("[WARNING] 'model' argument cannot be empty")
    
    if X_train is None or y_train is None:
        logging.warning("[WARNING] 'X_train' or 'y_train' argument cannot be empty")

    if not isinstance(callbacks, (list, tuple)):
        logging.warning("[WARNING] 'callbacks' argument must be a list or tuple")
    
    if not isinstance(epochs, int):
        logging.warning("[WARNING] 'epochs' argument must be a integer")
    
    if not isinstance(validation_split , float):
        logging.warning("'validation_split' argument must be a float")

    try:
        history = model.fit(
            X_train,
            y_train,
            epochs = epochs,
            batch_size = batch_size,
            validation_split = validation_split,
            callbacks = callbacks

        )
        logging.info("[INFO] Model trained succesfully")
        return history

    except Exception as err:
        logging.error(f"[ERR] An unexpected error occured: {err}")
        return None
    

def evaluate_model(model, X_test, y_test):
    if model is None:
        logging.warning("[WARNING] 'model' argument cannot be empty")
        return None, None
    if X_test is None or y_test is None:
        logging.warning("[WARNING] 'X_test' or 'y_test' arguments cannot be empty")
        return None, None
    try:
        test_loss , test_acc = model.evaluate(X_test, y_test)
        logging.info(f"Test Loss Score: {test_loss}\nTest Accuracy Score: {test_acc}")
        return test_loss, test_acc 
    except Exception as err:
        logging.error(f"[ERR] An unexpected error occured: {err}")
        return None, None 

def visualize_model_metrics(history, plot:bool = False):
    if history is None:
        logging.warning("'history' cannot be empty")
        return 
    
    if plot:
        logging.info("[INFO] Visualizing Model Metrics (Accuracy and Loss)")
        plt.figure(figsize = (12, 8))
        plt.plot(history.history["accuracy"], marker = "o", label = "Training Accuracy")
        plt.plot(history.history["val_accuracy"], marker = "o", label = "Validation Accuracy")
        plt.title("ANN Accuracy on MNIST Dataset")
        plt.xlabel("Epochs")
        plt.ylabel("Accuracy")
        plt.legend()
        plt.grid(True)
        plt.show()
        
        # visualize training and validation loss
        plt.figure(figsize = (12, 8))
        plt.plot(history.history["loss"], marker = "o", label = "Training Loss")
        plt.plot(history.history["val_loss"], marker = "o", label = "Validation Loss")
        plt.title("ANN Loss Scores on MNIST Dataset")
        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.legend()
        plt.grid(True)
        plt.show()
    logging.warning("If you want to visualize, you can change 'plot' argument to True")
    


def main():
    # 1.Load dataset
    X_train, y_train, X_test, y_test = load_dataset()
    
    # 2. show some images
    show_some_images(X_train = X_train,
                     y_train= y_train,
                     plot = True,
                     num_image = 6)
    
    # 3. Normalize and standardize features and target
    X_train_norm, X_test_norm, y_train_norm, y_test_norm = normalize_images(X_train= X_train, X_test= X_test, y_train= y_train, y_test= y_test)

    # 4. create model 
    model = create_model(input_shape= 784, num_classes= 10)
    
    # 5. define callbacks
    early_stopping = setup_early_stopping()
    # checkpoint = setup_checkpoint() 
    
    # 6.train model
    history = train_model(model, 
                          X_train= X_train_norm,
                          y_train = y_train_norm,
                          callbacks = [early_stopping],
                          epochs= 10,
                          batch_size= 64,
                          validation_split= 0.2)    
    
    # 7. evaluate model
    test_loss, test_acc = evaluate_model(model, X_test_norm, y_test_norm)
    
    # 8. visualize model metrics
    visualize_model_metrics(history= history, plot = True)
    
if __name__ == "__main__":
    main()