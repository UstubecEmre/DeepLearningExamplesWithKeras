""""
IMDB veri setini kullanarak RNN modeli oluşturalım.
"""
#%% import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import tensorflow as tf 
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from sklearn.metrics import classification_report, roc_curve, auc

import keras_tuner as kt 
from keras_tuner.tuners import RandomSearch

import warnings
warnings.filterwarnings("ignore")
import logging


#%% load dataset
def load_imdb_dataset(numwords:int = 10000)-> tuple[np.ndarray, np.ndarray, np.ndarray, np.andarray]:
    """IMDB veri setini yukler
    Arguments:
        numwords: int, number of most_frequencies words on dataset  
    Returns:
        X_train: np.ndarray
        y_train: np.ndarray
        X_test:np.ndarray
        y_test: np.ndarray 
    """
    
    if not isinstance(numwords, int):
        logging.warning("[WARNING] 'numwords' argument must be an integer")
        return None,None, None, None 
    try:
        (X_train, y_train), (X_test, y_test) = imdb.load_data(numwords = numwords)
        logging.info("[INFO] IMDB dataset loaded successfully")
        return X_train, y_train, X_test, y_test 
    except Exception as err:
        logging.error(f"[ERR] IMDB dataset could not be loaded: {err}")
        return None, None , None, None


def preprocessed_features(X_train: np.ndarray,
                          X_test: np.ndarray,
                          maxlen: int = 100) -> tuple[np.ndarray, np.ndarray]:
    if X_train is None or not isinstance(X_train, int):
        logging.warning("[WARNING] 'X_train' argument must be non-None NumPy array")
        return None, None
    if X_test is None or not isinstance(X_test, int):
        logging.warning("[WARNING] 'X_test' argument must be non-None NumPy array")
        return None, None
    if not isinstance(maxlen,int):
        logging.warning("[WARNING]'maxlen' argument must be an integer. ")
        return None, None
    if (maxlen <= 0) or (maxlen > 250):
        logging.warning("[WARNING] 'maxlen' argument must be between 1 and 250")
        return None, None 
    
    try:
        X_train_padded = pad_sequences(X_train, maxlen = maxlen)
        X_test_padded = pad_sequences(X_test, maxlen = maxlen)
        logging.info("[INFO] Padding operation for 'X_train' and 'X_test' completed succesfully")
        return X_train_padded, X_test_padded
    except Exception as err:
        logging.error(f"[ERR] Padding operation failed: {err}")
        return None, None
 
#%% Data preprocessing



#%% Create a model and compile 




#%% Hyperparameter tuning and model training




#%% Evaluate model