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
from tensorflow.keras.optimizers.legacy import RMSprop
from sklearn.metrics import classification_report, roc_curve, auc

import keras_tuner as kt 
from keras_tuner.tuners import RandomSearch

import warnings
warnings.filterwarnings("ignore")
import logging
from pathlib import Path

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
#%% Data preprocessing
def preprocessed_features(X_train: np.ndarray,
                          X_test: np.ndarray,
                          maxlen: int = 100) -> tuple[np.ndarray, np.ndarray]:
    """ 
    X_train ve X_test numpy dizilieri icin padding (boyut esitleme) islemi uygular
    (Performs padding on X_train and X_test.)

    Arguments:
        X_train: np.ndarray, egitim seti icin boyutu esit uzunluga getirilecek olan NumPy dizisi
        X_test: np.ndarray, test seti icin boyutu esit uzunluga getirilecek olan NumPy dizisi
        maxlen: int , default 100, her bir dizinin esitlenecegi boyut tutari (maximum kelime uzunlugu)
        
    Returns:
        X_train_padded: np.ndarray, boyutu esitlenmis egitim seti oznitelikleri
        X_test_padded: np.ndarray, boyutu esitlenmis test seti oznitelikleri
    
    """
    
    if X_train is None or not isinstance(X_train, np.ndarray):
        logging.warning("[WARNING] 'X_train' argument must be non-None NumPy array")
        return None, None
    if X_test is None or not isinstance(X_test, np.ndarray):
        logging.warning("[WARNING] 'X_test' argument must be non-None NumPy array")
        return None, None
    if not isinstance(maxlen,int):
        logging.warning("[WARNING]'maxlen' argument must be an integer. ")
        return None, None
    if (maxlen <= 0) or (maxlen > 500):
        logging.warning("[WARNING] 'maxlen' argument must be between 1 and 500")
        return None, None 
    
    try:
        X_train_padded = pad_sequences(X_train, maxlen = maxlen)
        X_test_padded = pad_sequences(X_test, maxlen = maxlen)
        logging.info("[INFO] Padding operation for 'X_train' and 'X_test' completed succesfully")
        return X_train_padded, X_test_padded
    except Exception as err:
        logging.error(f"[ERR] Padding operation failed: {err}")
        return None, None
    
 



#%% Create a model and compile 

def build_rnn_model(hp, 
                    input_dim:int = 10000,
                    min_value:int = 32,
                    max_value:int = 128,
                    step:int = 32,
                    maxlen:int = 100,
                    dropout_min_val:float =0.2,
                    dropout_max_val: float = 0.5,
                    dropout_step : float= 0.1):
    if hp is None:
        logging.warning("[WARNING]'hp' argument cannot be None")
        return None 
    if not isinstance(input_dim, int):
        logging.warning("[WARNING]'input_dim' argument must be an integer")
        return None 
    
    if not isinstance(min_value, int):
        logging.warning("[WARNING]'min_value' argument must be an integer")
        return None 
    
    if not isinstance(max_value, int):
        logging.warning("[WARNING]'max_value' argument must be an integer")
        return None 
    
    if not isinstance(step, int):
        logging.warning("[WARNING]'step' argument must be an integer")
        return None 
    
    if not isinstance(maxlen, int) or (maxlen <= 0 or maxlen > 500):
        logging.warning("[WARNING]'maxlen' argument must be an integer. 'maxlen' must be between 1 and 500")
        return None
    
    if not isinstance(dropout_min_val, float):
        logging.warning("[WARNING] 'dropout_min_value' argument must be a float")
        return None 
    
    if not isinstance(dropout_max_val, float):
        logging.warning("[WARNING] 'dropout_max_val' argument must be a float")
        return None 
    
    if not isinstance(dropout_step, float):
        logging.warning("[WARNING] 'dropout_step' argument must be a float")
        return None 
    
    if (min_value <= 0) or (max_value <= 0) or (min_value > max_value) or (step <= 0):
        logging.warning("[WARNING] 'min_value', 'max_value', 'step' arguments cannot be zero. Max value must be greater than zero and 'min_value' argument") 
        return None 
    
    try:
        logging.info("[INFO] RNN model is building...")
        model = Sequential()
        
        # add embedding layer => for vectorizing
        model.add(Embedding(
            input_dim = input_dim,
            output_dim = hp.Int("embedding_output", 
                                min_value = min_value,
                                max_value = max_value,
                                step = step),
            input_length = maxlen
        ))
        # add simpleRNN model
        model.add(SimpleRNN(
            units = hp.Int("rnn_units",
                           min_value = min_value,
                           max_value = max_value,
                           step = step)
        ))
        # add Dropout layer to prevent overfitting
        model.add(Dropout(
            rate = hp.Float("dropout_rate",
                            min_value = dropout_min_val,
                            max_value = dropout_max_val,
                            step = dropout_step)
        ))

        # add an output layer
        model.add(Dense(1, activation = "sigmoid")) # binary classification
        
        # compile model
        model.compile(optimizer = hp.Choice(
            "optimizer", ['adam', 'rmsprop']
        ),
             loss = "binary_crossentropy",
             metrics = ['accuracy', 'AUC'])
        logging.info("[INFO] RNN Model trained and compiled succesfully")
        return model 
    except Exception as err:
        logging.error(f"[ERR] RNN model failed: {err}")
        return None 
#%% Hyperparameter tuning and model training

def build_tuner(build_model, 
                objective: str = "val_loss",
                max_trials: int = 2,
                executions_per_trial: int = 1,
                directory: str | Path = "rnn_tuner_directory",
                project_name: str = "imdb_rnn") -> str | None:
    """ 
    RNN modeli icin RandomSearch kullanarak optimizasyon saglar.
    Arguments:
        build_model: Callable[[kt.HyperParameters], Model],  
        objective: str (default 'val_loss'), degerlendirme metrigidir
        max_trials: int (default 2), kac farkli modelin denenecegini bildirir
        executions_per_trial: int (default 1), her model icin kac egitim denemesi gerceklestirecegidir
        directory: str | Path, modelin kayıt edilecegi dizini ifade eder
        project_name: str , kaydedilecek modelin ismini ifade eder
    
    Returns:
        tuner: RandomSearch, optimize edilen tuner nesnesini doner 
    """
    
    if build_model is None:
        logging.warning("[WARNING] 'tuner_func' argument cannot be None")
        return None 
    
    if not isinstance(objective, str):
        logging.warning("[WARNING] 'objective' argument must be a string")
        return None 
    if not isinstance(max_trials, int):
        logging.warning("[WARNING] 'max_trials' argument must be an integer")
        return None 
    
    if not isinstance(executions_per_trial, int):
        logging.warning("[WARNING] 'executions_per_trial' argument must be an integer")
        return None 
    if not isinstance(directory, (str, Path)):
        logging.warning("[WARNING] 'directory' argument must be a string or Path")
        return None 
    if not isinstance(project_name, str):
        logging.warning("[WARNING] 'project_name' argument must be a string")
        return None 
    
    try:
        logging.info("[INFO] Tuner object is being created")
        tuner = RandomSearch(
            hypermodel = build_model,
            objective = objective,
            max_trials = max_trials,
            executions_per_trial = executions_per_trial,
            directory = directory,
            project_name = project_name
            
        )
        return tuner 
    except Exception as err:
        logging.error(f"[ERR] Tuner object failed: {err}")
        return None 
    

def setup_early_stopping(monitor: str = "val_loss",
                         patience : int = 3,
                         restore_best_weights : bool = True) -> EarlyStopping | None:
    
    if not isinstance (monitor, str):
        logging.warning("[WARNING] 'monitor' argument must be a string")
        return None 
    
    if not isinstance(patience, int):
        logging.warning("[WARNING] 'patience' argument must be an integer")
        return None 
    
    if not isinstance(restore_best_weights, bool):
        logging.warning("[WARNING] 'restore_best_weights' argument must be a boolean")
        return None 
    
    try:
        early_stopping = EarlyStopping(
            monitor = monitor,
            patience = patience,
            restore_best_weights = restore_best_weights
        )
        logging.info("[INFO]EarlyStopping callback completed succesfully")
        return early_stopping
    except Exception as err:
        logging.error(f"[ERR] EarlyStopping callback failed")
        return None 
    
def train_model(tuner: kt.Tuner,
                X_train_padded:np.ndarray,
                y_train: np.ndarray,
                callbacks: list| tuple,
                epochs : int = 2,
                validation_split : float = 0.2,
                # validation_data : tuple[np.ndarray, np.ndarray]
                ):
    if tuner is None or not isinstance(tuner, kt.Tuner):
        logging.warning("[WARNING] 'tuner' argument must be non-None kt.Tuner object")
        return None 
    
    if X_train_padded is None or not isinstance(X_train_padded, np.ndarray):
        logging.warning("[WARNING] 'X_train_padded' argument must be non-None NumPy array")
        return None 
    
    if y_train is None or not isinstance(y_train, np.ndarray):
        logging.warning("[WARNING] 'y_train' argument must be non-None NumPy array")
        return None 
    
    if not callbacks or not isinstance(callbacks, (list, tuple)):
        logging.warning("[WARNING] 'callbacks' must be a non-None list or tuple")
        return None 
    
    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' argument must be a positive integer")
        return None 
    
    if not isinstance(validation_split, float) or (validation_split <= 0.0):
        logging.warning("[WARNING] 'validation_split' argument must be a positive float")
        return None 
    
    try:
        if hasattr(tuner,"search"):
            logging.info("[INFO] tuner object has search attribute. Model is building ...")
            tuner.search(
                X_train_padded,
                y_train,
                epochs = epochs,
                validation_split = validation_split,
                callbacks = callbacks
            )
            return tuner 
        else:
            logging.warning("[WARNING] 'tuner' object does not have a search attribute")
            return None 
    except Exception as err:
        logging.error(f"[ERR] Model training failed: {err}")
        return None 
    
    
def find_best_model_and_evaluate():
    pass 

def visualize_roc_auc():
    pass 

def show_classification_report():
    pass 
#%% Evaluate model