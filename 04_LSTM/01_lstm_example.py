"""Long-Short Term Memory (Uzun-Kisa Sureli Bellek)

Veri Seti: 20 Newsgroups

Problem: Metin Siniflandirma 

"""
#%% import required libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns 

from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report

from tensorflow.keras.losses import SparseCategoricalCrossentropy
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dropout, Dense 
from tensorflow.keras.callbacks import EarlyStopping

import logging 
import warnings 
warnings.filterwarnings('ignore')



#%% load dataset
def load_dataset():
    """
    News20 veri setini yukler
    """
    try:
        logging.info("[INFO] 20 Newsgroups dataset loaded successfully")
        newsgroup20 = fetch_20newsgroups(subset= 'all')
        return newsgroup20
    except Exception as err:
        logging.error(f"[ERR] Dataset could not be loaded: {err}")
        return None 

def split_X_and_y(dataset):
    if not hasattr(dataset, 'data'):
        logging.warning("[WARNING] The dataset loaded from slearn should have a 'data' attribute")
        return None, None
    if not hasattr(dataset, 'target'):
        logging.warning("[WARNING] The dataset loaded from slearn should have a 'target' attribute ")
        return None , None
    
    try:
        logging.info("[INFO] The dataset split into X and y")
        X = dataset.data  #list
        y = dataset.target # np.ndarray
        return X, y
    except Exception as err:
        logging.error(f"[ERR] The dataset could not be splitted: {err}")
        return None, None 

#%% apply preprocessing operations 

def preprocessed_features(X, num_words: int = 10000, maxlen:int = 100):
    """  
    Veri setinin ozniteliklerinde (X), veri on isleme gerceklestirir. 
    (Metinleri tokenizer etmek, sayisala donusturme ve boyutlarini sabitleme)
    
    
    """
    if X is None:
        logging.warning("[WARNING] 'X' argument cannot be None")
        return None
    if not isinstance(num_words, int) or (num_words <= 0):
        logging.warning("[WARNING] 'num_words' argument must be a positive integer")
        return None 
    
    if not isinstance(maxlen, int) or (maxlen <= 0):
        logging.warning("[WARNING] 'maxlen' argument must be a positive integer")
        return None 
    
    
    if not hasattr(Tokenizer(num_words=1), 'texts_to_sequences'):
        logging.error("[ERR] Keras Tokenizer API is missing 'texts_to_sequences'. Check library version.")
        return None
    
    try:
        # logging.info()
        tokenizer = Tokenizer(num_words = num_words)
        tokenizer.fit_on_texts(X) 
        
        X_sequences = tokenizer.texts_to_sequences(X)
        X_padded = pad_sequences(X_sequences, maxlen = maxlen)
        return X_padded
    except Exception as err:
        logging.error(f"[ERR] Preprocessing failed: {err}")
        return None 
    

def encode_targets(y):
    if y is None:
        logging.warning("[WARNING] 'y' argument cannot be None")
    
    try:
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        logging.info("[INFO] Label encoding completed successfully")
        return y_encoded
    except Exception as err:
        logging.error(f"[ERR] Label encoding failed")
        return None 

def train_and_test_split(X_padded, y_encoded, test_size : float = 0.2, random_state:int = 42):
    if X_padded is None:
        logging.warning("[WARNING] 'X_padded' argument cannot be None")
        return None, None, None, None 
    
    if y_encoded is None:
        logging.warning("[WARNING] 'y_encoded' argument cannot be None")
        return None, None, None, None 
    
    if not isinstance(test_size, float) or (test_size <= 0):
        logging.warning("[WARNING] 'test_size' must be a positive float")
        return None, None, None, None 
    
    if not isinstance(random_state, int) or (random_state < 0):
        logging.warning("[WARNING] 'random_state' must be a positive integer")
        return None, None, None, None 
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(X_padded, y_encoded, random_state= random_state, test_size= test_size)
        return X_train, X_test, y_train, y_test
    except Exception as err:
        logging.error(f"[ERR] Train and test split failed: {err}")
        return None, None, None, None
    
    




#%% train and compile model

def build_lstm_model(input_dim: int = 10000, 
                     output_dim: int = 64,
                     input_length: int = 100,
                     units: int = 64,
                     return_sequences: bool = False,
                     dropout_rate: float = 0.5,
                     output_units: int = 20):
    
    """ 
    LSTM modeli olusturur.
    
    Arguments:
        input_dim: int, Metindeki toplam benzersiz kelime sayisi
         
        output_dim: int, Kelime vektorlerinin boyutu
        
        input_length: int, Her giris metninin uzunlugu
        
        units: int, Modelde yer alacak noron sayisi
        
        return_sequences: bool, Model egitimindeki hangi adimlarin kaydedilecegi 
        
        dropout_rate: Dropout katmaninda rastgele sonumlenecek olan noron orani
        
        output_units: Cikti katmaninda yer alacak noron sayisi

        Returns:
            model: , LSTM modeli doner
    
    """
    if not isinstance(input_dim, int) or (input_dim <=0):
        logging.warning("[WARNING] 'input_dim' argument must be a positive integer")
        return None 
    
    if not isinstance(input_length, int) or (input_length <=0):
        logging.warning("[WARNING] 'input_length' argument must be a positive integer")
        return None 
    
    if not isinstance(output_dim, int) or (output_dim <=0):
        logging.warning("[WARNING] 'output_dim' argument must be a positive integer")
        return None 
    
    if not isinstance(units, int) or (units <=0):
        logging.warning("[WARNING] 'units' argument must be a positive integer")
        return None 

    if not isinstance(return_sequences, bool):
        logging.warning("[WARNING] 'return_sequences' argument must be a boolean")
        return None
        
    if not isinstance(dropout_rate, float) or (dropout_rate < 0 or dropout_rate >= 1):
        logging.warning("[WARNING] 'dropout_rate' must be a float.(between 0 and 1)")
        return None
    
    if not isinstance(output_units, int) or (output_units <=0):
        logging.warning("[WARNING] 'units' argument must be a positive integer")
        return None 
    
    if output_units != 20:
        logging.warning(f"[WARNING] The 20 Newsgroups dataset has 20 classes. Output layer units should ideally be 20, but currently set to {output_units}.")
    try:
        # add SequentialModel
        model = Sequential()
        
        # add Embedding layer
        model.add(Embedding(
            input_dim = input_dim,
            output_dim = output_dim,
            input_length = input_length
        ))
        
        # add LSTM layer
        model.add(LSTM(
            units = units,
            return_sequences = return_sequences
            # kernel_regularizer=l2(0.001)
        ))
        
        # add Dropout layer
        model.add(Dropout(dropout_rate))
        
        # add Output layer
        model.add(Dense(units = output_units, activation = "softmax"))
        
        # compile model
        model.compile(
            optimizer = "adam",
            loss =SparseCategoricalCrossentropy(), #old version, deprecated "sparse_categorical_crossentropy",
            metrics = ["accuracy"] # , f1_score]
        )
        logging.info("[INFO] LSTM model builded successfully")
        return model 
    except Exception as err:
        logging.error(f"[ERR] LSTM model failed: {err}")
        return None 

#%% evaluate model and visualize model metrics

def make_predict(model,
                 X_test):
    """ 
    LSTM modeli icin tahmin gerceklestirir.
    
    Arguments:
        model: Tahmin gerceklestirecek model
        
        X_test: Tahminde kullanilacak olan girdi verisi
        
    Returns:
        y_pred: 0 - 1 arasinda olacak cikti degeri
    """
    if model is None:
        logging.warning("[WARNING] 'model' argument cannot be None")
        return None, None
    
    if X_test is None:
        logging.warning("[WARNING] 'X_test' argument cannot be None")
        return None, None
    
    try:
        if hasattr(model, "predict"):
            y_pred_proba = model.predict(X_test)
            
            y_pred_classes = np.argmax(y_pred_proba, axis = 1)
            
            return y_pred_proba, y_pred_classes
        else:
            logging.warning("[WARNING] 'model' does not have a 'predict' attribute")
            return None , None
         
    except Exception as err:
        logging.error(f"[ERR] Prediction failed: {err}")
        return None, None 



from tensorflow.keras import backend as K
def f1_score(y_true, y_pred):
    if y_true is None:
        logging.warning("[WARNING] 'y_true' cannot be None")
        return None 
    
    if y_pred is None:
        logging.warning("[WARNING] 'y_pred' cannot be None")
        return None 
    
    try:
        y_pred = K.cast(y_pred) # tahminleri 0 - 1 arasina yuvarla
        tp = K.sum(K.cast(y_true * y_pred, "float"), axis = 0) # true positive
        fp = K.sum(K.cast((1-y_true) * y_pred, "float"), axis = 0)
        fn = K.sum(K.cast((y_true) * (1 - y_pred), "float"), axis = 0)
        precision = (tp) / (tp + fp + K.epsilon())
        recall = (tp) / (tp + fn + K.epsilon())
        
        f1_score = (2 * precision * recall) / (precision + recall + K.epsilon())
        return f1_score 
    except Exception as err:
        logging.error(f"[ERR] F1 Score could not be calculated")
        return None 

def setup_early_stopping(monitor: str = "val_accuracy",
                         patience: int = 3,
                         restore_best_weights: bool = True):
    
    if not isinstance(monitor, str):
        logging.warning("[WARNING] 'monitor' argument must be a string (like 'val_loss', 'val_accuracy')")
        return None 
    
    if not isinstance(patience, int) or (patience <= 0):
        logging.warning("[WARNING] 'patience' argument must be a positive integer")
        return None 
    
    if not isinstance(restore_best_weights, bool):
        logging.warning("[WARNING] 'restore_best_weights' must be a boolean")
        return None 
    
    try:
        early_stopping = EarlyStopping(
            monitor = monitor,
            patience = patience, 
            restore_best_weights = restore_best_weights
        )
        return early_stopping
    except Exception as err:
        logging.error(f"[ERR] EarlyStopping callbacks failed: {err}")
        return None 
    
def train_lstm_model(model,
                     X_train, 
                     y_train,
                     epochs: int = 5,
                     batch_size : int = 32,
                     validation_split : float = 0.1,
                     callbacks: list | tuple =[]) : # ["accuracy"]):
    
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None")
        return None
    
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None")
        return None 
    
    if y_train is None:
        logging.warning("[WARNING] 'y_train' cannot be None")
        return None 
    
    if not isinstance(epochs, int) or (epochs <=0):
        logging.warning("[WARNING] 'epochs' argument must be a positive integer")
        return None 
    
    if not isinstance(batch_size, int) or (batch_size <=0):
        logging.warning("[WARNING] 'batch_size' argument must be a positive integer")
        return None 
    
    if not isinstance(validation_split, float) or (validation_split <= 0.0):
        logging.warning("[WARNING] 'validation_split' must be a float")
        return None 
    
    if not isinstance(callbacks, (list, tuple)):
        logging.warning("[WARNING] 'callbacks' argument must be non-None list or tuple")
        return None
    
    try:
        logging.info("[INFO] Model is training...")
        if hasattr(model, "fit"):
            history = model.fit(X_train,
                                y_train, 
                                epochs = epochs,
                                batch_size = batch_size,
                                validation_split = validation_split,
                                callbacks = callbacks)
            return history
        else:
            logging.warning("[WARNING] 'model' does not have a 'fit' attribute")
            return None 
    except Exception as err:
        logging.error(f"[ERR] Model training failed : {err}")


def evaluate_model(model,
                   X_test,
                   y_test):
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None")
        return None, None
    
    if X_test is None:
        logging.warning("[WARNING] 'X_test' cannot be None")
        return None, None 
    
    if y_test is None:
        logging.warning("[WARNING] 'y_test' cannot be None")
        return None, None
    
    try:
        if hasattr(model, "evaluate"):
            loss, accuracy = model.evaluate(X_test, y_test)
            return loss, accuracy 
        else:
            logging.warning("[WARNING] 'model' argument does not have a 'evaluate' attribute")
            return None, None
    except Exception as err:
        logging.error(f"[ERR] Model evaluation failed: {err}")
        return None, None 

def report_classification(y_true,

                          y_pred):

    if y_true is None:

        logging.warning("[WARNING] 'y_true' argument cannot be None")

        return None 

    

    if y_pred is None:

        logging.warning("[WARNING] 'y_pred' argument cannot be None")

        return None 



    try:

        clf_report = classification_report(y_true, y_pred)

        logging.info(f"[INFO] Classification Report:\n{clf_report}")

        return clf_report 

    except Exception as err:

        logging.error(f"[ERR] Classification report failed: {err}")

        return None



def visualize_model_metrics(history,
                            plot: bool = False):
    if history is None:
        logging.warning("[WARNING] 'history' argument cannot be None")
        return 
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' argumet must be a boolean")
        return 
    
    try:
        if plot:
            sns.set_theme(style="darkgrid") # whitegrid
            # plot Loss values
            plt.figure(figsize = (12, 8))
            plt.subplot(1, 2, 1)
            plt.plot(history.history['loss'], label  ="Traning Loss", color = "red", lw = 2, marker = "o")
            plt.plot(history.history['val_loss'], label = "Validation Loss", color = "skyblue", lw = 2, marker = "s")
            plt.title("Training and Validation Loss")
            plt.xlabel("Epochs")
            plt.ylabel("Loss")
            plt.legend()
            plt.grid(True)
            
            # plot Accuracy values
            
            plt.subplot(1, 2, 2)
            plt.plot(history.history['accuracy'], label = "Training Accuracy", lw = 2, color = "green", marker ="o")
            plt.plot(history.history['val_accuracy'], label = "Validation Accuracy", color = "darkorange", marker = "s", lw = 2)
            plt.title("Training and Validation Accuracy")
            plt.xlabel("Epochs")
            plt.ylabel("Accuracy")
            plt.legend()
            plt.grid(True)
            plt.show()
            plt.close()  
        else:
            logging.warning("[WARNING] If you want to visualize model metrics, you should change 'plot' argument to True")
            return 
    except Exception as err:
        logging.error(f"[ERR] Visualization failed: {err}") 
        


def run_full_lstm_pipeline():
    # 1. Load dataset
    news20 = load_dataset()
    
    if news20 is None:
        logging.warning("[WARNING] Dataset could not be loaded. Pipeline failed!")
        return False 

    # 2. Split X and y
    X, y = split_X_and_y(dataset = news20)
    
    if X is None:
        logging.warning("[WARNING] Splitting into X and y failed. Pipeline failed!")
        return None 

    # 3. preprocessed features
    X_padded = preprocessed_features(X = X)
    y_encoded = encode_targets(y = y)

    if X_padded is None or y_encoded is None:
        logging.warning("[WARNING] 'X_padded' or 'y_encoded' cannot be None. Pipeline failed!")
        return None 
    
    # 4. train test split
    X_train, X_test, y_train, y_test = train_and_test_split(X_padded= X_padded,
                                                            y_encoded= y_encoded)

    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None. Pipeline failed!")
        return None 

    
    # 5. build LSTM model
    model = build_lstm_model()
    if model is None:
        logging.warning("[WARNING] model cannot be None. Pipeline failed!")
        return None 

    # 6. Define earlystopping callback
    
    early_stopping = setup_early_stopping()
    callbacks_list = [early_stopping]

    # 7. define history object
    history = train_lstm_model(model = model,
                               X_train= X_train,
                               y_train = y_train,
                               callbacks= callbacks_list)
    
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None. Pipeline failed!")
        return None 

    # 8. Make a prediction
    y_pred_proba, y_pred_classes = make_predict(model = model,
                                                X_test= X_test)

    if y_pred_proba is None:
        logging.warning("[WARNING] 'y_pred' cannot be None. Pipeline failed!")
        return None 
    
    # 9. Evaluate model (classification_report, loss, accuracy metrics, history.history)
    clf_report = report_classification(y_true= y_test,
                                       y_pred = y_pred_classes)
    # print("Classification Report:\n",clf_report)
    loss, accuracy = evaluate_model(model = model,
                                    X_test= X_test,
                                    y_test = y_test)
    # print(f"Loss: {loss:.3f}\nAccuracy: {accuracy:.3f}"")
    # Visualize model metrics    
    visualize_model_metrics(history= history,
                            plot = True)
       
    
if __name__ == "__main__":
    run_full_lstm_pipeline()
    