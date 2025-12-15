""" 
MNIST veri seti üzerinde GANs (Generative Adversarial Networks - Cekismeli Sinir Aglari)
mimarisini insa edecegiz.
"""

#%% 1. import required libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LeakyReLU # Olu noron sorununun onune gecer, ReLU gibi negatifleri goz ardi etmez
from tensorflow.keras.layers import Dense, Flatten, Conv2D, Conv2DTranspose, BatchNormalization
from tensorflow.keras.optimizers import Adam

from tqdm import tqdm # for dongusune ilerleme sayaci ekleme
import warnings 
warnings.filterwarnings("ignore")

import logging 

#%% 2. Load dataset from sklearn
def load_mnist() -> np.ndarray:
    """ 
    MNIST veri setini yukler
    
    Arguments:
        Herhangi bir girdi degeri almaz.
    
    Returns:
        X_train: np.ndarray, Egitim icin kullanilacak olan veri setini dondurur
    """
    try:
        (X_train, _), (_, _) = mnist.load_data() # (X_train, y_train), (X_test, y_test)
        logging.info("[INFO] MNIST dataset loaded succesfully")
        return X_train 
    except Exception as err:
        logging.error(f"[ERR] MNIST dataset could not be loaded: {err}")
        return None         

#%% 3. Preprocessing

def preprocess_data(X_train: np.ndarray):
    """ 
    Veri setinde yer alan gorselleri normalize eder [-1, 1] . 
    Keras icin gerekli olan girdi formatina uygun hale getirir
    
    Arguments:
        X_train: np.ndarray, Onislemden gecirilecek olan girdi icin gerekli olan NumPy arrayi
    
    Returns:
        X_train_preprocessed: np.ndarray, Normalize edilmis, uygun giris formatina getirilmis NumPy arrayi
    """
    
    if X_train is None or not isinstance(X_train, np.ndarray):
        logging.warning("[WARNING] 'X_train' argument must be non-None NumPy array")
        return None 
    
    try:
        #apply normalization [-1, 1] arasina donusturur
        X_train = (X_train.astype(np.float32) - 127.5) / 127.5 
        
        # adjust the dimensions Kanal boyutu ekler => (28, 28) -> (28, 28, 1)
        X_train_preprocessed = np.expand_dims(X_train, -1)
        logging.info("[INFO] Data normalized to [-1, 1] and dimension adjusted")
        return X_train_preprocessed
    except Exception as err:
        logging.error(f"[ERR] Preprocessing operations failed: {err}")
        return None 
    
