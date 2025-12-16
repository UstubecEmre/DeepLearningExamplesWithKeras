""" Fashion MNIST veri seti kullanilarak oto-kodlayicilar (Autoencoders) mimarisi
insa edilecektir"""

#%% import requiered libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam 

from skimage.metrics import structural_similarity as ssim 

import warnings
warnings.filterwarnings("ignore")

import logging 


#%% 1. Load dataset
def load_fashion_mnist()-> tuple[np.ndarray, np.ndarray]:
    
    """ Fashion MNIST veri setini yukler ve etiketleri (y) ihmal ederek yalnizca
    goruntu ozelliklerini (X) egitim ve test olarak dondurur 
    
    Returns:
        X_train (np.ndarray): 
            Egitim goruntulerinin  oznitelik dizisini doner. (60000, 28, 28) boyuta sahiptir
        
        X_test: (np.ndarray):
            Test goruntulerinin dizisini doner. (10000, 28, 28)
    """
    try:
        (X_train, _), (X_test, _) = fashion_mnist.load_data()
        logging.info("[INFO] The Fashion MNIST Dataset loaded successfully")
        return X_train, X_test 
    except Exception as err:
        logging.error(f"[ERR] The Fashion MNIST Dataset could not be loaded: {err}")
        return None, None 

def preprocess_feautures(X_train:np.ndarray,
                         X_test: np.ndarray,
                         plot:bool = False) -> tuple[np.ndarray, np.ndarray]:
    
    """ 
    Veri setinde yer alan oznitelik dizisini normallestirir (0-1 arasina)
    ve tek boyutlu hale getirir (28,28) => (784)
    Arguments:
        X_train: (np.ndarray)
            Veri on islemeden gecirilecek egitim oznitelik dizisi
        
        X_test: (np.ndarray):
            Veri on islemeden gecirilecek test oznitelik dizisi
        
        plot: (bool)
            Resim gorsellestirir
    Returns:
        X_train_processed: (np.ndarray)
            Veri on islemden gecmis egitim oznitelik dizisi
            
        X_test_processed: (np.ndarray)
            Veri on islemeden gecmis test onnitelik dizisi 
        
        
    """
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None")
        return None, None 
    
    if X_test is None:
        logging.warning("[WARNING] 'X_test' cannot be None")
        return None, None 
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' must be a boolean")
        return None, None 
    
    try:
        X_train = X_train.astype("float32") / 255.0
        X_test = X_test.astype("float32") / 255.0
        
        
        # Gorsellestirme istersen:
        if plot: 
            plt.figure()
            for idx in range(4):
                plt.subplot(1, 4, idx+1)
                plt.imshow(X_train[idx], colormap = "gray")
                plt.axis("off")
                plt.show()
                plt.close()
        
        #Veriyi duzlestir
        X_train_processed = X_train.reshape(len(X_train), np.prod(X_train.shape[1:]))
        X_test_processed = X_test.reshape(len(X_test), np.prod(X_train.shape[1:]))
        logging.info("[INFO] Preprocessing completed successfully")
        return X_train_processed, X_test_processed

    except Exception as err:
        logging.error(f"[ERR] Proprocessing failed: {err}")
        return None, None



