"""
CIFAR-10 Veri setinde CNN mimarisi uygulayarak modelimizi olusturalim. 

"""
#%% import libraries
import numpy as np 
import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 

from tensorflow.keras.datasets import cifar10
from tensorflow.keras.utils import to_categorical 
from tensorflow.keras.models import Sequential # sirali model fully connected layer
from tensorflow.keras.layers import Conv2D, MaxPooling2D # Feature extaction
from tensorflow.keras.layers import Flatten, Dense, Dropout # classification
from tensorflow.keras.optimizers import RMSprop
from tensorflow.keras.preprocessing.image import ImageDataGenerator # data augmentation

from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore") 
import logging 

#%% load dataset

def load_cifar10() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """ 
    Keras/Tensorflow kütüphanesinde yer alan cifar10 veri setini yükler
    
    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] : X_train, y_train, X_test, y_test olmak üzere
        dört adet numpy dizisi döndürür. Hata ile karşılaşılırsa da 4 adet None döndürür
    
    """
    try:
        (X_train, y_train), (X_test, y_test) = cifar10.load_data()
        logging.info("Dataset loaded successfully")
        return X_train, y_train, X_test, y_test 
    except Exception as err:
        logging.error(f"[ERR] Dataset could not be loaded: {err}")
        return None, None, None, None 


def normalize_dataset(X_train:np.ndarray, y_train: np.ndarray, X_test:np.ndarray, y_test:np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tip korumali olacak sekilde veri setindeki 3 kanal renkli verileri normalize eder """
    if X_train is None or not isinstance(X_train, np.ndarray):
        logging.warning("'X_train' must be a non-None numpy array")
        return None, None, None, None 
    
    
    if X_test is None or not isinstance(X_test, np.ndarray):
        logging.warning("'X_test' must be a non-None numpy array")
        return None, None, None, None
    
    if y_train is None or not isinstance(y_train, np.ndarray):
        logging.warning("'y_train' must be a non-None numpy array")
        return None, None, None, None 
    
    if y_test is None or not isinstance(y_test, np.ndarray):
        logging.warning("'y_test' must be a non-None numpy array")
        return None, None, None, None
    try:
        # Goruntuyu 0-1 arasinda olmasini sagla yani normalize et
        logging.info("Images in the dataset are normalized")
        X_train_norm = X_train.astype("float32") / 255
        X_test_norm = X_test.astype("float32") / 255
        
        # one hot encoding
        logging.info("Labels are converted to One-Hot Encoding")
        # 10 sinifli oldugu icin cikisi num_classes = 10 
        y_train_cat = to_categorical(y_train, 10) 
        y_test_cat = to_categorical(y_test, 10)
        return X_train_norm, X_test_norm, y_train_cat, y_test_cat 
    except Exception as err:
        # logging.error(f"[ERR] 'X_train' and 'y_train' could not be normalized. 'y_train' and 'y_test' could not be encoded : {err}")
        logging.error(f"[ERR] Normalization/Encoding Failed: {err}")
        return None, None, None, None 

#%% preprocessing => Normalization, one-hot encoding, data augmentation




#%% Create, compile and train model




#%% test model and evaluate performance