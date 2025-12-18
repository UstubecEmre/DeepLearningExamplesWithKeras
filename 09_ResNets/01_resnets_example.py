"""Fashion MNIST veri seti kullanilarak ResNet sinifi tanimlanacaktir.
ResNet sinifi kullanilarak model egitimi, derlenmesi ve degerledirilmesi saglanacaktir.
"""

#%% import required libraries

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf 
from tensorflow.keras.datasets import fashion_mnist 
from tensorflow.keras.layers import Conv2D, BatchNormalization, Activation, Add, Flatten, Dense, Input 
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras.utils import to_categorical 

from keras_tuner import HyperModel, RandomSearch
from pathlib import Path 
import os 
import logging 
import warnings
warnings.filterwarnings("ignore")


#%% 1.Load MNIST Dataset

def load_fashion_mnist_dataset()-> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Fashion MNIST veri setini yukler
    
    Arguments:
        Herhangi bir arguman almamaktadir
    
    Returns:
        tuple (train_images, train_labels, test_images, test_labels):
            * train_images (np.ndarray): Egitim veri seti oznitelikleri dizisi
            * train_labels (np.ndarray): Egitim veri seti etiketleri dizisi
            * test_images (np.ndarray): Test veri seti oznitelik dizisi
            * test_labels (np.ndarray): Test veri seti etiketleri dizisi
    """
    try:
        (train_images, train_labels), (test_images, test_labels) = fashion_mnist.load_data()
        logging.info("[INFO] Fashion MNIST dataset loaded successfully")
        return train_images, train_labels, test_images, test_labels
    
    except Exception as err:
        logging.error(f"[ERR] Fashion MNIST dataset could not be loaded: {err}")
        return None, None, None, None
    

def preprocess_features(train_images: np.ndarray,
                        test_images: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ 
    Egitim ve test ozniteliklerini normalize eder
    
    Arguments:
        train_images (np.ndarray): Normalize edilecek egitim seti oznitelikleri
        test_images (np.ndarray). Normalzie edilecek test seti oznlitelikleri
    
    Returns:
        processed_train_images (np.ndarray): Normalize edilmis egitim seti oznitelikleri
        processed_test_images (np.ndarray): Normalize edilmis test seti oznitelikleri
    """
    
    if train_images is None or not isinstance(train_images, np.ndarray):
        logging.warning("[WARNING] 'train_images' must be non-None NumPy array")
        return None, None
    
    if test_images is None or not isinstance(test_images, np.ndarray):
        logging.warning("[WARNING] 'test_images' must be non-None NumPy array")
        return None, None
    
    try:
        processed_train_images = train_images.reshape(-1, 28, 28, 1).astype("float32") / 255.0
        processed_test_images = test_images.reshape(-1, 28, 28, 1).astype("float32") /255.0
        
        logging.info("[INFO] Feature preprocessing completed successfully")
        return processed_train_images, processed_test_images
    except Exception as err:
        logging.error(f"[ERR] Feature preprocessing failed: {err}")
        return None, None 

def encode_targets(train_labels: np.ndarray,
                   test_labels: np.ndarray,
                   num_classes: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """  
    Egitim ve test setlerindeki hedef degiskenleri sayisal hale getirir (to_categorical ile one hot encoding gerceklestirir)
    
    Arguments:
        train_labels (np.ndarray): Egitim veri setinde encode edilecek hedef degisken dizisi
        test_labels (np.ndarray): Test veri setinde encode edilecek hedef degisken dizisi
        num_classes (int): Encode edilecek sinif sayisi 
        
    Returns:
        encoded_train_labels (np.ndarray): One-hot encoding uygulanmis egitim seti hedef degiskenleri
        encoded_test_labels (np.ndarray): One-hot encoding uygulanmis test seti hedef degiskenleri

    """
    if train_labels is None or not isinstance(train_labels, np.ndarray):
        logging.warning("[WARNING] 'train_labels' must be non-None NumPy array")
        return None, None
    
    if test_labels is None or not isinstance(test_labels, np.ndarray):
        logging.warning("[WARNING] 'test_images' must be non-None NumPy array")
        return None, None
    
    if not isinstance(num_classes, int) or (0 >= num_classes):
        logging.warning("[WARNING] 'class_num' argument must be a positive integer")
        return None, None 
    
    try:
        encoded_train_labels = to_categorical(train_labels, class_num)
        encoded_test_labels = to_categorical(test_labels, class_num)
        
        logging.info(f"[INFO] Target encoding process completed successfully for {num_classes}")
        return encoded_train_labels, encoded_test_labels
    except Exception as err:
        logging.error(f"[ERR] Target encoding failed: {err}")
        return None, None 
    
    
def residual_block(x,
                   filters: int = 64,
                   kernel_size : int = 3,
                   strides:int= 1):
    """ 
    Residual blok olusturmaktadir.
    
    Arguments:
        x: Giris tensoru
        filters (int): Konvolusyon katmaninda kullanilacak olan filtre sayisi
        kernel_size (int): Filtrelerin cekirdek boyutu
        strides (int): Ilk Konvolusyon katmaninda adim kaydirma miktari
        
    Retuns:
        x (tf.Tensor): Residual blok (Girdi ve ana yolun toplandigi aktivasyon cikisi.)
    
    """
    
    if x is None:
        logging.warning("[WARNING] 'x' cannot be None")
        return None 
    
    if not isinstance(filters, int) or (filters <= 0):
        logging.warning("[WARNING] 'filters' must be a positive integer")
        return None 
    
    if not isinstance(kernel_size, int) or (kernel_size <= 0):
        logging.warning("[WARNING] 'kernel_size' must be a positive integer")
        return None 
    
    if not isinstance(strides, int) or (strides <= 0):
        logging.warning("[WARNING] 'strides' must be a positive integer")
        return None 
    
    try:
        shortcut = x
        # add first Conv2D Layer => BatchNormalization Layer => Activation Layer
        x = Conv2D(filters, kernel_size = kernel_size, strides = strides , padding = 'same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        
        
        # apply same operation
        x = Conv2D(filters, kernel_size = kernel_size, strides = 1, padding = 'same')(x)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)  
    
        # Girdi verisi ile filtre sayisi esit mi?
        if strides > 1 or shortcut.shape[-1] != filters:
            # giris verisinin boyutunu esitlemek icin
            shortcut = Conv2D(filters, kernel_size = 1, strides = strides, padding = 'same')(shortcut)
            shortcut = BatchNormalization()(shortcut)
        
        x = Add()([x, shortcut])
        x = Activation("relu")(x)
        logging.info(f"[INFO] Residual block created succesfully. Filters: {filters}, Strides: {strides}")
        return x
    except Exception as err:
        logging.error(f"[ERR] Residual block could not be created: {err}")
        return None 



