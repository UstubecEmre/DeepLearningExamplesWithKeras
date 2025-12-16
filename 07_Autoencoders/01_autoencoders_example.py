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


import tensorflow as tf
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



def build_encoder_and_decoder(X_train_processed: np.ndarray,
                  input_dim: int|tuple,
                  encoding_dim: int = 64  
                  ) -> tuple[tf.Tensor, tf.Tensor] | tuple[None, None]:
    """ 
    Autoencoders icin gerekli olan encoder nesnesini uretir.
    
    Arguments:
    
    input_dim: (int | tuple):
        Ilk katmanin boyutu
    
    encoding_dim: (int)
        Verilerin indirgenecegi temsil boyutu (latent boyutu)
        
    Returns:
        encoded_output: (tf.Tensor)
            Autoencoder mimarisi icin gerekli olan encoder (kodlayici) nesnesinin son katmani (Latent tensoru)
    
        decoded_output: (tf.Tensor)
            Autoencoder mimarisi icin gerekli olan decoder (kod cozucu) nesnesinin son katmani (Yeniden yapilandirilmis goruntu tensoru)
    """
    #if X_train_processed is None or not isinstance(X_train_processed, np.ndarray):
        #logging.warning("[WARNING] 'X_train_processed' must be non-None NumPy array")
        #return None 
    
    if not isinstance(input_dim, (int, tuple)):
        logging.warning("[WARNING] 'input_dim' must be a tuple or integer")
        return None 
    
    if not isinstance(encoding_dim, int) or (encoding_dim <= 0) or (encoding_dim >= input_dim):
        logging.warning("[WARNING] 'encoding_dim' must be a positive integer and smaller than 'input_dim'")
        return None 
    
    try:
        #Build Encoder block
        input_image = Input(shape = (input_dim, ), name = 'image_input') # girdi boyutu
        encoded = Dense(256, activation ='relu')(input_image) # ilk gizli katman, 256 noron icerir
        encoded = Dense(128, activation = 'relu')(encoded) # ikinci gizli katman, 128 noron icerir
        encoded_output = Dense(encoding_dim, activation = 'relu', name='latent_output')(encoded) # 64 boyuta indirger latent katmani gibi
        
        
        # Build decoder block
        decoded = Dense(128, activation = 'relu')(encoded_output)
        decoded = Dense(256, activation ='relu')(decoded)
        decoded_output = Dense(input_dim, activation = 'sigmoid', name='reconstruction_output')(decoded)

        
        logging.info("[INFO] Encoder and Decoder object built succesfully")
        return encoded_output, decoded_output  
    except Exception as err:
        logging.warning(f"[ERR] Encoder object could not be built: {err}")
        return None, None 

"""
def build_decoder(encoder: Model,
                  input_dim: (int | tuple)) -> Model | None:
    '''
    Autoencoder mimarisi icin gerekli olan decoder modelini olusturur.
     
    Arguments:
    
        input_dim: (int | tuple):
            Daha dusuk pikselle temsil edilen resmin (encode edilen) orijinal resme donusturulmesi icin gerekli boyut bilgisi
            
        encoder: (Model)
            Decoder nesnesini uretmek icin gerekli olan encoder modeli

    Returns:
        decoder: (Model)
            Autoencoder icin gerekli olan decoder modeli

    ''' 
    if encoder is None or not isinstance(encoder, Model):
        logging.warning("[WARNING] 'encoder' must be a non-None model")
        return None 
    
    if not isinstance(input_dim, (int, tuple)):
        logging.warning("[WARNING] 'input_dim' must be a tuple or integer")
        return None 
    
    try:
        decoder = Dense(128, activation = 'relu')(encoder)
        decoder = Dense(256, activation ='relu')(decoder)
        decoder = Dense(input_dim, activation = 'sigmoid')

        logging.info("[INFO] Decoder object built successfully")
        return decoder 
    except Exception as err:
        logging.error(f"[ERR] Decoder object could not be built: {err}")
        return None 
""" 

def built_autoencoder(input_image: tf.Tensor,
                      decoded_output: tf.Tensor) -> Model | None:
    
    """ 
    Autoencoder nesnesi uretir
    
    Arguments:
        input_image: (tf.Tensor) 
            Girdi tensoru 
        
        decoded_output: (tf.Tensor)
            Decoder (kod cozucu) bileseninin son katmani
        
        Returns:
            autoencoder: (Model)
                Autoencoder objesi 
    """
    
    if input_image is None or not isinstance(input_image, tf.Tensor):
        logging.warning("[WARNING] 'input_image' must be non-None Keras tensor")
        return None 
    
    if decoded_output is None or not isinstance(decoded_output, tf.Tensor):
        logging.warning("[WARNING] 'decoded_output' must be non-None Keras tensor")
        return None 
    
    try:
        autoencoder = Model(input_image, decoded_output)
        
        # compile autoencoder
        autoencoder.compile(
            optimizer = Adam(),
            loss= 'mse' # binary_crossentropy
        )
        
        logging.info("[INFO] Autoencoder object built and compiled successfully")
        return autoencoder
    except Exception as err:
        logging.err(f"[ERR] Autoencoder object could not be built or compiled")
        return None