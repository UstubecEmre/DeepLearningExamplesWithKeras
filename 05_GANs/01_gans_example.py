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
from tensorflow.keras.layers import Dense, Flatten, Reshape, Conv2D, Conv2DTranspose, BatchNormalization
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
    
    
#%%  4. Create Discriminator and Generator
def build_discriminator(
                    alpha:float = 0.2,
                    kernel_size: int = 3,
                    strides: int = 2,
                    padding:str = "same",
                    input_shape: tuple = (28, 28, 1)):
    
    if not isinstance(input_shape, tuple):
        logging.warning("[WARNING] 'input_shape' must be a tuple")
        return None 
     
    
    if not isinstance(alpha, float) or (alpha <=0):
        logging.warning("[WARNING] 'alpha' must be a positive float")
        return None
    
    if not isinstance(kernel_size, int) or (kernel_size <=0):
        logging.warning("[WARNING] 'kernel_size' must be a positive integer")
        return None 
    
    if not isinstance(strides) or (strides <=0):
        logging.warning("[WARNING] 'strides' must be a positive integer")
        return None 
    
    if not isinstance(padding, str):
        logging.warning("[WARNING] 'padding' argument must be a string. ('max', 'same')")
        return None 
    try:
        model = Sequential()
    #Conv2D
        model.add(Conv2D(64, kernel_size = kernel_size, strides = strides, padding = 'same', input_shape = input_shape))
    # add LeakyReLU
        model.add(LeakyReLU(alpha = alpha))
    # Conv2D
        model.add(Conv2D(64, kernel_size = kernel_size, strides = strides, padding = padding))
 
    # add LeakyReLU
        model.add(LeakyReLU(alpha = alpha))    
    # Flatten
        model.add(Flatten())
        
    # Output layer
        model.add(Dense(1, activation = "sigmoid"))# output layer
    # compile
        model.compile(
            loss = "binary_crossentropy",
            optimizer = Adam(0.0002, 0.5), # learning_rate , beta
            metrics = ["accuracy"]
            
        )
        logging.info("[INFO] Discriminator built successfully")
        return model 
    except Exception as err:
        logging.error("[ERR] Discriminator failed")
        return None
    
    
def build_generator(input_dim:int = 100,
                    alpha:float = 0.2,
                    kernel_size: int = 3,
                    strides: int = 2,
                    padding:str = "same",
                    reshape : tuple = (7, 7, 128)):
    
    if not isinstance(input_dim) or (input_dim <=0):
        logging.warning("[WARNING] 'input_dim' must be a positive integer")
        return None 
    
    if not isinstance(alpha, float) or (alpha <=0):
        logging.warning("[WARNING] 'alpha' must be a positive float")
        return None
    
    if not isinstance(kernel_size) or (kernel_size <=0):
        logging.warning("[WARNING] 'kernel_size' must be a positive integer")
        return None 
    
    if not isinstance(strides) or (strides <=0):
        logging.warning("[WARNING] 'strides' must be a positive integer")
        return None 
    
    if not isinstance(padding, str):
        logging.warning("[WARNING] 'padding' argument must be a string. ('max', 'same')")
        return None 
    
    if not isinstance(reshape, tuple):
        logging.warning("INFO]'rehape' argument must be a tuple ")
        return None 
    try:
        model = Sequential()
        
        # Add dense layer
        model.add(Dense((7*7*128), input_dim = input_dim)) #model.add(Dense(np.prod(reshape), input_dim = input_dim))
        # Add Activation funct
        model.add(LeakyReLU(alpha = alpha))
        # Add Reshape
        model.add(Reshape(reshape))
        
        
        # Add BatchNormalization
        model.add(BatchNormalization())
        # Add Conv2DTranspose
        model.add(Conv2DTranspose(64, kernel_size = kernel_size, strides = strides, padding = padding))        
        # Add activation func
        model.add(LeakyReLU(alpha = alpha))
        
        # Add BatchNormalization
        model.add(BatchNormalization()) # model.add(Dropout(0.3)) vb. 
        # Add Conv2DTranspose
        model.add(Conv2DTranspose(64, kernel_size = kernel_size, strides = strides, padding = padding))        
        model.add(LeakyReLU(alpha = alpha))
        
        
        # output layer
        model.add(Conv2DTranspose(1, kernel_size = kernel_size,
                                  strides = 1,
                                  padding = padding,
                                  activation = "tanh"))
        logging.info("[INFO] Generator built successfully")
        return model
    except Exception as err:
        logging.error(f"[ERR] Generator failed: {err}")
        return None 
    
#%% Built GAN model
def build_gan(generator, discriminator):
    if generator is None :
        logging.warning("[WARNING] 'generator' argument cannot be None")
        return None 
    if discriminator is None:
        logging.warning("[WARNING] 'discriminator' argument cannot be None")
        return None 
    
    if not hasattr(discriminator, 'trainable'):
        logging.warning("[WARNING] 'discriminator' must be have a 'trainable' attribute")
        return None 
    
    try:
        discriminator.trainable = False
        # Create Sequential model 
        model = Sequential()
        # add generator model
        model.add(generator)
        # add discrimination model
        model.add(discriminator)
        
        # compile model
        model.compile(
            loss = "binary_crossentropy",
            optimizer = Adam(0.0002, 0.5)
        )
        logging.info("[INFO] GAN built succesfully")
        return model
    except Exception as err:
        logging.error(f"[ERR] GAN could not be built: {err}")
        return None 
    




     