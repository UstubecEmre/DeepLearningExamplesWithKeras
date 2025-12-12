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
from tensorflow.keras.layers import Conv2D, MaxPooling2D, BatchNormalization # Feature extaction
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
        logging.info("[INFO] Dataset loaded successfully")
        return X_train, y_train, X_test, y_test 
    except Exception as err:
        logging.error(f"[ERR] Dataset could not be loaded: {err}")
        return None, None, None, None 


def visualize_some_image(X_train:np.ndarray, y_train:np.ndarray ,class_labels:list | tuple, plot: bool = False):
    """CIFAR10 veri setinde yer alan bazi gorselleri gorsellestirir"""
    if X_train is None or not isinstance(X_train, np.ndarray):
        logging.warning("[WARNING] 'X_train' must be a non-None numpy array")
        return 
    if y_train is None or not isinstance(y_train, np.ndarray):
        logging.warning("[WARNING] 'y_train' must be a non-None numpy array")
        return  
    
    if class_labels is None or not isinstance(class_labels, (list, tuple)):
        logging.warning("[WARNING] 'class_labels' argument must be a list or tuple")
        return 
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' argument must be a boolean")
    
    if plot:
        fig, axes = plt.subplots(1, 5, figsize = (12,6))
        for idx in range(5): # num_image
            axes[idx].imshow(X_train[idx])
            label = class_labels[int(y_train[idx])]
            axes[idx].set_title(label)
            axes[idx].axis("off")
        plt.tight_layout()
        plt.show()
    logging.warning("If you want to see images on CIFAR10, you can change 'plot' argument to True")

#%% preprocessing => Normalization, one-hot encoding, data augmentation
def normalize_dataset(X_train:np.ndarray, y_train: np.ndarray, X_test:np.ndarray, y_test:np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tip korumali olacak sekilde veri setindeki 3 kanal renkli verileri normalize eder """
    if X_train is None or not isinstance(X_train, np.ndarray):
        logging.warning("[WARNING] 'X_train' must be a non-None numpy array")
        return None, None, None, None 
    
    
    if X_test is None or not isinstance(X_test, np.ndarray):
        logging.warning("[WARNING] 'X_test' must be a non-None numpy array")
        return None, None, None, None
    
    if y_train is None or not isinstance(y_train, np.ndarray):
        logging.warning("[WARNING] 'y_train' must be a non-None numpy array")
        return None, None, None, None 
    
    if y_test is None or not isinstance(y_test, np.ndarray):
        logging.warning("[WARNING] 'y_test' must be a non-None numpy array")
        return None, None, None, None
    try:
        # Goruntuyu 0-1 arasinda olmasini sagla yani normalize et
        logging.info("[INFO] Images in the dataset are normalized")
        X_train_norm = X_train.astype("float32") / 255
        X_test_norm = X_test.astype("float32") / 255
        
        # one hot encoding
        logging.info("[INFO] Labels are converted to One-Hot Encoding")
        # 10 sinifli oldugu icin cikisi num_classes = 10 
        y_train_cat = to_categorical(y_train, 10) 
        y_test_cat = to_categorical(y_test, 10)
        return X_train_norm, X_test_norm, y_train_cat, y_test_cat 
    except Exception as err:
        # logging.error(f"[ERR] 'X_train' and 'y_train' could not be normalized. 'y_train' and 'y_test' could not be encoded : {err}")
        logging.error(f"[ERR] Normalization/Encoding Failed: {err}")
        return None, None, None, None 



def augment_data(X_train_norm: np.ndarray, 
                 rotation_range : int = 20,
                 height_shift_range : float = 0.2,
                 width_shift_range: float =  0.2,
                 shear_range : float = 0.2,
                 zoom_range: float = 0.2,
                 horizontal_flip: bool = True,
                 fill_mode: str = 'nearest'
                 ):
    if X_train_norm is None or not isinstance(X_train_norm, np.ndarray):
        logging.warning("[WARNING] 'X_train_norm' must be a non-None numpy array")
        return None
    
    if not isinstance(rotation_range, int):
        logging.warning("[WARNING] 'rotation_range' argument must be an integer")
        return None 
    if not isinstance(height_shift_range, float) or \
        not isinstance(width_shift_range,float) or \
        not isinstance(shear_range, float) or \
        not isinstance(zoom_range, float):
        logging.warning("[WARNING] 'height_shift_range', 'width_shift_range', 'shear_range', 'zoom_range' arguments must be a float")
        return None
    try:
        # Veri artirimi gerceklestirelim
        logging.info("Initializing ImageDataGenerator for augmentation...") 
        datagen = ImageDataGenerator(
            rotation_range = rotation_range,
            width_shift_range = width_shift_range,
            height_shift_range = height_shift_range,
            shear_range = shear_range,
            zoom_range = zoom_range,
            horizontal_flip = True,
            fill_mode = fill_mode
        )
        datagen.fit(X_train_norm)
        # egitim veri seti uzerinde basariyle egitildi
        logging.info("ImageDataGenerator successfully fitted to training data")
        return datagen 
    except Exception as err:
        logging.error("[ERR] Data augmentation failed")
        return None 

#%% Create, compile and train model
def create_model(input_shape: tuple,
                 num_classes :int = 10,
                 pool_size: tuple = (2, 2)):
    """CNN modeli olusturur 
    Arguments:
        input_shape: tuple (width, height, channels) input size 
        num_classes: int, number of classes (for CIFAR10, 10)
        pool_size : tuple, The size of the MaxPooling layers.
    Returns:
        model: tensorflow.keras.Model, returns compiled CNN model
    
    """
    
    if input_shape is None or not isinstance(input_shape, tuple):
        logging.warning("[WARNING] 'input_shape' argument must be a non-None tuple")
        return None 
    
    if num_classes is None or not isinstance(num_classes, int):
        logging.warning("[WARNING] 'num_classes' argument must be a non-None integer")
        return None 
    
    if pool_size is None or not isinstance(pool_size, tuple):
        logging.warning("[WARNING] 'pool_size' argument must be a non-None tuple")
        return None 
    try:
        # define base model 
        model = Sequential()
        
        # Layers for Feature Extraction
        ## CONV Layer => relu activation func => CONV layer => relu activation func => Pooling layer => Dropout layer
        model.add(Conv2D(32, (3 , 3), padding = "same", activation = "relu", input_shape = input_shape))
        model.add(BatchNormalization())
        
        model.add(Conv2D(32, (3, 3), activation = "relu"))
        model.add(BatchNormalization())
        # Add MaxPooling2D layer
        model.add(MaxPooling2D(pool_size = pool_size))
        
        # Add Dropout layer
        model.add(Dropout(0.25))
        
        ## CONV Layer => relu activation func => Conv Layer => relu activation func => Pooling layer => Dropout layer
        model.add(Conv2D(64, (3, 3), padding = 'same', activation = 'relu'))
        model.add(BatchNormalization())
        
        model.add(Conv2D(64, (3, 3), activation = 'relu'))
        model.add(BatchNormalization())
        
        model.add(MaxPooling2D(pool_size = pool_size))
        model.add(Dropout(0.3))
        
        # Layers for Classification
        ## Flatten => Dense => relu activation function => Dropout => Dense(Output layer)
    
        model.add(Flatten()) # tek boyuta indirge
        
        model.add(Dense(512, activation = "relu"))
        
        # add a Dropout layer to prevent overfitting
        model.add(Dropout(0.4))
        
        # add output layer
        model.add(Dense(10, activation = "softmax"))
        
        # show summary of model
        model.summary()
        
        # compile model
        model.compile(
            optimizer = RMSprop(learning_rate = 0.0001,
                                decay = 1e-6),
            loss = "categorical_crossentropy",
            metrics = ["accuracy"]
        )
        
        
        return model 
    except Exception as err:
        logging.error(f"[ERR] Model could not created: {err}")  


def train_model(model,
                datagen, 
                X_train_norm: np.ndarray,
                y_train_cat: np.ndarray, 
                validation_data: tuple,
                batch_size: int= 64,
                epochs : int = 50,
                ):
    
    if model is None:
        logging.warning("[WARNING] 'model' argument cannot be None")
        return None 
    
    if X_train_norm is None or not isinstance(X_train_norm, np.ndarray):
        logging.warning("[WARNING] 'X_train_norm' must be non-None NumPy array")
        return None 
    
    if y_train_cat is None or not isinstance(y_train_cat, np.ndarray):
        logging.warning("[WARNING] 'y_train_cat' must be non-None NumPy array")
        return None 
    
    if datagen is None:
        logging.warning("[WARNING] 'datagen' argument cannot be None")
        return None 
    
    if not isinstance(batch_size, int):
        logging.warning("[WARNING] 'batch_size' argument must be an integer")
        return None
    
    if not isinstance(epochs, int):
        logging.warning("[WARNING] 'epochs' argument must be an integer")
        return None
    
    if validation_data is None or not isinstance(validation_data, tuple):
        logging.warning("[WARNING] 'validation_data' must be a non-None tuple")
        return None 
    
    try:
        """Model egitimini gerceklestirelim"""
        steps_per_epoch = X_train_norm.shape[0] // batch_size
        logging.info(f"Training started. Steps per epoch: {steps_per_epoch}")
        
        history = model.fit(
            datagen.flow(
                X_train_norm, 
                y_train_cat,
                batch_size = batch_size
                ),
            epochs = epochs,
            steps_per_epoch = steps_per_epoch,
            validation_data = validation_data 
        )
        
        logging.info("Model training completed successfully.")
        return history
    except Exception as err:
        logging.error(f"[ERR] Model training failed: {err}")
        return None 
        
    
#%% test model and evaluate performance