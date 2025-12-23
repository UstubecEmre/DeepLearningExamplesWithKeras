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
from tensorflow.keras.optimizers.legacy import RMSprop # yeni sürümda bu şekilde olmalı, aksi takdirde hata ile karşılaşılır
from tensorflow.keras.preprocessing.image import ImageDataGenerator # data augmentation

from sklearn.metrics import classification_report, confusion_matrix
import warnings
warnings.filterwarnings("ignore") 
import logging 


from pathlib import Path 
import joblib
# import sys 


#%% Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent # KERASDERINOGRENME
MODELS_PATH = PROJECT_ROOT / "models"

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


def visualize_some_images(X_train:np.ndarray, y_train:np.ndarray ,class_labels:list | tuple, plot: bool = False) -> None:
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
                 ) -> ImageDataGenerator | None:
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
                 pool_size: tuple = (2, 2)): #  -> Model | None:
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

def evaluate_model(model, X_test_norm:np.ndarray, y_test_cat:np.ndarray):
    """CNN modelin basarisini test edecegiz"""
    if model is None:
        logging.warning("[WARNING] 'model' argument cannot be None")
        return None, None
        
    if X_test_norm is None or not isinstance(X_test_norm, np.ndarray):
        logging.warning("[WARNING] 'X_test_norm' must be a non-None NumPy array")
        return None, None
    
    if y_test_cat is None or not isinstance(y_test_cat, np.ndarray):
        logging.warning("[WARNING] 'y_test_cat' must be a non-None NumPy array")
        return None,None
    try:
        logging.info("[INFO] The Model is making predictions")
        y_pred = model.predict(X_test_norm)
        y_pred_class = np.argmax(y_pred, axis = 1) # tahmin edilen siniflar
        y_true = np.argmax(y_test_cat, axis = 1)
        return y_pred_class, y_true 
    except Exception as err:
        logging.error(f"[ERR] Model evaluation failed: {err}")
        return None, None 

def show_classification_report(y_true: np.ndarray, y_pred_class:np.ndarray , target_names: list | tuple) -> str | None:
    if target_names is None or not isinstance(target_names, (list, tuple)):
        logging.warning("[WARNING] 'target_names' must be a non-None list or tuple")
        return None 
    
    if y_true is None or not isinstance(y_true, np.ndarray):
        logging.warning("[WARNING] 'y_true' must be non-None NumPy array")
        return None 
    
    if y_pred_class is None or not isinstance(y_pred_class, np.ndarray):
        logging.warning("[WARNING] 'y_pred_class' must be non-None NumPy array")
        return None 
    

    try:
        logging.info("[INFO] Classification report is being displayed")
        report = classification_report(y_true,
                                       y_pred_class,
                                        target_names= target_names)
        
        return report 
    except Exception as err:
        logging.error(f"[ERR] Classification report could not be generated: {err}")
        return None 

def visualize_metrics(history, plot: bool = False):
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None")
        return None
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' argument must be a boolean")
        return None
    try:
        if plot:
            logging.info("Train Loss and Validation Loss Metrics are plotted")
            plt.figure(figsize = (12, 8))
            
            # Loss metrics
            plt.subplot(1, 2, 1)
            plt.plot(history.history["loss"], marker = "o",color = "red",  label = "Train Loss")
            plt.plot(history.history["val_loss"],marker = "o", color = "maroon", label = "validation Loss")
            plt.xlabel("Epochs")
            plt.ylabel("Loss")
            plt.title("Training and Validation Loss")
            plt.legend()
            plt.grid()
            
            # logging.info("[INFO] Loss metrics were visualized")
            # Accuracy metrics
            plt.subplot(1, 2, 2)
            # plt.figure(figsize = (12, 8))
            plt.plot(history.history["accuracy"], marker = "o", color = "green", label = "Train Accuracy")
            plt.plot(history.history["val_accuracy"],marker = "o", color = "darkforestgreen",   label = "Validation Accuracy")
            plt.xlabel("Epochs")
            plt.ylabel("Accuracy")
            plt.title("Training and Validation Accuracy")
            plt.legend()
            plt.grid()
            
            
            plt.tight_layout()
            plt.show()
            plt.close()
            logging.info("[INFO] Loss and Accuracy metrics were successfully visualized.")
        else:
            logging.warning("Visualization skipped. To plot metrics, set 'plot' argument to True")
    except Exception as err:
        logging.error(f"[ERR] Metrics Visualization failed")
        return 


def save_metrics(model,
                 history, 
                 cls_report: str | None,
                 base_dir: str = "models"):
    """
    CNN modelini ve geçmişini kaydeder. Modelin sınıflandırma raporunu
    """
    output_path = Path(base_dir)
    output_path.mkdir(exist_ok= True)
    
    try:
        # save model
        model.save(output_path / "cifar10_cnn_model.h5")
        logging.info(f"[INFO] CNN Model saved to {output_path / 'cifar10_cnn_model.h5'}")

        # save training process
        joblib.dump(history.history,
                    output_path / "training_history.joblib")
        logging.info(f"[INFO] History saved to {output_path / 'training_history.joblib'}")

        # save classification report
        if cls_report:
            with open(output_path / 'cnn_classification_report.txt', 'w') as file:
                file.write(cls_report)
            logging.info(f"[INFO] Classification report saved to {output_path / 'cnn_classification_report.txt'}")
    except Exception as err:
            logging.error(f"[ERR] Saving results failed: {err}")
        
def cnn_pipeline():
    # 1. Load dataset
    X_train, y_train, X_test, y_test = load_cifar10()  
    
    # define class_labels 
    class_labels = ["Airplane","Automobile", "Bird","Cat","Deer", "Dog", "Frog","Horse",
                     "Ship", "Truck"]
    # 2. Show some images
    visualize_some_images(X_train= X_train,
                          y_train = y_train,
                          class_labels =class_labels,
                          plot= True) 
    
    # 3. OHE and normalize features and target
    X_train_norm, X_test_norm, y_train_cat, y_test_cat =  normalize_dataset(X_train= X_train,
                                                                            y_train= y_train,
                                                                            X_test= X_test,
                                                                            y_test= y_test)
    
    # 4. Augment data
    datagen = augment_data(X_train_norm=X_train_norm)
    
    # 5. Create a CNN model
    model = create_model(input_shape= X_train_norm.shape[1:])
    
    # 6. Fit model
    history = train_model(model= model,
                          datagen= datagen,
                          X_train_norm= X_train_norm,
                          y_train_cat = y_train_cat,
                          validation_data = (X_test_norm, y_test_cat)
                          )
    
    # 7. Evaluate model
    y_pred_class, y_true = evaluate_model(model = model, 
                                          X_test_norm= X_test_norm,
                                          y_test_cat= y_test_cat)
    
    cls_report = show_classification_report(y_true=y_true,
                                            y_pred_class= y_pred_class,
                                            target_names= class_labels)
    print(cls_report)
    
    # 8. Visualize metrics
    visualize_metrics(history= history,
                      plot= True)
    
    
    # 9. Save model and metrics
    save_metrics(model = model,
                 history= history,
                 cls_report= cls_report,
                 base_dir= MODELS_PATH)
    
    
if __name__ == "__main__":
    cnn_pipeline()
            