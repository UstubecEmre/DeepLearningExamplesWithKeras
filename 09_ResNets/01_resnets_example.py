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
import keras_tuner as kt
from keras_tuner import HyperModel, RandomSearch
from pathlib import Path 
import os 
import logging 
import warnings
warnings.filterwarnings("ignore")

#%% Project roots
PROJECT_ROOT = Path(__file__).resolve().parent.parent # KERASDERINOGRENME
MODELS_PATH = PROJECT_ROOT / "models"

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
        encoded_train_labels = to_categorical(train_labels, num_classes)
        encoded_test_labels = to_categorical(test_labels, num_classes)
        
        logging.info(f"[INFO] Target encoding process completed successfully for {num_classes}")
        return encoded_train_labels, encoded_test_labels
    except Exception as err:
        logging.error(f"[ERR] Target encoding failed: {err}")
        return None, None 
    
    
def implement_residual_block(x,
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
        
    Returns:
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
        # x = Activation('relu')(x)  
    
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



#%% define ResNetModel class
class ResNetModel(HyperModel):
    def build(self, hp):
        # hyper parameter icin kullanilacak parametre
        inputs = Input(shape= (28, 28, 1))
        
        # Add First Conv2D layer
        x = Conv2D(filters = hp.Int('initial_filters' , min_value =32, max_value= 128, step = 32),
                   kernel_size = 3, 
                   padding = 'same',
                   activation = 'relu')(inputs)
        
        x = BatchNormalization()(x)
        
        # Add residual blocks
        for i in range(hp.Int('num_blocks', min_value = 1, max_value = 3, step = 1)):
            x = implement_residual_block(x, hp.Int('res_filters_'+str(i), min_value = 32, max_value = 128, step = 32))
        
        # siniflandirma katmani
        # duzlestir
        x = Flatten()(x)
        x = Dense(128, activation  = 'relu')(x)
        outputs = Dense(10, activation = 'softmax')(x)
        
        model = Model(inputs = inputs, outputs = outputs)
        
        # compile model
        model.compile(
            optimizer = Adam(hp.Float('learning_rate',min_value = 1e-4, max_value = 1e-2, sampling= "LOG")),
                             loss = 'categorical_crossentropy',
                             metrics= ['accuracy'])
        
        return model

def generate_tuner(hypermodel: kt.HyperModel,
                   directory: str | Path,
                   project_name:str = "fashion_mnist_resnet",
                   objective: str = 'val_accuracy',
                   max_trials : int = 10,# cok fazla oluyor, dilersen 3-5 arasi yapabilirsin
                   executions_per_trial: int = 1,
                   ) -> kt.RandomSearch:
    """ 
    Arguments:
        hypermodel (kt.HyperModel): Kullanilacak olan model
        objective (str): Degerlendirme metrigi (default, 'val_accuracy')
        max_trials (int): Kac farkli model denenecegi 
        executions_per_trial (int): Her denemenin ne kadar gerceklestirilecegi
        director (str | Path): Tuner instance'inin kaydedilecegi dosya yolu
        project_name (str): Projenin ismi
    
    Returns:
        tuner (kt.RandomSearch): RandomSearchTuner'dan turetilmis bir tuner nesnesi


    """
    
    if hypermodel is None or not isinstance(hypermodel, kt.HyperModel):
        logging.warning("[WARNING] 'hypermodel' must be non-None HyperModel instance")
        return None 
    
    if not isinstance(objective,str):
        logging.warning("[WARNING] 'objective' must be a string")
        return None 
    
    if not isinstance(max_trials, int) or (max_trials <= 0):
        logging.warning("[WARNING] 'max_trials' must be positive integer")
        return None 
    
    if not isinstance(executions_per_trial, int) or (executions_per_trial <= 0):
        logging.warning("[WARNING] 'executions_per_trial' must be positive integer")
        return None
    
    if not isinstance(project_name, str):
        logging.warning("[WARNING] 'project_name' must be a string")
        return None 
    
    if not isinstance(directory, (str, Path)):
        logging.warning("[WARNING] 'directory' must be a string or Path")
        return None 
    
    if not directory:
        logging.warning("[WARNING] 'directory' cannot be empty")
        return None
    
    try:
        tuner = RandomSearch(
            hypermodel= hypermodel,
            objective= objective,
            max_trials = max_trials,
            executions_per_trial = executions_per_trial,
            directory = str(directory),
            project_name = project_name
        )
        logging.info(f"[INFO] Tuner generated successfully: {project_name}")
        return tuner 
    except Exception as err:
        logging.error(f"[ERR] Tuner could not be generated: {err}")
        return None 



def run_tuner_search(tuner:kt.Tuner,
                     processed_train_images: np.ndarray,
                     encoded_train_labels: np.ndarray,
                     validation_data: tuple,
                     epochs: int = 5
                    ):
    """ 
    tuner nesnesini kullanarak hiperparametre optimizasyonunu gerceklestirir
      
    
    Arguments:
        tuner (kt.Tuner): Tuner instance nesnesi
        processed_train_images (np.ndarray): Normalize edilmis egitim seti oznitelikleri 
        encoded_train_labels (np.ndarray): One-hot encode uygulanmis seti hedef degiskenleri
        validation_data (tuple): Dogrulama seti (val_images, val_labels)
        epochs (int): Her bir deneme (trial) için maksimum eğitim süresi.
    Returns:
        Herhangi bir deger dondurmez
    """
    if tuner is None or not isinstance(tuner, kt.Tuner):
        logging.warning("[WARNING] 'tuner' must be non-None Tuner instance")
        return  
    
    if processed_train_images is None or not isinstance(processed_train_images, np.ndarray):
        logging.warning("[WARNING] 'processed_train_images' must be non-None NumPy array")
        return  
    
    if encoded_train_labels is None or not isinstance(encoded_train_labels, np.ndarray):
        logging.warning("[WARNING] 'encoded_train_labels' must be non-None NumPy array")
        return  
    
    if not isinstance(validation_data, tuple):
        logging.warning("[WARNING] 'validation_data' must be non-None tuple")
        return  
    
    
    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' must be a positive integer")
        return 
    
    
    if not hasattr(tuner, 'search'):
        logging.warning("[WARNING] 'tuner' object must be have a 'search' attribute")
        return
     
    try:
        tuner.search(
            processed_train_images,
            encoded_train_labels,
            epochs = epochs,
            validation_data = validation_data
        )    
        logging.info("[INFO] Hyperparameter search completed")
    except Exception as err:
        logging.error(f"[ERR] Hyperparameter search failed: {err}")
        return 
    
def find_best_model(tuner: kt.Tuner,
                    num_models: int = 1
                    )-> tf.keras.Model:
    """ 
    En iyi modeli dondurur
    
    Arguments:
        tuner (kt.Tuner): Tuner instance nesnesi
        num_models (int): Kac adet iyi modelin getirilecegi bilgisi
    Returns:
        best_model (tf.keras.Model): En iyi parametrelere sahip model
    """
    if tuner is None or not isinstance(tuner, kt.Tuner):
        logging.warning("[WARNING] 'tuner' must be non-None Tuner instance")
        return None 
    
    
    if not isinstance(num_models, int) or (num_models <= 0):
        logging.warning("[WARNING] 'num_models' must be a positive integer")
        return None
    
    if not hasattr(tuner, 'get_best_models'):
        logging.warning("[WARNING] 'tuner' object must be have a 'get_best_models' attribute")
        return None 
    
    try:
         best_models = tuner.get_best_models(num_models = num_models)
         
         if not best_models:
             return None 
         
         best_model = best_models[0]
         logging.info("[INFO] The best model was found successfully")
         return best_model 
    except Exception as err:
        logging.error(f"[ERR] The best model could not be found: {err}")
        return None 


def evaluate_model(best_model: tf.keras.Model,
                   processed_test_images: np.ndarray,
                   encoded_test_labels: np.ndarray) -> tuple:
    
    """ 
    En iyi model kullanilarak modelin kayip ve dogruluk degeri hesaplanir.
    
    Arguments:
        best_model (tf.keras.Model): En iyi model
        processed_test_images (np.ndarray) : Normalize edilmis egitim seti oznitelikleri
        encoded_test_labels (np.ndarray): One-hot encoding ile sayisallastirilmis hedef degisken dizisi
    
    Returns:
        tuple (test_loss, test_accuracy):
            * test_loss (float): Test setinin kayip degeri
            * test_accuracy (float): Test setinin dogruluk degeri
    """
    
    if best_model is None or not isinstance(best_model , tf.keras.Model):
        logging.warning("[WARNING] 'best_model' must be non-None Model instance")
        return None , None 
    
    if processed_test_images is None or not isinstance(processed_test_images, np.ndarray):
        logging.warning("[WARNING] 'processed_test_images' must be non-None NumPy array")
        return None, None 
    
    if encoded_test_labels is None or not isinstance(encoded_test_labels, np.ndarray):
        logging.warning("[WARNING] 'encoded_test_labels' must be non-None NumPy array")
        return None, None 
    
    if not hasattr(best_model, 'evaluate'):
        logging.warning("[WARNING] 'best_model' must be have an 'evaluate' attribute")
        return None , None 
    
    try:
        test_loss, test_acc = best_model.evaluate(processed_test_images, encoded_test_labels)
        logging.info(f"[INFO] Test Loss: {test_loss:.4f}, Test Accuracy: {test_acc:.4f}")
        return test_loss, test_acc
    except Exception as err:
        logging.error(f"[ERR] Test train and accuracy values could not be calculated: {err}")
        return None, None
   
def visualize_metrics(history: tf.keras.callbacks.History,
                      plot: bool = False):
    
    """ 
    Elimizde tum egitim gecmisini tutan History nesnesi bulunuyorsa gorsellestirilme gerceklestirilebilir
    
    Arguments:
        history (tf.keras.callbacks.History): History nesnesi
        plot (bool): Grafigin cizdirilip cizdirilmeyecegi bilgisi
    
    Returns:
        Herhangi bir deger dondurmemektedir
    
    """
        
    if history is None or not isinstance(history, tf.keras.callbacks.History):
        logging.warning("[WARNING] 'history' must be non-None History object")
        return 
    if not isinstance(plot,bool):
        logging.warning("[WARNING] 'plot' must be a boolean")
        return 
    
    if not hasattr(history, 'history'):
        logging.warning("[WARNING] 'history' object must be have a 'history' attribute")
        return None 
    
    try:
        if plot:
            plt.figure(figsize = (15, 10))
            plt.subplot(1, 2, 1)
            plt.plot(history.history["accuracy"], label = 'Training Accuracy', color = 'forestgreen', lw = 1.5, marker = "o")
            plt.plot(history.history['val_accuracy'], label = 'Validation Accuracy', lw = 1.5, color = 'darkorange', marker = 'o')
            plt.title("Training and Validation Accuracy")
            plt.xlabel("Epochs")
            plt.ylabel("Accuracy")
            plt.grid(True)
            plt.legend()
            # Visualize loss values
        
            plt.subplot(1, 2, 2)
            plt.plot(history.history["loss"], label = 'Training Loss', color = 'teal', lw = 1.5, marker = "o")
            plt.plot(history.history['val_loss'], label = 'Validation Loss', lw = 1.5, color = 'darkorange', marker = 'o')
            plt.title("Training and Validation Loss")
            plt.xlabel("Epochs")
            plt.ylabel("Loss")
            plt.grid(True)
            plt.legend()
            plt.tight_layout()
            plt.show()
            plt.close()
        else:
            logging.info("[INFO] Visualization is skipped because 'plot' parameter is set to False.")
            return 
    except Exception as err:
        logging.error(f"[ERR] Visualization failed: {err}")
        return         



def run_resnets_full_pipeline():
    
    # 1. Load fashion mnist dataset
    train_images, train_labels, test_images, test_labels = load_fashion_mnist_dataset()
    
    if train_images is None:
        logging.warning("[WARNING] 'train_images' cannot be None. Pipeline failed!!!")
        return None 
    
    # 2. Preprocess features and targets
    preprocessed_train_images, preprocessed_test_images = preprocess_features(train_images= train_images, test_images= test_images)
    
    if preprocessed_train_images is None:
        logging.warning("[WARNING] 'preprocessed_train_images' cannot be None. Pipeline failed!!!")
        return None 
    
    encoded_train_labels, encoded_test_labels = encode_targets(train_labels= train_labels, test_labels= test_labels)
    
    if encoded_train_labels is None:
        logging.warning("[WARNING] 'encoded_train_labels' cannot be None. Pipeline failed!!!")
        return None 
    
    
    # 3. Build 
    model = ResNetModel()
    
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None. Pipeline failed")
        return None 
    
    # 4. Generate tuner
    tuner = generate_tuner(hypermodel= model,
                           directory = MODELS_PATH / 'resnet_hyperparameter_tuning')
    
    if tuner is None:
        logging.warning("[WARNING] 'tuner' cannot be None. Pipeline failed")
        return None 

    run_tuner_search(tuner= tuner,
                     processed_train_images= preprocessed_train_images,
                     encoded_train_labels= encoded_train_labels,
                     validation_data= (preprocessed_test_images, encoded_test_labels),
                     epochs = 5)
    
    best_model = find_best_model(tuner = tuner)
    
    if best_model is None:
        logging.warning("[WARNING] 'best_model' cannot be None. Pipeline failed!!!")
        return None 
    
    test_loss, test_accuracy = evaluate_model(best_model= best_model, 
                                              processed_test_images= preprocessed_test_images,
                                              encoded_test_labels=encoded_test_labels)
    
    if test_loss is None :
        logging.warning("[WARNING] 'test_loss' cannot be None")
        return None 
    
    print(f"Test Loss: {test_loss:.4f}, Test Accuracy: {test_accuracy:.4f}")


if __name__ == '__main__':
    run_resnets_full_pipeline()