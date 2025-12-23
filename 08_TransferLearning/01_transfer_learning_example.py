""" 
MobileNet-V2 ile transfer learning uygulamasi gerceklestirilecektir.
https://www.kaggle.com/datasets/vencerlanz09/pharmaceutical-drugs-and-vitamins-synthetic-images 
veri seti kullanilacaktir
"""

#%% import libraries
import pandas as pd
import numpy as np 
import matplotlib.pyplot as plt 

from pathlib import Path
import logging
 
import os.path
import tensorflow as tf 

from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.optimizers import Adam
from tensorflow.keras import Model
from tensorflow.keras.layers.experimental import preprocessing
from tensorflow.keras.applications import MobileNetV2

# tip guvenlikli calismak icin 
from tensorflow.keras.preprocessing.image import Iterator
from tensorflow.keras.callbacks import Callback
from typing import List, Union

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


import warnings
warnings.filterwarnings("ignore")


#%% Build fileimage, imagedf
# d:\Datasets\DrugVision\DataCombined
PROJECT_ROOT = Path(__file__).resolve().parent.parent # KERASDERINOGRENME
MODELS_PATH = PROJECT_ROOT / "models"
CHECKPOINT_PATH = MODELS_PATH / "pharmaceutical_drugs_and_vitamins_classification_model_checkpoint"
REPORTS_PATH = PROJECT_ROOT / 'reports'
REPORTS_PATH.mkdir(parents=True, exist_ok=True)


def generate_image_df(folders_path: str|Path):
    if folders_path is None or not isinstance(folders_path, (str, Path)):
        logging.warning("[WARNING] 'folders_path' must be non-None str or Path")
        return None  

    
    
    try:
        image_dir = Path(folders_path)
        
        img_extensions = ['*.jpg', '.jpeg', '*.png', '*.JPG', '*.PNG']
        filepaths_set = set()
    
        for ext in img_extensions:
            # filepaths.extend(list(image_dir.glob(f"**/{ext}")))
            filepaths_set.update(image_dir.glob(f"**/{ext}"))
            
        filepaths = list(filepaths_set)
        if not filepaths:
            logging.warning(f"[WARNING] No images found at: {folders_path}")
            return None
        
        
        #filepaths = list(image_dir.glob(r"**/*.jpg")) + list(image_dir.glob(r"**/*.png"))
        # labels = list(map(lambda x: os.path.split(os.path.split(x)[0])[1], filepaths)) 
        labels = [x.parent.name for x in filepaths]
        
        filepaths_series = pd.Series(filepaths, name = 'filepath').astype("str")
        labels_series = pd.Series(labels, name= 'label')
        
        image_df = pd.concat([filepaths_series, labels_series], axis = 1)   
        logging.info(f"[INFO] 'image_df' generated successfully with {len(image_df)}")
        return image_df
    except Exception as err:
        logging.error(f"[ERR] 'image_df' could not be generated: {err}")
        return None 
    
def visualize_some_samples(image_df:pd.DataFrame,
                           num_images:int = 25, 
                           nrows: int = 5,
                           ncols:int = 5):
    
    if image_df is None or not isinstance(image_df, pd.DataFrame):
        logging.warning("[WARNING] 'image_df' must be a non-None Pandas DataFrame")
        return 
    
    if not isinstance(num_images, int) or (num_images <= 0):
        logging.warning("[WARNING] 'num_images' must be a positive integer")
        return 
    if not isinstance(nrows, int) or (nrows <= 0):
        logging.warning("[WARNING] 'nrows' must be a positive integer")
        return 
    
    if not isinstance(ncols, int) or (ncols <= 0):
        logging.warning("[WARNING] 'ncols' must be a positive integer")
        return 
    
    try:
        # random_index = np.random.randint(0, len(image_df), num_images)
        sample_df = image_df.sample(n=num_images).reset_index(drop=True)
        
        fig, axes = plt.subplots(nrows= nrows, ncols= ncols, figsize = (nrows*3, ncols*3))
        
        # duzlestirelim
        for idx, ax in enumerate(axes.flat): 
            if idx < len(sample_df):
                img_path = sample_df.iloc[idx]['filepath']
                label = sample_df.iloc[idx]['label']
                
                img = plt.imread(img_path)
                ax.imshow(img)
                ax.set_title(label, fontsize = 8)
                
                #ax.imshow(plt.imread(image_df.filepath[random_index[idx]]))
                # ax.set_title(image_df.label[random_index[idx]])
                #ax.get_xaxis().set_visible(False)
                # ax.get_yaxis().set_visible(False)
                ax.axis("off")
                
        plt.tight_layout()
        plt.show()
        plt.close()
    except Exception as err:
        logging.error(f"[ERR] Visualization failed: {err}")
        return 

"""  
# TEST 
image_df = generate_image_df(folders_path="D:/Datasets/DrugVision/DataCombined")
print("Shape of Image Df",image_df.shape) # 1000,2
visualize_some_samples(image_df= image_df)
"""

# train and test split
def split_train_and_test_df(image_df: pd.DataFrame,
                            test_size: float = 0.2,
                            random_state : int = 42)->tuple[pd.DataFrame, pd.DataFrame]:
    """ 
    Veri setini train_df ve test_df olarak ikiye ayirir.
    
    Arguments:
        image_df (pd.DataFrame):Egitim ve test verisine bolunecek Pandas DataFrame
        test_size (float):Test seti orani
        random_state (int): Rastgelelik 
        
    Returns:
        tuple: (train_df, test_df)
            * train_df (pd.DataFrame): Model egitiminde kullanilacak olan veri seti
            * test_df (pd.DataFrame): Model testinde kullanilacak olan veri set
    
    """
    if image_df is None or not isinstance(image_df,pd.DataFrame) :
        logging.warning("[WARNING] 'image_df' must be non-None Pandas DataFrame")
        return None, None 
    
    if image_df.empty:
        logging.warning("[WARNING] 'image_df' is empty. Cannot split an empty DataFrame.")
        return None, None
    
    
    if not isinstance(test_size, float) or (test_size <= 0) or (test_size>= 1):
        logging.warning("[WARNING] 'test_size' argument must be a positive float (between 0 and 1)")
        return None, None
     
    if not isinstance(random_state, int) or (random_state < 0):
        logging.warning("[WARNING] 'random_state' argument must be a positive integer)")
        return None, None
    
    try:
        train_df, test_df = train_test_split(image_df,
                                             test_size= test_size,
                                             random_state = random_state,
                                             stratify=image_df['label'])
        
        logging.info(f"[INFO] Dataset split into 'train_df' and 'test_df'. Shape of 'train_df': {len(train_df)}\n'test_df: {len(test_df)}'")
        
        return train_df, test_df
    except Exception as err:
        logging.error(f"[ERR] Dataset could not be splitted: {err}")
        return None, None
    

# Data augmentation
def create_generator(validation_split: float = 0.2):
    """ 
    ImageDataGenerator sinifindan train_generator ve test_generator instance'lari uretir
    
    Arguments:
        validation_split (float): Ayrilacak validasyon setinin orani
    
    Returns:
        tuple: (train_generator, test_generator)    
            * train_generator (Iterator): Egitim icin gerekli ImageDataGenerator nesnesi
            * test_generator (Iterator): Test icin gerekli ImageDataGenerator nesnesi
    """
    
    if not isinstance(validation_split, float) or not (0 < validation_split < 1 ):
        logging.warning("[WARNING] 'validation_split' must be a positive float (between 0 and 1)")
        return None , None 
    
    try:
        preprocess_fn = tf.keras.applications.mobilenet_v2.preprocess_input
        train_generator = ImageDataGenerator(
            preprocessing_function = preprocess_fn,
            validation_split = validation_split
        )
        test_generator = ImageDataGenerator(
            preprocessing_function = preprocess_fn,
            
        )
        logging.info("[INFO] 'train_generator' and 'test_generator' generated successfully")
        return train_generator, test_generator
    except Exception as err:
        logging.error(f"[ERR] 'train_generator' and 'test_generator' could not be generated: {err}")
        return None, None 


def generate_train_and_val_images_with_flow(train_generator, # :keras.src.legacy.preprocessing.image.ImageDataGenerator
                              dataframe: pd.DataFrame,
                              x_col: str = "filepath",
                              y_col: str = "label",
                              target_size: tuple = (224, 224),
                              batch_size: int =64,
                              seed : int = 42
                              ) -> tuple:
    """ 
    Train generator kullanilarak egitim ve dogrulama gorselleri uretilir
    
    Arguments:
        train_generator (Iterator): train_generator nesnesi
        dataframe (pd.DataFrame) : Kullanilacak olan Pandas DataFrame'i
        x_col (str): Veri setinde yer alan oznitelik degiskeninin sutun adi
        y_col (str):Veri setinde yer alan hedef degisken sutununun ismi
        target_size (tuple): MobileNetV2 icin gerekli olan hedef degisken boyutu
        batch_size (int): Verilerin kacarli kacarli alianacagi bilgisi
        seed (int): Rastgelelik tohumu sayisi
        
    Returns:
        tuple: (train_images, val_images)
            * train_images (Iterator): Egitim seti gorselleri
            * val_images (Iterator): Dogrulama seti gorselleri
        
    """
    if train_generator is None :
        logging.warning("[WARNING] 'train_generator' cannot be None")
        return None, None 
    
    if dataframe is None or not isinstance(dataframe, pd.DataFrame):
        logging.warning("[WARNING] 'dataframe' must be non-None Pandas DataFrame")
        return None, None 
    
    if dataframe.empty:
        logging.warning("[WARNING] 'dataframe' cannot be empty")
        return None, None
    
    if not isinstance(x_col, str):
        logging.warning("[WARNING]'x_col' must be a string")
        return None, None
    
    if not isinstance(y_col, str):
        logging.warning("[WARNING]'y_col' must be a string")
        return None, None
    
    if not isinstance(target_size, tuple):
        logging.warning("[WARNING] 'target_size' must be a tuple")
        return None, None
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None, None 
    
    if not isinstance(seed, int) or (seed < 0):
        logging.warning("[WARNING] 'batch_size' must be an integer")
        return None, None 
    
    
    if not hasattr(train_generator, 'flow_from_dataframe'):
        logging.warning("[WARNING] 'train_generator' object must be have a 'flow_from_dataframe' attribute")
        return None, None
     
     
    if x_col not in dataframe.columns:
        logging.warning(f"[WARNING] No such column (x_col) was found in the dataset")
        return None , None 
     
    
    if y_col not in dataframe.columns:
        logging.warning("[WARNING] No such column (y_col) was found in the dataset ")
    
    try:
        train_images = train_generator.flow_from_dataframe(
            dataframe = dataframe,
            x_col = x_col,
            y_col = y_col,
            target_size = target_size,
            color_mode = 'rgb',
            class_mode = 'categorical',
            batch_size = batch_size, 
            shuffle = True, 
            seed = seed,
            subset = "training"
        )
        
        val_images = train_generator.flow_from_dataframe(
            dataframe = dataframe,
            x_col = x_col,
            y_col = y_col,
            target_size = target_size,
            color_mode = 'rgb',
            class_mode = 'categorical',
            batch_size = batch_size, 
            shuffle = True, 
            seed = seed,
            subset = "validation"
        )
        logging.info("[INFO] 'train_images' and 'val_images' generated successfully")
        return train_images, val_images

    except Exception as err:
        logging.error(f"[ERR] 'train_images' and 'val_images' coult not be generated: {err}")
        return None, None 
    

def generate_test_images_with_flow(test_generator, # :keras.src.legacy.preprocessing.image.ImageDataGenerator
                              dataframe: pd.DataFrame,
                              x_col: str = "filepath",
                              y_col: str = "label",
                              target_size: tuple = (224, 224),
                              batch_size: int =64,
                              seed : int = 42
                              ):# -> Iterator:
    """ 
    Test generator kullanilarak egitim ve dogrulama gorselleri uretilir
    
    Arguments:
        test_generator (Iterator): train_generator nesnesi
        dataframe (pd.DataFrame): Kullanilacak olan Pandas DataFrame'i
        x_col (str): Veri setinde yer alan oznitelik degiskeninin sutun adi
        y_col (str): Veri setinde yer alan hedef degisken sutununun ismi
        target_size (tuple):MobileNetV2 icin gerekli olan hedef degisken boyutu
        batch_size (int): Verilerin kacarli kacarli alianacagi bilgisi
        seed (int): Rastgelelik tohumu sayisi
        
    Returns:
        test_images (Iterator): Test seti gorselleri
        
    """
    if test_generator is None :
        logging.warning("[WARNING] 'test_generator' cannot be None")
        return None, None 
    
    if dataframe is None or not isinstance(dataframe, pd.DataFrame):
        logging.warning("[WARNING] 'dataframe' must be non-None Pandas DataFrame")
        return None, None 
    
    if dataframe.empty:
        logging.warning("[WARNING] 'dataframe' cannot be empty")
        return None, None
    
    if not isinstance(x_col, str):
        logging.warning("[WARNING]'x_col' must be a string")
        return None, None
    
    if not isinstance(y_col, str):
        logging.warning("[WARNING]'y_col' must be a string")
        return None, None
    
    if not isinstance(target_size, tuple):
        logging.warning("[WARNING] 'target_size' must be a tuple")
        return None, None
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None, None 
    
    if not isinstance(seed, int) or (seed < 0):
        logging.warning("[WARNING] 'batch_size' must be an integer")
        return None, None 
    
    
    if not hasattr(test_generator, 'flow_from_dataframe'):
        logging.warning("[WARNING] 'train_generator' object must be have a 'flow_from_dataframe' attribute")
        return None, None
     
     
    if x_col not in dataframe.columns:
        logging.warning(f"[WARNING] No such column (x_col) was found in the dataset")
        return None , None 
     
    
    if y_col not in dataframe.columns:
        logging.warning("[WARNING] No such column (y_col) was found in the dataset ")
    
    try:
        test_images = test_generator.flow_from_dataframe(
            dataframe = dataframe,
            x_col = x_col,
            y_col = y_col,
            target_size = target_size,
            color_mode = 'rgb',
            class_mode = 'categorical',
            batch_size = batch_size, 
            shuffle = False, 
            seed = seed
        )
        logging.info("[INFO] 'test_images' generated successfully")
        return test_images
    
    except Exception as err:
        logging.error(f"[ERR] 'test_images' could not be generated: {err}")
        return None 

        
#%% Data prerprocessing

def create_resize_and_rescale_object():
    """ 
    MobileNet icin gerekli olan formata veri setlerini donusturur
    Arguments:
        Herhangi bir arguman almamaktadir.
        
    Returns:
        resize_and_rescale: Veri on isleme pipeline'ini dondurur
    """
    try:
        resize_and_rescale = tf.keras.Sequential(
            [
                preprocessing.Resizing(224, 224),
                preprocessing.Rescaling(1.0 / 255)
            ]
        )
        return resize_and_rescale
    except Exception as err:
        logging.error(f"[ERR] 'resize_and_rescale' object could not created: {err}")
        return None 



def implement_pretrained_model(input_shape: tuple = (224, 224, 3)):
    
    """ 
    MobileNetV2 modeli kullanilarak onceden egitilmis modelin son katmanlari return eder
    
    Arguments:
        input_shape (tuple): MobileNetV2 boyutuna sahip olmasi beklenen girdi dizisi
    
    Returns:
        pretrained_model (tf.keras.Model): MobileNetV2 ile egitilmis model
    """ 
    if not isinstance(input_shape, tuple):
        logging.warning("[WARNING] 'input_shape' must be a tuple (like (224,224,3))")
        return None 
    try:
        pretrained_model = MobileNetV2(
            input_shape = input_shape,
            include_top = False, # son katmanlari dondur
            weights = 'imagenet', # imagenet egitim setiyle egitilmis
            pooling = 'avg'
            
        )
        if not hasattr(pretrained_model, "trainable"):
            logging.warning("[WARNING] 'pretrained_model' object must be have a 'trainable' attribute")
            return None 
        
        pretrained_model.trainable = False 
        logging.info("[INFO] 'pretrained' model created successfully")
        return pretrained_model
    except Exception as err:
        logging.error(f"[ERR] 'pretrained' model could not be created: {err}")
        return None 

def setup_early_stopping(monitor:str = 'val_accuracy',
                         patience:int = 5,
                         restore_best_weights: bool = True):
    
    """ 
    Asiri ogrenmeyi engellemek amaciyla gelistirilen erken durdurma callback nesnesi
    
    Argments:
        monitor (str): Degerlendirme metrigi
        patience (int): Degerlendirme metriginde dikkate alinacak adim sayisi
        restore_best_weights (bool): Sadece en iyi agirliklarini dondur
        
    Returns:
        early_stopping (tf.keras.callbacks): EarlyStopping'den turetilen erken durdurma callback nesnesi
    
    """
    
    if not isinstance(monitor, str):
        logging.warning("[WARNING] 'monitor' argument must be a string (like 'val_loss')")
        return None 
    
    if not isinstance(patience, int) or (patience <= 0):
        logging.warning("[WARNING] 'patience' must be a positive integer")
        return None 
    
    if not isinstance(restore_best_weights, bool):
        logging.warning("[WARNING] 'restore_best_weights' argument must be a boolean")
        
    try:
        early_stopping = EarlyStopping(
            monitor = monitor,
            patience = patience,
            restore_best_weights = restore_best_weights
        ) 
        logging.info("[INFO] EarlyStopping callback implemented successfully")
        return early_stopping
    except Exception as err:
        logging.error(f"[ERR] EarlyStopping callback failed: {err}")
        return None 

def setup_model_checkpoint(
    checkpoint_path: str | Path,
    save_weights_only: bool = True,
    monitor: str = 'val_accuracy',
    save_best_only : bool = True
):
    """ 
    En iyi modelin kaydedilmesini saglayan callback nesnesi uretir
    
    Arguments:
    
        checkpoint_path (str | Path):Modelin kaydedilecegi dosya yolu
        monitor (str): Degerlendirme metrigi        
        save_best_only (bool): Sadece en iyi degerlerin dondurulecegi
    
    Returns:
        model_checkpoint (tf.keras.callbacks): ModelCheckpoint sinifindan turetilen model kaydetme callback nesnesi
    """
    
    if checkpoint_path is None or not isinstance(checkpoint_path, (str, Path)):
        logging.warning("[WARNING] 'checkpoint_path' must be a string or Path")
    
    checkpoint_path = Path(checkpoint_path)
    
    if not isinstance(monitor, str):
        logging.warning("[WARNING] 'monitor' argument must be a string (like 'val_loss')")
        return None 
    
    if not isinstance(save_best_only, bool):
        logging.warning("[WARNING] 'save_best_only' argument must be a boolean")
        return None 
    
    if not isinstance(save_weights_only, bool):
        logging.warning("[WARNING] 'save_weights_only' argument must be a boolean")
        return None 
    
    try:
        model_checkpoint = ModelCheckpoint(
            checkpoint_path,
            save_weights_only = save_weights_only,
            monitor = monitor,
            save_best_only = save_best_only
        )
        logging.info("[INFO] 'model_checkpoint' instance implemented successfully")
        return model_checkpoint
    except Exception as err:
        logging.error(f"[ERR] 'model_checkpoint' instance could not be implemented: {err}")
        return None 
    
def build_model(pretrained_model,
                # resize_and_rescale, onceden scale edildi
                dropout_rate: float = 0.3,
                num_classes: int = 10):
    """ 
    Onceden egitilmis modeli kullanarak (transfer ogrenmesiyle) model egitimi gerceklestirir
    
    Arguments:
        pretrained_model (tf.keras.Model): Onceden egitilmis model nesnesi
        num_classes (int): Cikti katmani sayisi (default: 10)
        dropout_rate (float): Rastgele sonumlenecek noronlarin orani (default: 0.3)
     
    Returns:
        full_model (tf.keras.Model): Elde edilen model 

    """
    if pretrained_model is None:
        logging.warning("[WARNING] 'pretrained_model' cannot be None")
        return None
    
    if not isinstance(num_classes, int) or (num_classes <=0):
        logging.warning("[WARNING] 'num_classes' argument must be a positive integer")
        return None 
    
    if not isinstance(dropout_rate, float) or not (0 <dropout_rate < 1.0):
        logging.warning("[WARNING] 'dropout_rate' argument must be a float (between 0 and 1)")
        return None 
    
    if not hasattr(pretrained_model, 'input'):
        logging.warning("[WARNING] 'pretrained_model' must be have an 'input' attribute")
        return None 
    
    try:
        inputs = pretrained_model.input
        x =  pretrained_model.output 
        x = Dense(64, activation = 'relu')(x)
        x = Dropout(dropout_rate)(x)
        x = Dense(128, activation = 'relu')(x)
        x = Dropout(dropout_rate)(x)
        
        # cikti katmani => Tum katmanlar birbiriyle baglandi
        outputs= Dense(num_classes, activation = 'softmax')(x)
        
        full_model = Model(inputs = inputs, outputs = outputs)
        logging.info(f"[INFO] Model built successfully with {num_classes} classes.")
        return full_model
    
    except Exception as err:
        logging.error(f"[ERR] Model could not be built: {err}")
        return None 
        
def compile_model(model, 
                  learning_rate: int | float = 0.0001,
                  loss: str = 'categorical_crossentropy',
                  metrics: list = None):
    
    """ 
    Modelin derlenmesini gerceklestirir
    
    Arguments:
        model (tf.keras.Model):Derlenecek model
        learning_rate (float | int):Optimizer icin gerekli olan ogrenme orani (default: 0.0001)
        loss (str): Kayip degeri hesaplama yontemi (default: 'categorical_crossentropy')
        metrics (list): Degerlendirme metrigi listesi (default: ['accuracy'])
        
    Returns:
        model (tf.keras.Model): Derlenmis (compiled) model nesnesi
    """
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None")
        return None 
    
    if not isinstance(learning_rate, (int, float)) or (learning_rate <= 0):
        logging.warning("[WARNING] 'learning_rate' must be a positive number")
        return None
    
    if not isinstance(loss, str):
        logging.warning("[WARNING] 'loss' must be a string")
        return None 
    
    if metrics is None:
        metrics = ["accuracy"]
        
    if not hasattr(model, 'compile'):
        logging.warning("[WARNING] 'model' object must be have a 'compile' attribute")
        return None 
        
    try:
        optimizer = Adam(learning_rate = learning_rate)
        
        model.compile(
            optimizer = optimizer, 
            loss = loss,
            metrics = metrics
        )
        logging.info("[INFO] Model compiled successfully")
        return model 
    except Exception as err:
        logging.error(f"[ERR] Model could not be compiled: {err}")
        return None 
    
def train_model(model: tf.keras.Model,
                train_images: Iterator,
                steps_per_epoch: int,
                val_images: Iterator,
                validation_steps: int,
                epochs:int,
                callbacks_list: List[Callback]) -> tf.keras.callbacks.History:
    """ 
    Transfer ogrenmesiyle olusturulan modelin egitimini gerceklestirir
    
    Arguments:
        model (tf.keras.Model): Egitimi gerceklestirilecek compiled edilmis model
        train_images (Iterator): Egitimde kullanilacak olan gorsel generator nesnesi
        steps_per_epoch (int): Her epoch'ta gerceklestirilecek batch adim sayisi
        val_images (Iterator):Dogrulama verisi generator nesnesi
        validation_steps (int): Dogrulama adim sayisi
        epochs (int: Egitimdeki verinin bastan sona ne kadar gosterilecegi
        callbacks_list (list): Modelin asiri ogrenmesini ve kaydetmesini saglayan callback nesneleri
        
    Returns:
        history (tf.keras.callbacks.History): Egitim metriklerini iceren history nesnesi
    """
    
    if model is None or not isinstance(model, tf.keras.Model):
        logging.warning("[WARNIG] 'model' object must be non-None Model")
        return None 
    
    if train_images is None or not isinstance(train_images, Iterator):
        logging.warning("[WARNING] 'train_images' argument must be non-None Iterator instance")
        return None
    
    if val_images is None or not isinstance(val_images, Iterator):
        logging.warning("[WARNING] 'val_images' argument must be non-None Iterator instance")
        return None
    
    if not isinstance(validation_steps, int) or (validation_steps <= 0):
        logging.warning("[WARNING] 'validation_steps' argument must be a positive integer")
        return None 
    
    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' argument must be a positive integer")
        return None 
    
    if not isinstance(callbacks_list, list):
        logging.warning("[WARNING] 'callbacks' argument must be a list")
        return None 
    
    if not hasattr(model, 'fit'):
        logging.warning("[WARNING] 'model' object must be have a 'fit' attribute")
        return None 
    
    try:
        logging.info(f"[INFO] Training started for {epochs} epochs...")
        history = model.fit(
            train_images,
            steps_per_epoch = steps_per_epoch,
            validation_data = val_images,
            validation_steps = validation_steps,
            epochs = epochs,
            callbacks = callbacks_list
        ) 
        logging.info("[INFO] Model trained successfully")
        return history
    except Exception as err:
        logging.error(f"[ERR] Model could not be trained: {err}")
        return None


def evaluate_model(model:tf.keras.Model,
                   test_images: Iterator)->tuple:
    """ 
    Model degerlendirmesini gerceklestirir
    
    Arguments:
        model (tf.keras.Model): Degerlendirilmesi gerceklestirilecek model
        test_images (Iterator):Tahmin icin kullanilacak Iterator nesnesi
    Returns: 
        tuple: (loss, accuracy)
            * loss (float): Kayip degeri
            * accuracy (float): Dogruluk degeri
    """
    if model is None or not isinstance(model, tf.keras.Model):
        logging.warning("[WARNING] 'model' object must be a non-None Model")
        return None, None 
    
    if test_images is None or not isinstance(test_images, Iterator):
        logging.warning("[WARNING] 'test_images' must be non-None Iterator instance")
        return None, None 
    
    if not hasattr(model, 'evaluate'):
        logging.warning("[WARNING] 'model' object must be have a 'evaluate' attribute")
        return None , None
    try:
        loss, accuracy = model.evaluate(test_images, verbose = 1)
        logging.info(f"[INFO] Model evaluated successfully. Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
        return loss, accuracy
    except Exception as err:
        logging.error(f"[ERR] Model could not be evaluated: {err}")
        return None, None 
    
def visualize_metrics(history: tf.keras.callbacks.History, plot: bool = False):
    """ 
    History nesnesinde yer alan metriklerin gorsellestirmesini saglar
    
    Arguments:
        history (tf.keras.callbacks.History): Gorsellestirilecek metrikleri barindiran History nesnesi ornegi
        plot (bool):Gorsellestirme yapilip yapilmayacagi bilgisi
    
    Returns:
        Herhangi bir deger dondurmez
    """
    if history is None or not isinstance(history, tf.keras.callbacks.History):
        logging.warning("[WARNING] 'history' object must be non-None History instance")
        return 
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' must be a boolean")
        return 
    
    if not hasattr(history, 'history'):
        logging.warning("[WARNING] 'history' object must be have a 'history' attribute")
        return 
    
    try:
        if plot:
            plt.figure()
            plt.subplot(1, 2, 1)
            plt.plot(history.history['accuracy'], label = "Training Accuracy", marker = 'o', color = 'green', lw = 1.5)
            plt.plot(history.history['val_accuracy'], label = 'Validation Accuracy', marker = 'o', lw =1.5, color = 'mediumpurple')
            plt.title("Training and Validation Accuracy", fontsize = 14, fontweight = 'bold')
            plt.xlabel("Epoch")
            plt.ylabel("Accuracy")
            plt.grid(True)
            plt.legend()
            
            # Loss values
            
            plt.subplot(1, 2, 2)
            plt.plot(history.history['loss'], label = "Training Loss", marker = 'o', color = 'maroon', lw = 1.5)
            plt.plot(history.history['val_loss'], label = 'Validation Loss', marker = 'o', lw =1.5, color = 'blue')
            plt.title("Training and Validation Loss", fontsize = 14, fontweight = 'bold')
            plt.xlabel("Epoch")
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


def make_predict(model: tf.keras.Model,
                 test_images: Iterator,
                 train_images: Iterator)->list:
    
    """ 
    Egitilmis modeli kullanarak tahmin gerceklestirir.
    
    Arguments:
        model (tf.keras.Model):Egitilmis model
        test_images (Iterator): Test verisi generator nesnesi
        train_images (Iterator): Egitim verisi generator nesnesi
    
    Returns:
        pred_labels (list): Etiketli tahmin listesi
    
    """
    if model is None or not isinstance(model, tf.keras.Model):
        logging.warning("[WARNING] 'model' must be non-None Model instance")
        return [] 
    
    if test_images is None or not isinstance(test_images,Iterator):
        logging.warning("[WARNING] 'test_images' must be non-None Iterator instance")
        return [] 
    
    if train_images is None or not isinstance(train_images,Iterator):
        logging.warning("[WARNING] 'train_images' must be non-None Iterator instance")
        return [] 
    
    if not hasattr(model, 'predict'):
        logging.warning("[WARNING] 'model' object must be have a 'predict' attribute")
        return []  
    
    if not hasattr(train_images, 'class_indices'):
        logging.warning("[WARNING] 'train_images' must be have a 'class_indices' attribute")
        return [] 
    
    try:
        preds = model.predict(test_images)
        
        # En yuksek olasilikli sinifi dondurelim
        pred_indices = np.argmax(preds, axis  = 1)
        
        # Key-Value degerlerini ters cevirelim
        labels = {v : k for k, v in  train_images.class_indices.items()}
        
        pred_labels = [labels[k] for k in pred_indices]
        
        logging.info("[INFO] Predictions generated and mapped to labels.")
        return pred_labels
    except Exception as err:
        logging.error(f"[ERR] Prediction mapping failed: {err}")
        return []

def visualize_predictions(
    test_df: pd.DataFrame,
    pred_labels:list,
    ncols: int = 5,
    nrows:int= 3,
    num_samples: int = 10):
  
    """
    Tahmin performansini gorsellestirir. Dogru tahmin edilenleri yesil, 
    yanlis tahmin edilenleri kirmizi ile belirgin kilar

    Arguments:
        test_df (pd.DataFrame):Test veri seti
        pred_labels (list): Tahminde kullanilacak olan siniflarin tahmin etiketleri listesi
        num_samples (int):Gorsellestirilecek ornek sayisi (default 10)
        nrows (int): Satir sayisi
        ncols (int): Sutun sayisi 

    Returns:
        Herhangi bir deger dondurmemektedir
    """

    if test_df is None or not isinstance(test_df, pd.DataFrame):
        logging.warning("[WARNING] 'test_df' must be non-None Pandas DataFrame")
        return 
    
    if not isinstance(num_samples, int) or (num_samples <=0):
        logging.warning("[WARNING] 'num_samples' must be a positive integer")
        return 
    
    if not isinstance(ncols, int) or (ncols <=0):
        logging.warning("[WARNING] 'ncols' must be a positive integer")
        return 
    
    if not isinstance(nrows, int) or (nrows <=0):
        logging.warning("[WARNING] 'nrows' must be a positive integer")
        return 
    
    
    if pred_labels is None  or not isinstance(pred_labels, list):
        logging.warning("[WARNING] 'pred_labels' must be a non-None list")
        return 
    
    if len(pred_labels) == 0:
        return 
    
    # Random index secelim
    random_indices= np.random.randint(0, len(test_df), num_samples)
    
    plt.figure(figsize=(15, 8))
 
    for i, idx in enumerate(random_indices):
        plt.subplot(nrows, ncols , i + 1)
        
        img_path = test_df.filepath.iloc[idx]
        img = plt.imread(img_path)
        plt.imshow(img)
        
        true_label = test_df.label.iloc[idx]
        pred_label = pred_labels[idx]
        
        current_pred = pred_labels[idx]
        
        color= 'green' if true_label == current_pred else 'red'
        plt.title(f"True: {true_label}\nPred: {current_pred}", color=color, fontsize=10)
        plt.axis('off')
    plt.tight_layout()
    plt.show()
    

def get_classification_report(y_test: list, 
                              y_pred: list):
    """
    Siniflandirma raporunu getirir
    
    Arguments: 
        y_test: Gercek veriler
        y_pred: Tahmin edilen veriler
    
    Returns:    
        clf_report (str): Siniflandirma raporu

    """
    
    if y_test is None or not isinstance(y_test, list):
        logging.warning("[WARNING] 'y_test' must be non-None list")
        return None 
    
    if y_pred is None or not isinstance(y_pred, list):
        logging.warning("[WARNING] 'y_pred' must be non-None list")
        return None 
    
    try:
        clf_report = classification_report(y_test, y_pred)
        logging.info("[INFO] Classification report generated successfully")
        return clf_report
    except Exception as err:
        logging.error(f"[ERR] Classification report could not be generated: {err}")
        return None 


def save_images_and_report(history:tf.keras.callbacks.History,
                           clf_report: str,
                           save_path: str|Path,
                           save:bool = False):
    
    """ 
    Olusturulan Loss-Accuracy grafikleri ile Siniflandirma Raporunu ilgili yola kaydeder.
    
    Arguments:
        history (tf.keras.callbacks.History): Modelin history bilgisini tutan History nesnesi
        clf_report (str): Kaydedilecek siniflandirma raporu
        save_path (str | Path): Kaydedilecek dosya yolu
        save (bool): Kaydedilip kaydedilmecegi bilgisi
    
    Returns:
        Herhangi bir deger dondurmemektedir
    
    """
    if history is None or not isinstance(history, tf.keras.callbacks.History):
        logging.warning("[WARNING] 'history' object must be non-None History instance")
        return 
    
    if not isinstance(save_path, (str, Path)):
        logging.warning("[WARNING] 'save_path' must be a str or Path")
        return 
    
    if len(save_path)==0:
        logging.warning("[WARNING] 'save_path' cannot be None")
        return 
    
    if not isinstance(save, bool):
        logging.warning("[WARNING] 'save' argument must be a boolean")
        return 
    
    if not save:
        logging.info("[INFO] Saving is disabled (save=False).")
        return
    
    if clf_report is None:
        logging.warning("[WARNING] 'clf_report' cannot be None")
        return 
    
     
    try:
        # klasor yoksa olustur
        save_path.mkdir(parents = True, exist_ok = True)

        plot_filename  = save_path / 'training_metrics.png'
        
        plt.savefig(plot_filename)
        
        # Raporu kaydedelim
        
        report_filename = save_path / "transfer_learning_example_classification_report.txt"
        with open(report_filename, "w" ,encoding = 'utf-8') as file:
            file.write(clf_report)
        logging.info(f"[INFO] Report and plots saved successfully to {save_path}")
    except Exception as err:
        logging.error(f"[ERR] Saving failed: {err}")
        return 


def run_transfer_learning_pipeline():
    # 1.Load image df
    image_df = generate_image_df(folders_path="D:/Datasets/DrugVision/DataCombined")
    
    if image_df is None:
        logging.warning("[WARNING] 'imge_df' cannot be None. Pipeline failed!!!")
    
    # optional (Visualize some images)
    visualize_some_samples(image_df = image_df)

    # 2. Train and test split
    train_df, test_df = split_train_and_test_df(image_df= image_df)
    
    if train_df is None:
        logging.warning("[WARNING] 'train_df' cannot be None. Pipeline failed: !!!")
        return None 
    
    # 3. Create train generator and test generator
    train_generator, test_generator = create_generator()
    
    if train_generator is None:
        logging.warning("[WARNING] 'train_generator' cannot be None. Pipeline failed !!!")
        return None 
    
    # 4. Generate train and val images
    train_images, val_images = generate_train_and_val_images_with_flow(train_generator= train_generator,
                                                                       dataframe= train_df)
    
    if train_images is None:
        logging.warning("[WARNING] 'train_images' cannot be None. Pipeline failed !!!")
        return None 
    
    # 5. Generate test images 
    test_images = generate_test_images_with_flow(test_generator= test_generator,
                                                 dataframe= test_df)
    
    if test_images is None:
        logging.warning("[WARNING] 'test_images' cannot be None. Pipeline failed !!!")
        return None 
    
    
    # 6. Pretrained model
    pretrained_model = implement_pretrained_model()
    
    if pretrained_model is None:
        logging.warning("[WARNING] 'pretrained_model' cannot be None. Pipeline failed !!!")
        return None 
    
    # 7. Build model
    model = build_model(pretrained_model= pretrained_model)
    
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None. Pipeline failed !!!")
        return None 
    
    # 8. Compile model
    compiled_model = compile_model(model= model)
    
    if compiled_model is None:
        logging.warning("[WARNING] 'compiled_model' cannot be None. Pipeline failed !!!")
        return None 
    
    
    # callbacks
    
    early_stopping = setup_early_stopping()
    model_checkpoint = setup_model_checkpoint(checkpoint_path = CHECKPOINT_PATH)
    callbacks_list = [early_stopping, model_checkpoint]
    
    if early_stopping is None or model_checkpoint is None:
        logging.warning("[WARNING] 'early_stopping' or 'model_checkpoint' cannot be None. Pipeline failed !!!")
        return None 
    
    # 9. Train model
    history = train_model(model = compiled_model
                          ,train_images= train_images,
                          steps_per_epoch= len(train_images),
                          val_images= val_images,
                          validation_steps= len(val_images),
                          epochs= 10,
                          callbacks_list= callbacks_list
                          )
    
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None. Pipeline failed !!!")
        return None 
    
    
    # Make prediction
    pred_labels = make_predict(model = model, 
                               train_images= train_images,
                               test_images= test_images
                               )
    
    if not pred_labels:
        logging.warning("[WARNING] 'pred_labels' cannot be None or empty. Pipeline failed")
        return None 
    
    
    # 10 . Evaluate model
    ## 10.1. Loss and accuracy metrics
    loss, accuracy = evaluate_model(model = model,
                                    test_images= test_images)
    
    print(f"Loss: {loss:.4f}, Accuracy: {accuracy:.4f}")
    
    
    ## 10.2. Visualize metrics and predictions
    visualize_metrics(history= history, plot= True)
    
    visualize_predictions(test_df= test_df,
                          pred_labels= pred_labels,
                          num_samples= 10
                          )
    
    ## 10.3. classification report 
    y_test = list(test_df.label)
    clf_report = get_classification_report(y_test = y_test, y_pred = pred_labels)
    print(f"Classification Report:\n {clf_report}")
    
    save_images_and_report(
        history= history,
        clf_report= clf_report,
        save_path= REPORTS_PATH,
        save= True 
    )
if __name__ == '__main__':
    run_transfer_learning_pipeline()