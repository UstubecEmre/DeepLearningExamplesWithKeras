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

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report


import warnings
warnings.filterwarnings("ignore")


#%% Build fileimage, imagedf
# d:\Datasets\DrugVision\DataCombined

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
        image_df: pd.DataFrame
            Egitim ve test verisine bolunecek Pandas DataFrame
        
        test_size: float
            Test seti orani
        
        random_state: int
            Rastgelelik 
        
    Returns:
        train_df: pd.DataFrame
            Egitim DataFrame'i
        
        test_df: pd.DataFrame
            Test DataFrame'i
    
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
        validation_split: float
            Ayrilacak validasyon setinin orani
    
    Returns:
        train_generator:
            Egitim icin gerekli ImageDataGenerator nesnesi
        
        test_generator: 
            Test icin gerekli ImageDataGenerator nesnesi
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
        train_generator:
            train_generator nesnesi
        
        dataframe: pd.DataFrame
            Kullanilacak olan Pandas DataFrame'i
    
        x_col: str 
            Veri setinde yer alan oznitelik degiskeninin sutun adi
            
        y_col: str
            Veri setinde yer alan hedef degisken sutununun ismi
        
        target_size: tuple
            MobileNetV2 icin gerekli olan hedef degisken boyutu
        
        batch_size: int
            Verilerin kacarli kacarli alianacagi bilgisi
        
        seed: int
            Rastgelelik tohumu sayisi
        
    Returns:
        train_images: DataFrameIterator
            Egitim seti gorselleri
        
        val_images: DataFrameIterator
            Dogrulama seti gorselleri
        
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
                              ):# -> DataFrameIterator:
    """ 
    Test generator kullanilarak egitim ve dogrulama gorselleri uretilir
    
    Arguments:
        test_generator:
            train_generator nesnesi
        
        dataframe: pd.DataFrame
            Kullanilacak olan Pandas DataFrame'i
    
        x_col: str 
            Veri setinde yer alan oznitelik degiskeninin sutun adi
            
        y_col: str
            Veri setinde yer alan hedef degisken sutununun ismi
        
        target_size: tuple
            MobileNetV2 icin gerekli olan hedef degisken boyutu
        
        batch_size: int
            Verilerin kacarli kacarli alianacagi bilgisi
        
        seed: int
            Rastgelelik tohumu sayisi
        
    Returns:
        test_images: DataFrameIterator
            Test seti gorselleri

        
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
    
    Returns:
        resize_and_rescale:
            Veri on isleme pipeline'ini dondurur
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



def pretrained_model(input_shape: tuple = (224, 224, 3)):
    
    """ 
    MobileNetV2 modeli kullanilarak onceden egitilmis modelin son katmanlari return eder
    
    Arguments:
        input_shape: tuple
            MobileNetV2 boyutuna sahip olmasi beklenen girdi dizisi
    
    Returns:
        pretrained_model:
            MobileNetV2 ile egitilmis model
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
        monitor: str
            Degerlendirme metrigi
        
        patience: str
            Degerlendirme metriginde dikkate alinacak adim sayisi
        
        restore_best_weights: bool
            Sadece en iyi agirliklarini dondur
        
    Returns:
        early_stopping:
            EarlyStopping'den turetilen erken durdurma callback nesnesi
    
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
    
        checkpoint_path: str | Path
            Modelin kaydedilecegi dosya yolu
        
        monitor: str
            Degerlendirme metrigi        
        
        save_best_only: bool
            Sadece en iyi degerlerin dondurulecegi
    
    Returns:
        model_checkpoint:
            ModelCheckpoint sinifindan turetilen model kaydetme callback nesnesi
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
                dropout_rate: float,
                num_classes: int = 10):
    """ 
    Onceden egitilmis modeli kullanarak (transfer ogrenmesiyle) model egitimi gerceklestirir
    
    Arguments:
        pretrained_model:
            Onceden egitilmis model nesnesi
        
        num_classes:
            Cikti katmani sayisi
        
        dropout_rate: float
            Rastgele sonumlenecek noronlarin orani
     
    Returns:
        full_model:
            Elde edilen model 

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
         