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
    


#%% Data prerprocessing

