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


#%% Data prerprocessing

