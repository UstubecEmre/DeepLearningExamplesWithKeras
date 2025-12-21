""" 
IMDB veri seti uzerinde Transformers mimarisi gelistirilecektir.

"""
#%% import required libraries
import numpy as np
import pandas as pd 
import tensorflow as tf 
from tensorflow.keras import models, layers
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

import matplotlib.pyplot as plt 
import logging
logging.basicConfig(level=logging.INFO)

#%% Load dataset
def load_imdb_dataset(num_words:int = 10000):
    """ 
    IMDB veri setini en cok kullanilan kelime sayisiyla dondurur
    
    Arguments:
        num_words (int): Veri setinde en cok kullanilan kelime sayisi (default, 10000)
    
    Returns:
        X_train:
        y_train:
        X_test:
        y_test:
          
    """
    if not isinstance(num_words, int) or (num_words <=0):
        logging.warning("[WARNING] 'num_words' must be a positive integer")
        return None, None, None, None 
    
    try:
        (X_train, y_train), (X_test, y_test) = imdb.load_data(num_words = num_words)
        logging.info("[INFO] IMDB dataset loaded succesfully")
        return X_train, y_train, X_test, y_test 
    except Exception as err:
        logging.error(f"[ERR] IMDB dataset could not be loaded: {err}")
        return None, None, None, None 
    


#%% Preprocess features and targets
def preprocess_features(X_train:np.ndarray|list,
                        X_test:np.ndarray | list,
                        maxlen: int = 100):
    
    """ 
    Veri setinin oznitelik dizisinin kelimelerini esit boyuta getirir
    
    Arguments:
        X_train (np.ndarray | list): Egitim setinin oznitelik dizisi
        X_test (np.ndarray | list): Test setinin oznitelik dizisi
        maxlen (int): Her kelimenin esitlenecegi boyut bilgisi
    
    Returns:
        X_train_padded (np.ndarray): Kelime uzunlugu esitlenmis egitim seti oznitelikleri
        X_test_padded (np.ndarray): Kelime uzunlugu esitlenmis test seti oznitelikleri
    
    """
    
    if X_train is None or not isinstance(X_train, (list, np.ndarray)):
        logging.warning("[WARNING] 'X_train' must be non-None NumPy array or list")
        return None, None
    
    if X_test is None or not isinstance(X_test, (np.ndarray, list)):
        logging.warning("[WARNING] 'X_test' must be non-None NumPy array or list")
        return None, None
    
    if not isinstance(maxlen, int) or (maxlen <=0):
        logging.warning("[WARNING] 'maxlen' must be a positive integer")
        return None, None
    
    try:
        X_train_padded = pad_sequences(X_train, maxlen = maxlen)
        X_test_padded = pad_sequences(X_test, maxlen = maxlen)
        
        logging.info("[INFO] Features padded successfully")
        return X_train_padded, X_test_padded
    
    except Exception as err:
        logging.error(f"[ERR] Features could not be padded: {err}")
        return None, None 
    
def find_reverse_word_index(dataset):
    """ 
    Verilen veri setinin get_word_index() ozelligini kullanarak sayisal haldeki sozcuklerin
    geriye donusumunu gerceklestirir.
    
    Arguments:
        dataset: Sayisal hale getirilmis kelimelere sahip veri seti (Ornegin, IMDB)
        
    Returns:
        reverse_word_index: Tag'leri atanmis kelimeleri ve indexlerini dondurur
    """
    if dataset is None:
        logging.warning("[WARNING] Dataset cannot be None")
        return None
    
    if not hasattr(dataset,"get_word_index"):
        logging.warning("[WARNING] 'dataset' must be have a 'get_word_index' attribute")
        return None 
    
    try:
        word_index = dataset.get_word_index() # kelime indexlerini alalim
        reverse_word_index = {index + 3: word for word, index in word_index.items()}
        reverse_word_index[0] = "<PAD>" # PAD ile eslestir
        reverse_word_index[1] = "<START>"
        reverse_word_index[2] = "<UNK>"
        reverse_word_index[3] = "<UNUSED>"
        logging.info("[INFO]")
        return reverse_word_index
    except Exception as err:
        logging.error(f"[ERR] Processed failed: {err}")
        return None 
    
def decode_review(reverse_word_index, encoded_review):
    """ 
    Sayisallastirilmis kelimelerin orijinal halini geri dondurur
    
    Arguments:
        reverse_word_index: Tag'lere ayrilmis kelime ve index bilgisi
        encode_review: Geri donusturulecek olan metin
        
    Returns:
        decoded_review: Sayisaldan kelimeye donusturulmus yorum
    """
    
    if reverse_word_index is None:
        logging.warning("[WARNING] 'reverse_word_index' cannot be None")
        return None
    
    if encoded_review is None:
        logging.warning("[WARNING] 'encoded_review' cannot be None")
        return None 
    
    try:
        decoded_review = " ".join([reverse_word_index.get(i, "?") for i in encoded_review]) # her sayiyi kelimeye cevir
        return decoded_review
    
    except Exception as err:
        logging.error(f"[ERR] Decode operations failed: {err}")
        return None     


""" 
Example:
random_indices = np.random.choice(len(X_train), size = 3, replace = False)
for i in random_indices:
    print(f"Review: {decode_review(X_train[i])}")
    print(f"Title: {y_train[i]}")
    print()
"""










#%% Build model






#%% Train model






#%% Test model

