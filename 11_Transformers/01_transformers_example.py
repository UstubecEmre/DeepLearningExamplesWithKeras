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


from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

import matplotlib.pyplot as plt 
import logging
logging.basicConfig(level=logging.INFO)

from pathlib import Path 
import os 

#%% 
import os 
PROJECT_ROOT = Path(__file__).resolve().parent.parent # KERASDERINOGRENME
MODELS_PATH = PROJECT_ROOT / "models"
REPORTS_PATH = PROJECT_ROOT / 'reports'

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
class TransformerBlock(layers.Layer):
    def __init__(self, embed_size, num_heads, dropout_rate):
        """ 
        Layer sinifindan kalitim alan TransformerBlock sinifinin 
        initializer (constructor) methodudur.
        
        Arguments:
            embed_size: Girdi vektorunun boyutu
            num_heads: Dikkat mekanizmasi (attention) icin gerekli coklu baslik sayisi
            dropout_rate: Dropout katmanlari icin gerekli oran 
        """
        super(TransformerBlock, self).__init__()
        
        # Dikkat mekanizmasini olustur
        self.attention = layers.MultiHeadAttention(num_heads = num_heads,
                                                   key_dim = embed_size)
        
        # Normalizasyon katmanlari ekleyelim => Daha hizli ogrenir
        self.norm1 = layers.LayerNormalization(epsilon = 1e-6)
        self.norm2 = layers.LayerNormalization(epsilon = 1e-6)
        
        # Feed forward katmani ekleyelim
        self.feed_forward = models.Sequential(
            [
                # Girdi katmani
                layers.Dense(embed_size * 4, activation = 'relu'),
                # Cikti katmani
                layers.Dense(embed_size) # 
            ]
        )
        # Dropout layer 
        self.dropout1 = layers.Dropout(dropout_rate)
        self.dropout2 = layers.Dropout(dropout_rate)

    def call(self, x, training):
        """ 
        Dikkat mekanizmasini uygular
            
        Arguments:
            x: Girdi verileri
            training: Egitim durumu
                
        Returns:
            transformer_block: Birbirine baglanmis katmanlari getirir
        """
        # Katmanlari birbirine baglayalim
        attention = self.attention(x, x)
        x = self.norm1(x + self.dropout1(attention, training = training))
        feed_forward = self.feed_forward(x)
        transformer_block = self.norm2(x + self.dropout2(feed_forward, training = training)) 
        
        return transformer_block
        

# Transformer model
class TransformerModel(models.Model):
    # constructor method
    def __init__(self, num_layers, embed_size, num_heads, input_dim, output_dim, dropout_rate):
        """ 
        Transformer modelinin baslatici fonksiyonudur
        
        Arguments:
            num_layers: Katman sayisi
            embed_size : Girdi vektoru boyutu
            num_heads: Multi-attention mekanizmasi icin gerekli baslik sayisi
            input_dim: Girdi vektorunun boyutu
            output_dim: Cikti vektorunun boyutu
            dropout_rate: Dropout katmani icin gerekli rastgele sonumlenecek noron orani
        
        Returns:
            transformer_model: Transformer model
        """
        super(TransformerModel, self).__init__()
        
        # Embedding katmani
        self.embedding = layers.Embedding(input_dim = input_dim, output_dim = embed_size)
        
        # Transformer bloklari olusturalim
        self.tranformer_blocks = [TransformerBlock(embed_size = embed_size, num_heads = num_heads, dropout_rate = dropout_rate) for _ in range(num_layers)]
        
        # GlobalAveragePooling tanimlayalim
        self.global_avg_pooling = layers.GlobalAveragePooling1D()
        
        # Dropout katmanini tanimlayalim
        self.dropout = layers.Dropout(dropout_rate)
        
        # Fully-connected layer tanimlayalim
        self.fc = layers.Dense(output_dim, activation = 'sigmoid')
    
    
    def call(self, x, training):
        """ 
        Fonksiyon cagrildiginda gerceklesecek islemi ifade eder.
        Katmanlari birbirine baglamaktadir.
        
        Arguments:
            x: Girdi verisi
            training: Egitim bilgisi
        
        """
        x = self.embedding(x)
        for transformer in self.tranformer_blocks:
            x = transformer(x, training)
        
        x = self.global_avg_pooling(x)
        x = self.dropout(x, training= training)
        transformer_model = self.fc(x)
        return transformer_model


#%% Train model
def compile_transformer_model(transformer_model,
                            maxlen:int = 200):
    """ 
    Transformer modelin egitimini gerceklestirir
    
    Arguments:
        transformer_model: Egitilecek olan model
        maxlen (int): Maksimum kelime uzunlugu

    Returns:
        transformer_model: Derlenmis Transformer modeli    
    """  
    if transformer_model is None:
        logging.warning("[WARNING] 'transformer_model' cannot be None")
        return None 
    
    if not isinstance(maxlen, int) or (maxlen <= 0):
        logging.warning("[WARNING] 'maxlen' must be a positive integer")
        return None 

    
    if not hasattr(transformer_model, 'build'):
        logging.warning("[WARNING] 'transformer_model' must to have a 'build' attribute")
        return None


    try:
        transformer_model.build(input_shape = (None, maxlen))
        
        # compile model 
        transformer_model.compile(
            optimizer = "adam",
            loss = 'binary_crossentropy',
            metrics = ['accuracy']
        )
        logging.info("[INFO] Model compiled and summary generated.")
        transformer_model.summary()
        return transformer_model
    except Exception as err:
        logging.error(f"[ERR] Transformer model could not be compiled: {err}")
        return None 
    
    
def setup_early_stoppping(monitor: str = 'val_loss',
                          patience:int = 3,
                          restore_best_weights: bool = False):
    
    """ 
    Erken durdurma callback'ini tanimlar.
    
    Argument:
        monitor (str): Degerlendirme metrigi (default, 'val_loss')
        patience (int): Kac adimda iyilesme olmazsa duracagi bilgisi
        restore_best_weights (bool): En iyi agirliklari kaydetsin mi bilgisi
    
    Returns:
        early_stopping (tf.keras.callbacks): EarlyStopping callback'inden turemis nesne
    
    """
    
    
    if not isinstance(monitor, str):
        logging.warning("[WARNING] 'monitor' must be a string")
        return None 
    
    if not isinstance(patience, int) or (patience <= 0):
        logging.warning("[WARNING] 'patience' must be a positive integer")
        return None 
    
    if not isinstance(restore_best_weights, bool):
        logging.warning("[WARNING] 'restore_best_weights' must be a boolean")
        return None 
   
    try:
        early_stopping = EarlyStopping(
            monitor = monitor,
            patience=  patience,
            restore_best_weights = restore_best_weights
        )
        logging.info("[INFO] 'early_stopping' instance created successfully")
        return early_stopping
    
    except Exception as err:
        logging.error(f"[ERR] 'early_stopping' instance could not be created: {err}")
        return None 


def setup_model_checkpoint(filepath: str | Path,
                           monitor: str = 'val_loss',
                           save_best_only: bool = True):
                           #save_weights_only: bool = False):
    """ 
    En iyi modeli kaydetmeyi saglar
    
    Arguments:
        filepath (str | Path): Modelin kaydedilecegi dosya yolu
        monitor (str) : Degerlendirme metrigi
        save_best_only (bool): En iyi modelin kaydedilip kaydedilmeyecegi
        save_weights_only (bool): En iyi agirliklarin kaydedilip kaydedilmeyecegi
        
    Returns:
        model_checkpoint (tf.keras.callbacks): En iyi modeli kaydeder 

    """
    if not isinstance(filepath, (str, Path)):
        logging.warning("[WARNING] 'filepath' must be a string or Path")
        return None 
    
    if not isinstance(monitor, str):
        logging.warning("[WARNING] 'monitor' must be a string")
        return None 
    
    
    if not isinstance(save_best_only, bool):
        logging.warning("[WARNING] 'save_best_only' must be a boolean")
        return None 
   
    """
    if not isinstance(save_weights_only, bool):
        logging.warning("[WARNING] 'save_weights_only' must be a boolean")
        return None """
    # filepath = Path(filepath)
    
    try:
        model_checkpoint = ModelCheckpoint(
            filepath = str(filepath),
            monitor = monitor,
            save_best_only = save_best_only
            # save_weights_only = save_weights_only
        )
        
        logging.info("[INFO] 'model_checkpoint' instance created succesfully")
        return model_checkpoint
    
    except Exception as err:
        logging.error(f"[ERR] 'model_checkpoint' could not be created: {err}")
        return None 
    
def train_transformer_model(transformer_model,
                            X_train_padded: np.ndarray,
                            y_train : np.ndarray | list,
                            validation_data : tuple,
                            callbacks_list: list,
                            epochs: int = 5,
                            batch_size : int = 256
                             ):
    """ 
    Derlenmis modelin egitimini gerceklestirir.
    
    Arguments:
        compiled_model: Derlenmis model
        X_train_padded (np.ndarray): Kelime uzunlugu esitlenmis egitim seti oznitelik dizisi
        y_train (np.ndarray |list): Egitim seti hedef degisken dizisi
        validation_data (tuple): Dogrulama seti (ornegin (X_test_padded, y_test))
        epochs: Egitim dongu sayisi
        batch_size: Girdilerin kacarli islenecegi bilgisi
        callbacks_list (list): Callback listesi
        
    Returns:
        history: Egitilmis model
    """
    
    if transformer_model is None:
        logging.warning("[WARNING] 'compiled_model' cannot be None")
    
    if X_train_padded is None or not isinstance(X_train_padded, np.ndarray):
        logging.warning("[WARNING] 'X_train_padded' must be non-None NumPy array")
        return None 
    
    if y_train is None or not isinstance(y_train, np.ndarray):
        logging.warning("[WARNING] 'y_train' must be non-None NumPy array or list")
        return None 
    
    if not isinstance(callbacks_list, list):
        logging.warning("[WARNING] 'callback_list' must be a list")
        return None 
    
    if not isinstance(validation_data, tuple) or len(validation_data) != 2:
        logging.warning("[WARNING] 'validation_data' must be a tuple (like (X_test_padded, y_test))")
        return None 
    
    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' must be a positive integer")
        return None  
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None  
    
    if not hasattr(transformer_model, 'fit'):
        logging.warning("[WARNING] 'compiled_model' must be have a 'fit' attribute")
        return None 
    
    try:
        history = transformer_model.fit(X_train_padded,
                                     y_train,
                                     epochs = epochs,
                                     batch_size = batch_size,
                                     validation_data = validation_data,
                                     callbacks = callbacks_list)
        
        logging.info("[INFO] Model trained successfully")
        return history 
    except Exception as err:
        logging.error(f"[ERR] Model could not be trained: {err}")
        return None 

#%% Test model
def evaluate_model(history,
                   plot:bool = False,
                   save_fig: bool = False):
    
    """ 
    Egitilen modelde tutulan kayip ve dogruluk degerlerinin gorsellestirilmesini saglar
    
    Arguments:
        history (tf.keras.callbacks.History): Kayip ve dogruluk degerini tutan egitilmis model
        plot (bool): Gorsellestirmek istenip istenmedigi
        
    Returns:
        Herhangi bir deger dondurmeyecektir
    """
    
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None")
        return 
    
    if not isinstance(save_fig, bool):
        logging.warning("[WARNING] 'save_fig' must be a boolean")
        return 
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' must be a boolean")
        return 
    
    if not hasattr(history, 'history'):
        logging.warning("[WARNING] 'history' object must be have a 'history' attribute")
        return
    
    try:
        if plot or save_fig:
            
            # Loss values
            plt.figure(figsize= (12, 5))
            plt.subplot(1, 2, 1)
            plt.plot(history.history['loss'], marker = "o", lw = 1.5, color = "teal")
            plt.plot(history.history['val_loss'], marker = "o", lw = 1.5, color = "yellow")
            plt.title("Training and Validation Loss", fontsize= 14, fontweight = 'bold')
            plt.xlabel("Epochs", fontweight  = 'bold', fontsize = 12)
            plt.ylabel("Loss", fontweight = 'bold', fontsize = 12)
            plt.legend()
            plt.grid(True)
            
            # Accuracy values
            plt.subplot(1, 2, 2)
            plt.plot(history.history['accuracy'], marker = "o", lw = 1.5, color = "green")
            plt.plot(history.history['val_accuracy'], marker = "o", lw = 1.5, color = "#1f77b4")
            plt.title("Training and Validation Accuracy", fontsize= 14, fontweight = 'bold')
            plt.xlabel("Epochs", fontweight  = 'bold', fontsize = 12)
            plt.ylabel("Accuracy", fontweight = 'bold', fontsize = 12)
            plt.legend()
            plt.grid(True)
            
            plt.tight_layout()
            
            # if save_fig True
            
            if save_fig:
                save_path = REPORTS_PATH / "transformer_training_results.png"
                plt.savefig(save_path)
                logging.info(f"[INFO] Plot saved to {save_path}")
            
            # if plot => True 
            if plot:
                plt.show()
            
            plt.close()
            
        else:
            logging.warning("[WARNING] If you want to visualize or save, you should change 'plot' argument to 'True'")
            return 
    except Exception as err:
        logging.error(f"[ERR] Visualization / Saving failed: {err}")
        return  
    

def predict_sentiment(model,
                      text,
                      word_index,
                      maxlen):
    """ 
    Duygu analizi sonucunu dondurur
    Arguments:
        model: Egitilmis model
        text: Olumlu mu olumsuz mu durumu tahmin edilecek girdi
        word_index: Kelime indexi
        maxlen: Maksimum kelime boyutu
    
    Returns:
        sentiment_score: Duygu skoru
    """         
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None")
        return None 
    
    if text is None:
        logging.warning("[WARNING] 'text' cannot be None")
        return None 
    
    if word_index is None:
        logging.warning("[WARNING] 'word_index' cannot be None")
        return None 
    
    
     
    if not isinstance(maxlen, int) or (maxlen <= 0):
        logging.warning("[WARNING] 'maxlen' must be a positive integer")
        return None 
    
    if not hasattr(model, 'predict'):
        logging.warning("[WARNING] 'model' object must be have a 'predict' attribute")
        return None 
     
    try:
        encoded_text = [word_index.get(word, 0) for word in text.lower().split()] # kelimeleri sayiya cevir
        padded_text = pad_sequences([encoded_text], maxlen = maxlen ) # padding uygula
        prediction = model.predict(padded_text) # model ile tahmin yap
        sentiment_score = prediction[0][0]        
        
        if sentiment_score is not None:
            label = "Positive :)" if sentiment_score > 0.5 else "Negative :("
            logging.info(f"Text: {text} | Result: {label} | Score: {sentiment_score:.4f}")
            return sentiment_score
    except Exception as err:
        logging.error(f"[ERR] Sentiment prediction failed: {err}")
        return None 
    
    
def run_transformer_pipeline():
    
    # 1. Load dataset
    X_train, y_train, X_test, y_test = load_imdb_dataset(num_words= 10000)
    
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None. Pipeline failed:(")
        return None 
    
    # 2. Processed data
    X_train_padded, X_test_padded = preprocess_features(X_train = X_train, X_test= X_test)
    
    if X_train_padded is None:
        logging.warning("[WARNING] 'X_train_padded' cannot be None. Pipeline failed:(")
        return None 
    
    # 3. Define transformer model
    transformer_model = TransformerModel(num_layers= 2,
                                         embed_size= 64,
                                         num_heads= 8,
                                         input_dim = 10000,
                                         output_dim= 1,
                                         dropout_rate= 0.2)
    
    if transformer_model is None:
        logging.warning("[WARNING] 'transformer_model' cannot be None. Pipeline failed:(")
        return None 
    
    # 4. Build and compile model
    tranformer_model = compile_transformer_model(transformer_model= transformer_model,
                                                 maxlen= 200
                                                )
    
    
    early_stopping = setup_early_stoppping()
    checkpoint_file_path = MODELS_PATH / 'transformer_checkpoint.keras'
    model_checkpoint = setup_model_checkpoint(filepath= checkpoint_file_path)
    
    callbacks_list= [early_stopping, model_checkpoint]
    # 5. Train model
    history = train_transformer_model(transformer_model= transformer_model,
                                      X_train_padded=X_train_padded,
                                      y_train=y_train,
                                      validation_data=(X_test_padded, y_test),
                                      callbacks_list= callbacks_list)
    
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None. Pipeline failed:(")
        return None 
    
    
    # 6. Save Model
    model_save_path = MODELS_PATH / "transformer_imdb_model.keras"
    MODELS_PATH.mkdir(parents= True, exist_ok= True )
        
    # kaydedelim
    transformer_model.save(model_save_path)
    logging.info(f"[INFO] Model saved successfully to: {model_save_path}")
    
    # 7. Evaluate and predict
    evaluate_model(history= history, plot = True, save_fig= True)
    
    # Ornek tahminleme gerceklestir
    word_index = imdb.get_word_index()
    predict_sentiment(transformer_model, "This movie was amazing and I loved it", word_index, maxlen=100)
    
if __name__ == '__main__':
    run_transformer_pipeline()