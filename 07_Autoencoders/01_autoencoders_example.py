""" Fashion MNIST veri seti kullanilarak oto-kodlayicilar (Autoencoders) mimarisi
insa edilecektir"""

#%% import requiered libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.datasets import fashion_mnist
from tensorflow.keras.models import Model 
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam 
from tensorflow.keras.callbacks import History

import tensorflow as tf
from skimage.metrics import structural_similarity as ssim 

import warnings
warnings.filterwarnings("ignore")

import logging 


#%% 1. Load dataset
def load_fashion_mnist()-> tuple[np.ndarray, np.ndarray]:
    
    """ Fashion MNIST veri setini yukler ve etiketleri (y) ihmal ederek yalnizca
    goruntu ozelliklerini (X) egitim ve test olarak dondurur 
    
    Returns:
        X_train (np.ndarray): 
            Egitim goruntulerinin  oznitelik dizisini doner. (60000, 28, 28) boyuta sahiptir
        
        X_test: (np.ndarray):
            Test goruntulerinin dizisini doner. (10000, 28, 28)
    """
    try:
        (X_train, _), (X_test, _) = fashion_mnist.load_data()
        logging.info("[INFO] The Fashion MNIST Dataset loaded successfully")
        return X_train, X_test 
    except Exception as err:
        logging.error(f"[ERR] The Fashion MNIST Dataset could not be loaded: {err}")
        return None, None 

def preprocess_feautures(X_train:np.ndarray,
                         X_test: np.ndarray,
                         plot:bool = False) -> tuple[np.ndarray, np.ndarray]:
    
    """ 
    Veri setinde yer alan oznitelik dizisini normallestirir (0-1 arasina)
    ve tek boyutlu hale getirir (28,28) => (784)
    Arguments:
        X_train: (np.ndarray)
            Veri on islemeden gecirilecek egitim oznitelik dizisi
        
        X_test: (np.ndarray):
            Veri on islemeden gecirilecek test oznitelik dizisi
        
        plot: (bool)
            Resim gorsellestirir
    Returns:
        X_train_processed: (np.ndarray)
            Veri on islemden gecmis egitim oznitelik dizisi
            
        X_test_processed: (np.ndarray)
            Veri on islemeden gecmis test onnitelik dizisi 
        
        
    """
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None")
        return None, None 
    
    if X_test is None:
        logging.warning("[WARNING] 'X_test' cannot be None")
        return None, None 
    
    if not isinstance(plot, bool):
        logging.warning("[WARNING] 'plot' must be a boolean")
        return None, None 
    
    try:
        X_train = X_train.astype("float32") / 255.0
        X_test = X_test.astype("float32") / 255.0
        
        
        # Gorsellestirme istersen:
        if plot: 
            plt.figure()
            for idx in range(4):
                plt.subplot(1, 4, idx+1)
                plt.imshow(X_train[idx], colormap = "gray")
                plt.axis("off")
                plt.show()
                plt.close()
        
        #Veriyi duzlestir
        X_train_processed = X_train.reshape(len(X_train), np.prod(X_train.shape[1:]))
        X_test_processed = X_test.reshape(len(X_test), np.prod(X_train.shape[1:]))
        logging.info("[INFO] Preprocessing completed successfully")
        return X_train_processed, X_test_processed

    except Exception as err:
        logging.error(f"[ERR] Proprocessing failed: {err}")
        return None, None



def build_encoder_and_decoder(# X_train_processed: np.ndarray,
                  input_dim: int|tuple,
                  encoding_dim: int = 64  
                  ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor] | tuple[None, None, None]:
    """ 
    Autoencoders icin gerekli olan encoder nesnesini uretir.
    
    Arguments:
    
        input_dim : int | tuple
            Ilk katmanin boyutu
    
        encoding_dim: int
            Verilerin indirgenecegi temsil boyutu (latent boyutu)
        
    Returns:
    
        input_image: tf.Tensor | tf.keras.KerasTensor
            Giris tensoru
            
        encoded_output: tf.Tensor | tf.keras.KerasTensor
            Autoencoder mimarisi icin gerekli olan encoder (kodlayici) nesnesinin son katmani (Latent tensoru)
        
        decoded_output: tf.Tensor | tf.keras.KerasTensor
        
            Autoencoder mimarisi icin gerekli olan decoder (kod cozucu) nesnesinin son katmani 
            (Yeniden yapilandirilmis goruntu tensoru)
            
            
    """
    #if X_train_processed is None or not isinstance(X_train_processed, np.ndarray):
        #logging.warning("[WARNING] 'X_train_processed' must be non-None NumPy array")
        #return None 
    
    if not isinstance(input_dim, int) or (input_dim <=0): #(int, tuple)):
        logging.warning("[WARNING] 'input_dim' must be a positive integer")
        return None,None, None
    
    if not isinstance(encoding_dim, int) or (encoding_dim <= 0) or (encoding_dim >= input_dim):
        logging.warning("[WARNING] 'encoding_dim' must be a positive integer and smaller than 'input_dim'")
        return None , None, None
    
    try:
        #Build Encoder block
        input_image = Input(shape = (input_dim, ), name = 'image_input') # girdi boyutu
        encoded = Dense(256, activation ='relu')(input_image) # ilk gizli katman, 256 noron icerir
        encoded = Dense(128, activation = 'relu')(encoded) # ikinci gizli katman, 128 noron icerir
        encoded_output = Dense(encoding_dim, activation = 'relu', name='latent_output')(encoded) # 64 boyuta indirger latent katmani gibi
        
        
        # Build decoder block
        decoded = Dense(128, activation = 'relu')(encoded_output)
        decoded = Dense(256, activation ='relu')(decoded)
        decoded_output = Dense(input_dim, activation = 'sigmoid', name='reconstruction_output')(decoded)

        
        logging.info("[INFO] Encoder and Decoder object built succesfully")
        return input_image, encoded_output, decoded_output  
    except Exception as err:
        logging.warning(f"[ERR] Encoder object could not be built: {err}")
        return None, None, None 

"""
def build_decoder(encoder: Model,
                  input_dim: (int | tuple)) -> Model | None:
    '''
    Autoencoder mimarisi icin gerekli olan decoder modelini olusturur.
     
    Arguments:
    
        input_dim: (int | tuple):
            Daha dusuk pikselle temsil edilen resmin (encode edilen) orijinal resme donusturulmesi icin gerekli boyut bilgisi
            
        encoder: (Model)
            Decoder nesnesini uretmek icin gerekli olan encoder modeli

    Returns:
        decoder: (Model)
            Autoencoder icin gerekli olan decoder modeli

    ''' 
    if encoder is None or not isinstance(encoder, Model):
        logging.warning("[WARNING] 'encoder' must be a non-None model")
        return None 
    
    if not isinstance(input_dim, (int, tuple)):
        logging.warning("[WARNING] 'input_dim' must be a tuple or integer")
        return None 
    
    try:
        decoder = Dense(128, activation = 'relu')(encoder)
        decoder = Dense(256, activation ='relu')(decoder)
        decoder = Dense(input_dim, activation = 'sigmoid')

        logging.info("[INFO] Decoder object built successfully")
        return decoder 
    except Exception as err:
        logging.error(f"[ERR] Decoder object could not be built: {err}")
        return None 
""" 

def setup_early_stopping(monitor: str = 'val_loss',
                         patience:int = 5,
                         restore_best_weights: bool = True):
    """Overfitting riskinin onune gecmek icin erken durdurma callback'ini olusturur """

    if not isinstance(monitor, str):
        logging.warning("[WARNING] 'monitor' must be a string (like 'val_accuracy, 'val_loss')")
        return None 
    
    if not isinstance(patience, int) or (patience <=0):
        logging.warning("[WARNING] 'patience' must be a positive integer")
        return None 
    
    if not isinstance(restore_best_weights, bool):
        logging.warning("[WARNING] 'restore_best_weights' must be a boolean")
        return None 
    
    try:
        early_stopping = EarlyStopping(
            monitor = monitor,
            patience = patience,
            restore_best_weights = restore_best_weights

        )
        logging.info("EarlyStopping callback successfully initialized.")
        return early_stopping
    except Exception as err:    
        logging.error(f"[ERR] An unexpected error occured: {err}")
        return None

def built_autoencoder(input_image: tf.Tensor, #|  tf.keras.KerasTensor,
                      decoded_output: tf.Tensor,
                      ) -> Model | None:#""" tf.keras.KerasTensor""") 
    
    """ 
    Autoencoder nesnesi uretir
    
    Arguments:
        input_image: (tf.Tensor) 
            Girdi tensoru 
        
        decoded_output: (tf.Tensor)
            Decoder (kod cozucu) bileseninin son katmani
        
        Returns:
            autoencoder: (Model)
                Autoencoder objesi 
    """
    
    if input_image is None or not tf.is_tensor(input_image):
        logging.warning("[WARNING] 'input_image' must be non-None valid Keras/Tf tensor")
        return None 
    
    if decoded_output is None or not tf.is_tensor(decoded_output):
        logging.warning("[WARNING] 'decoded_output' must be non-None valid Keras/Tf tensor")
        return None 
    
    try:
        autoencoder = Model(input_image, decoded_output)
        
        # compile autoencoder
        autoencoder.compile(
            optimizer = Adam(),
            loss= 'mse', # binary_crossentropy,
            
        )
        
        logging.info("[INFO] Autoencoder object built and compiled successfully")
        return autoencoder
    except Exception as err:
        logging.error(f"[ERR] Autoencoder object could not be built or compiled")
        return None
    
def train_autoencoder_model(autoencoder: Model,
                            X_train_processed: np.ndarray,
                            X_test_processed: np.ndarray,
                            validation_data: tuple,
                            callbacks_list :list = None,
                            batch_size: int = 64,
                            epochs:int = 50,
                            )-> History | None:
    """ 
    Autoencoder modelinin egitimini gerceklestirir
    
    Arguments:
        autoencoder :(Model)
            Egitimi gerceklestirilecek autoencoder modeli
        
        X_train_processed: (np.ndarray)
            Egitimde kullanilacak olan oznitelik dizisi
        
        X_test_processed: (np.ndarray)
            Dogrulama icin kullanilacak olan oznitelik dizisi
        
        validation_data : (tuple)
            Dogrulama seti
        
        batch_size : (int)
            Egitimdeki verilerin kacarli alinacagi
        
        epochs: (int)
            Veri setinin kac defa egitilecegi
            
        callbacks_list: list
            Asiri ogrenmeyi engellemek icin cagrilabilecek callback
            
        Returns:
            history: History
                Egitim geçmişini (loss, val_loss) iceren History objesi
    """
    
    if callbacks_list is None:
        callbacks_list = []
    
    if autoencoder is None or not isinstance(autoencoder , Model):
        logging.warning("[WARNING] 'autoencoder' must be non-None Autoencoder model")
        return None 
    
    if X_train_processed is None or not isinstance(X_train_processed, np.ndarray):
        logging.warning("[WARNING] 'X_train_processed' must be non-None NumPy array")
        return None
    
    if X_test_processed is None or not isinstance(X_test_processed, np.ndarray):
        logging.warning("[WARNING] 'X_test_processed'  must be non-None NumPy array")
        return None
    
    """
    if not isinstance(callbacks_list, list):
        logging.warning("[WARNING] 'callbacks' must be a list")
        return None"""
    
    if validation_data is None or not isinstance(validation_data, tuple):
        logging.warning("[WARNING] 'validation_data' must be non-None tuple")
        return None 
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None 
    
    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' must be a positive integer")
        return None 
    
    if not hasattr(autoencoder, 'fit'):
        logging.warning("[WARNING] 'autoencoder' argument must be have a 'fit' attribute")
        return None 
    
    try:
        history = autoencoder.fit(
            X_train_processed,
            X_train_processed,
            epochs = epochs,
            validation_data = validation_data ,# (X_test_processed, X_test_processed),
            verbose = 1,
            callbacks = callbacks_list
        ) 
        logging.info("[INFO] Autoencoder trained successfully")
        return history
    except Exception as err:
        logging.error(f"[ERR] Autoencoder could not be trained: {err}")
        return None   



def extract_encoder(input_image: tf.Tensor,
                    encoded: tf.Tensor) -> Model | None :
    
    """ 
    Autoencoder icin encoder objesini uretir
    
    Arguments:
        input_image: (tf.Tensor)
            Girdi verisidir
        
        encoded: (tf.Tensor)
            Encoder mimarisinin gizli gosterim Tensorudur (latent)
    
    Returns:
        encoder : (Model)
            Encoder nesnesi doner
    """
    
    if input_image is None or not tf.is_tensor(input_image):
        logging.warning("[WARNING] 'input_image' must be non-None Keras or Tensorflow Tensor")
        return None 
    
    if encoded is None or not tf.is_tensor(encoded):
        logging.warning("[WARNING] 'encoded' must be non-None Keras or Tensorflow Tensor")
        return None 
    
    
    try:
        encoder = Model(input_image, encoded)
        logging.info("[INFO] Encoder object extracted successfully")
        return encoder
    except Exception as err:
        logging.error(f"[ERR] Encoder extraction was failed")
        return None 
    


def extract_decoder(autoencoder:Model
                    ,encoding_dim: int = 64):
    """ 
    Autoencoder mimarisinde yer alan Decoder nesnesini cikartir
    
    Arguments:
        autoencoder: Model
            Autoencoder mimarisine sahip model
        
        encoding_dim: (int)
            Latent vektor boyutu
        
    Returns:
        decoder: (Model)
            Decoder mimarisine sahip model
    """ 
    if autoencoder is None or not isinstance(autoencoder, Model):
        logging.warning("[WARNING] 'autoencoder' object must be a non-None Autoencoder model")
        return None 
    
    if not isinstance(encoding_dim, int) or (encoding_dim <= 0):
        logging.warning("[WARNING] 'encoding_dim' must be a positive integer")
        return None 
    
    if not hasattr(autoencoder, "layers"):
        logging.warning("[WARNING] 'autoencoder' object must be have 'layers' attribute")
        return None 
    
    try:
        encoded_input = Input(shape = (encoding_dim, ))
        decoder_layer1 = autoencoder.layers[-3](encoded_input) # autoencoder'daki -3.katmandaki baglantiya ulasir 
        decoder_layer2 = autoencoder.layers[-2](decoder_layer1) 
        decoder_output = autoencoder.layers[-1](decoder_layer2)
        decoder = Model(encoded_input, decoder_output)
        logging.info("[INFO] Decoder object extracted successfully")
        return decoder 
    except Exception as err:
        logging.error(f"[ERR] Decoder object could not be extracted: {err}")
        return None
    

def generate_encoded_and_decoded_images(encoder: Model,
                                        decoder: Model,
                                        X_test_processed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ 
    
    Encode goruntuler ve decode edilmis goruntuleri olusturur
    
    Arguments:
        encoder: Model
            encoder objesi
        
        decoder: Model
            decoder objesi
            
        X_test_processed: np.ndarray
            Test veri seti oznitelikleri
    
    Returns:
        encoded_images: np.ndarray
            Encode edilmis resimler
        
        decoded_images:
            Decode edilmis resimler
    
    """
    if encoder is None or not isinstance(encoder, Model):
        logging.warning("[WARNING] 'encoder' must be a non-None Model")
        return None, None 
    
    if decoder is None or not isinstance(decoder, Model):
        logging.warning("[WARNING] 'decoder' must be a non-None Model")
        return None, None 
     
    if X_test_processed is None or not isinstance(X_test_processed, np.ndarray):
        logging.warning("[WARNING] 'X_test_processed' must be non-None NumPy array")
        return None, None 
    
    if not hasattr(decoder, 'predict') or not hasattr(encoder, 'predict'):
        logging.warning("[WARNING] 'decoder' and 'encoder' objects must be have a 'predict' attribute")
        return None, None 
    
    try:
        encoded_images = encoder.predict(X_test_processed)
        decoded_images = decoder.predict(encoded_images)
        
        logging.info("[INFO] 'encoded_images' and 'decoded_images' generated successfully")
        return encoded_images, decoded_images
    except Exception as err:
        logging.error(f"[ERR]'encoded_images' and 'decoded_images' generated failed: {err} ")
        return None, None 
     

def show_decoded_images(X_test_processed: np.ndarray,
                        decoded_images: np.ndarray,
                        num_images: int = 10):
     
    """ 
    Autoencoder mimarisiyle uretilen gorselleri gorsellestirir
     
    Arguments:
        X_test_processed: (np.ndarray)
            Gorsellestirilecek orijinal dizi
        
        decoded_images: (np.ndarray)
            Autoencoder ile olusturulan dizi
        
        num_images: (int)
            Gorsellestirilecek veri sayisi
     
    Returns:
        Herhangi bir veri dondurmez
    """
    if X_test_processed is None or not isinstance(X_test_processed, np.ndarray):
        logging.warning("[WARNING] 'X_test_processed' must be non-None NumPy array")
        return 
    
    if decoded_images is None or not isinstance(decoded_images, np.ndarray):
        logging.warning("[WARNING] 'decoded_images' must be non-None NumPy array")
        return
    
    if not isinstance(num_images, int) or (num_images <= 0):
        logging.warning("[WARNING] 'num_images' must be a positive integer")
        return None 
    
    try:
        plt.figure(figsize = (20, 4))
        for idx in range(num_images):
            # original images
            ax = plt.subplot(2, num_images, idx + 1)
            plt.imshow(X_test_processed[idx].reshape(28, 28),cmap = 'gray')
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            
            # decode edilmis goruntu
            ax = plt.subplot(2, num_images, idx + num_images + 1)
            plt.imshow(decoded_images[idx].reshape(28, 28), cmap = "gray") 
            ax.get_xaxis().set_visible(False)
            ax.get_yaxis().set_visible(False)
            
        plt.tight_layout()
        plt.show()
        plt.close()
    except Exception as err:
        logging.error(f"[ERR] Visualization failed: {err}")
        return 
    
def compute_ssim(original_img:np.ndarray,
                 reconstructed_img: np.ndarray,
                 num_images: int = 100):
    """Her iki goruntu arasinda SSIM skoru hesapla (0 – 1) arasinda
    
    Arguments:
        original_img: Veri setindeki orijinal goruntu
        
        reconstructed_img: Decoder tarafindan uretilen goruntu
        
        num_images: int
            Kac gorsel icin hesaplamanin gerceklestirilecegi
    
    Returns:
        ssim_scores: list
            structural_similarity ile hesaplanmis skorlar listesi
        
        
        avg_ssim: float 
            Uretilen benzerliklerin ortalama degeri
    """
    
    if original_img is None or not isinstance(original_img, np.ndarray):
        logging.warning("[WARNING] 'original_img' must be non-None NumPy array")
        return None, None 
    
    if reconstructed_img is None or not isinstance(reconstructed_img, np.ndarray):
        logging.warning("[WARNING] 'reconstructed_img' must be non-None NumPy array")
        return None, None
    
    if not isinstance(num_images, int) or (num_images <= 0):
        logging.warning("[WARNING] 'num_images' must be a positive integer")
        return None, None 
    
    N = min(num_images, len(original_img), len(reconstructed_img))
    ssim_scores = []
    
    try:
        for idx in range(N):
            original = original_img[idx].reshape(28, 28)
            reconstructed = reconstructed_img[idx].reshape(28, 28)
            
            # compute ssim score
            score = ssim(original, reconstructed, data_range= 1)
            ssim_scores.append(score)
        avg_ssim = np.mean(ssim_scores)
        logging.info(f"[INFO] SSIM computation successful. Average SSIM: {avg_ssim:.4f}")
        return ssim_scores, avg_ssim
    except Exception as err:
        logging.error(f"[ERR]SSIM computation failed: {err}")
        return None, None 
      


    

def run_autoencoder_pipeline():
    
    # 1. load dataset
    X_train, X_test = load_fashion_mnist() 

    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None. Pipeline failed!!!")
        return None 
    # 2. Preprocessed data 
    X_train_processed, X_test_processed = preprocess_feautures(X_train= X_train, X_test= X_test)
    
    if X_train_processed is None:
        logging.warning("[WARNING] 'X_train_processed' cannot be None. Pipeline failed!!!")
        return None 
    
    
    # 3. Build encoder and decoder
    input_image, encoded_output, decoded_output = build_encoder_and_decoder(input_dim = 784) # 784, X_train_processed.shape[1])
    
    if input_image is None:
        logging.warning("[WARNING] 'input_image' cannot be None. Pipeline failed!!!")
        return None 
    
    
    # define callbacks
    early_stopping = setup_early_stopping()
    callbacks_list = [early_stopping]
    # 4. build autoencoder
    autoencoder = built_autoencoder(
        input_image = input_image,
        decoded_output= decoded_output   
    )
    
    if autoencoder is None:
        logging.warning("[WARNING] 'autoencoder' cannot be None. Pipeline failed!!!")
        return None 
    
    # 5. Train encoder
    history = train_autoencoder_model(
        autoencoder= autoencoder,
        X_train_processed= X_train_processed,
        X_test_processed= X_test_processed,
        validation_data= (X_test_processed, X_test_processed),
        callbacks_list = callbacks_list
    )
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None. Pipeline failed!!!")
        return None 
    
    # extract encoder and decoder
    encoder = extract_encoder(input_image= input_image, encoded=encoded_output)
    if encoder is None:
        logging.warning("[WARNING] 'encoder' cannot be None. Pipeline failed!!!")
        return None 
    
    decoder = extract_decoder(autoencoder= autoencoder,
                              encoding_dim = 64)
    
    if decoder is None:
        logging.warning("[WARNING] 'decoder' cannot be None. Pipeline failed!!!")
        return None 
    
    encoded_images, decoded_images = generate_encoded_and_decoded_images(encoder= encoder,
                                                                         decoder= decoder,
                                                                         X_test_processed= X_test_processed)
    
    if encoded_images is None:
        logging.warning("[WARNING] 'encoded_images' cannot be None. Pipeline failed!!!")
        return None 
    
    # Show decoded images
    show_decoded_images(X_test_processed= X_test_processed,
                        decoded_images= decoded_images,
                        num_images = 10)
    
    
    # Evaluate metrics
    ssim_scores, avg_ssim = compute_ssim(original_img= X_test_processed,
                                        reconstructed_img=decoded_images,
                                        num_images= 10)
    
    
if __name__ == '__main__':
    run_autoencoder_pipeline()
    
    
    
        



        