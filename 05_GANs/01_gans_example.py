""" 
MNIST veri seti üzerinde GANs (Generative Adversarial Networks - Cekismeli Sinir Aglari)
mimarisini insa edecegiz.
"""

#%% 1. import required libraries
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.datasets import mnist
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LeakyReLU # Olu noron sorununun onune gecer, ReLU gibi negatifleri goz ardi etmez
from tensorflow.keras.layers import Dense, Flatten, Reshape, Conv2D, Conv2DTranspose, BatchNormalization
from tensorflow.keras.optimizers import Adam

from tqdm import tqdm # for dongusune ilerleme sayaci ekleme
import warnings 
warnings.filterwarnings("ignore")

import logging 

#%% 2. Load dataset from sklearn
def load_mnist() -> np.ndarray:
    """ 
    MNIST veri setini yukler
    
    Arguments:
        Herhangi bir girdi degeri almaz.
    
    Returns:
        X_train: np.ndarray, Egitim icin kullanilacak olan veri setini dondurur
    """
    try:
        (X_train, _), (_, _) = mnist.load_data() # (X_train, y_train), (X_test, y_test)
        logging.info("[INFO] MNIST dataset loaded succesfully")
        return X_train 
    except Exception as err:
        logging.error(f"[ERR] MNIST dataset could not be loaded: {err}")
        return None         

#%% 3. Preprocessing

def preprocess_data(X_train: np.ndarray):
    """ 
    Veri setinde yer alan gorselleri normalize eder [-1, 1] . 
    Keras icin gerekli olan girdi formatina uygun hale getirir
    
    Arguments:
        X_train: np.ndarray, Onislemden gecirilecek olan girdi icin gerekli olan NumPy arrayi
    
    Returns:
        X_train_preprocessed: np.ndarray, Normalize edilmis, uygun giris formatina getirilmis NumPy arrayi
    """
    
    if X_train is None or not isinstance(X_train, np.ndarray):
        logging.warning("[WARNING] 'X_train' argument must be non-None NumPy array")
        return None 
    
    try:
        #apply normalization [-1, 1] arasina donusturur
        X_train = (X_train.astype(np.float32) - 127.5) / 127.5 
        
        # adjust the dimensions Kanal boyutu ekler => (28, 28) -> (28, 28, 1)
        X_train_preprocessed = np.expand_dims(X_train, -1)
        logging.info("[INFO] Data normalized to [-1, 1] and dimension adjusted")
        return X_train_preprocessed
    except Exception as err:
        logging.error(f"[ERR] Preprocessing operations failed: {err}")
        return None 
    
    
#%%  4. Create Discriminator and Generator
def build_discriminator(
                    alpha:float = 0.2,
                    kernel_size: int = 3,
                    strides: int = 2,
                    padding:str = "same",
                    input_shape: tuple = (28, 28, 1)):
    
    if not isinstance(input_shape, tuple):
        logging.warning("[WARNING] 'input_shape' must be a tuple")
        return None 
     
    
    if not isinstance(alpha, float) or (alpha <=0):
        logging.warning("[WARNING] 'alpha' must be a positive float")
        return None
    
    if not isinstance(kernel_size, int) or (kernel_size <=0):
        logging.warning("[WARNING] 'kernel_size' must be a positive integer")
        return None 
    
    if not isinstance(strides, int) or (strides <=0):
        logging.warning("[WARNING] 'strides' must be a positive integer")
        return None 
    
    if not isinstance(padding, str):
        logging.warning("[WARNING] 'padding' argument must be a string. ('max', 'same')")
        return None 
    try:
        model = Sequential()
    #Conv2D
        model.add(Conv2D(64, kernel_size = kernel_size, strides = strides, padding = 'same', input_shape = input_shape))
    # add LeakyReLU
        model.add(LeakyReLU(alpha = alpha))
    # Conv2D
        model.add(Conv2D(64, kernel_size = kernel_size, strides = strides, padding = padding))
 
    # add LeakyReLU
        model.add(LeakyReLU(alpha = alpha))    
    # Flatten
        model.add(Flatten())
        
    # Output layer
        model.add(Dense(1, activation = "sigmoid"))# output layer
    # compile
        model.compile(
            loss = "binary_crossentropy",
            optimizer = Adam(0.0002, 0.5), # learning_rate , beta
            metrics = ["accuracy"]
            
        )
        logging.info("[INFO] Discriminator built successfully")
        return model 
    except Exception as err:
        logging.error("[ERR] Discriminator failed")
        return None
    
    
def build_generator(input_dim:int = 100,
                    alpha:float = 0.2,
                    kernel_size: int = 3,
                    strides: int = 2,
                    padding:str = "same",
                    reshape : tuple = (7, 7, 128)):
    
    if not isinstance(input_dim, int) or (input_dim <=0):
        logging.warning("[WARNING] 'input_dim' must be a positive integer")
        return None 
    
    if not isinstance(alpha, float) or (alpha <=0):
        logging.warning("[WARNING] 'alpha' must be a positive float")
        return None
    
    if not isinstance(kernel_size, int) or (kernel_size <=0):
        logging.warning("[WARNING] 'kernel_size' must be a positive integer")
        return None 
    
    if not isinstance(strides, int) or (strides <=0):
        logging.warning("[WARNING] 'strides' must be a positive integer")
        return None 
    
    if not isinstance(padding, str):
        logging.warning("[WARNING] 'padding' argument must be a string. ('max', 'same')")
        return None 
    
    if not isinstance(reshape, tuple):
        logging.warning("INFO]'rehape' argument must be a tuple ")
        return None 
    try:
        model = Sequential()
        
        # Add dense layer
        model.add(Dense((7*7*128), input_dim = input_dim)) #model.add(Dense(np.prod(reshape), input_dim = input_dim))
        # Add Activation funct
        model.add(LeakyReLU(alpha = alpha))
        # Add Reshape
        model.add(Reshape(reshape))
        
        
        # Add BatchNormalization
        model.add(BatchNormalization())
        # Add Conv2DTranspose
        model.add(Conv2DTranspose(64, kernel_size = kernel_size, strides = strides, padding = padding))        
        # Add activation func
        model.add(LeakyReLU(alpha = alpha))
        
        # Add BatchNormalization
        model.add(BatchNormalization()) # model.add(Dropout(0.3)) vb. 
        # Add Conv2DTranspose
        model.add(Conv2DTranspose(64, kernel_size = kernel_size, strides = strides, padding = padding))        
        model.add(LeakyReLU(alpha = alpha))
        
        
        # output layer
        model.add(Conv2DTranspose(1, kernel_size = kernel_size,
                                  strides = 1,
                                  padding = padding,
                                  activation = "tanh"))
        logging.info("[INFO] Generator built successfully")
        return model
    except Exception as err:
        logging.error(f"[ERR] Generator failed: {err}")
        return None 
    
#%% Built GAN model
def build_gan(generator, discriminator):
    
    """ 
    GAN uretilmesi icin gerekli olan iki bileseni (Generator ve Discriminator) girdi olarak alir
    
    Arguments:
        generator: Uretimi gerceklestirecek nesne
        
        discriminator: Ayirt edici nesne 
        
    Returns:
        gan: GAN nesnesi doner
    
    """
    if generator is None :
        logging.warning("[WARNING] 'generator' argument cannot be None")
        return None 
    if discriminator is None:
        logging.warning("[WARNING] 'discriminator' argument cannot be None")
        return None 
    
    if not hasattr(discriminator, 'trainable'):
        logging.warning("[WARNING] 'discriminator' must be have a 'trainable' attribute")
        return None 
    
    try:
        discriminator.trainable = False
        # Create Sequential model 
        model = Sequential()
        # add generator model
        model.add(generator)
        # add discrimination model
        model.add(discriminator)
        
        # compile model
        model.compile(
            loss = "binary_crossentropy",
            optimizer = Adam(0.0002, 0.5)
        )
        logging.info("[INFO] GAN built succesfully")
        return model
    except Exception as err:
        logging.error(f"[ERR] GAN could not be built: {err}")
        return None 
    


def train_gan(X_train,
              gan,
              generator,
              discriminator,
              z_dim:int = 100,
              epochs:int = 10000,
              batch_size : int = 64):
    """ 
    GAN Modelini egitir
    
    Arguments:
        X_train: Egitim gerceklestirilecek girdi verisi
        
        gan: gan modeli
        
        generator: GAN mimarisi icinde gerekli olan generator objesi
        
        discriminatr: GAN mimarisi icinde gerekli olan  discriminator objesi
        
        z_dim: int, Gurultu vektoru boyutu
        
        epochs: int, Verinin kac adimda egitilecegi
        
        batch_size: int, Dongude verilerin kacarli alinacagi bilgisi
        
    
    Returns:
    
         d_losses: Discriminator nesnesinin kayip degerleri listesi
         
         g_losses: Generator nesnesinin kayip degerleri listesi
        
    """
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None")
        return None, None 
    
    
    if gan is None:
        logging.warning("[WARNING] 'gan' cannot be None")
        return None, None 
    
    if generator is None:
        logging.warning("[WARNING] 'generator' cannot be None")
        return None, None 
    
    if discriminator is None:
        logging.warning("[WARNING] 'discriminator' cannot be None")
        return None, None 
    
    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' must be a positive integer")
        return None , None 
    
    
    if not isinstance(z_dim,  int) or (z_dim <= 0):
        logging.warning("[WARNING] 'z_dim' must be a positive integer")
        return None , None 
    
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None , None 
    
    if not hasattr(generator, "predict"):
        logging.warning("[WARNING] 'generator' object must be have a 'predict' attribute")
        return None, None
    
    if not hasattr(discriminator, 'train_on_batch'):
        logging.warning("[WARNING] 'discriminator' object must be have a 'train_on_batch' attribute")
        return None, None
        
    if not hasattr(gan, 'train_on_batch'):
        logging.warning("[WARNING] 'gan' object must be have a 'train_on_batch' attribute")
        return None, None
    
    half_batch_size = batch_size // 2 
    
    # define list for discriminator and generator loss values
    d_losses = []
    g_losses = []
    
    
    try:
    
        for epoch in tqdm(range(epochs), desc = "Traning Process"):
            # Gercek verileri kullanarak discriminator egitimi gerceklestir
            idx = np.random.randint(0, X_train.shape[0], half_batch_size) # rastgele 32 adet index sec
            real_images = X_train[idx] # gercek goruntuler
            real_labels = np.ones((half_batch_size, 1)) # gercek etiketler
            
            
            # Fake verilerle (generator uretecek) ile descriminator egitimi
            noise = np.random.normal(0, 1, (half_batch_size, z_dim)) # gurultu vektorlerini kullanarak resim uret
            fake_images = generator.predict(noise, verbose = 0) # uretilen goruntuler
            fake_labels = np.zeros((half_batch_size, 1)) # sahte etiketler = 0
            
            # Discriminator guncellestir
            disc_loss_real = discriminator.train_on_batch(real_images, real_labels) # gercek verilerle kayip hesaplama
            disc_loss_fake = discriminator.train_on_batch(fake_images, fake_labels) # sahte verilerle kayip hesaplama
            
            discriminator_loss = np.add(disc_loss_fake , disc_loss_real) * 0.5 #ortalama kayip
            # GAN modelini egit
            # icinde bulunan Generator'i egit  
            noise = np.random.normal(0, 1, (batch_size, z_dim))
            valid_y = np.ones((batch_size, 1)) # dogru etiketler
            generator_loss = gan.train_on_batch(noise, valid_y) 

            d_losses.append(discriminator_loss[0])
            g_losses.append(generator_loss)
            
            if epoch % 100 == 0:
                logging.info(f"\n{epoch} / {epochs} Discriminator Loss: {discriminator_loss[0]}, Generator Loss: {generator_loss}")
        
        logging.info("[INFO] GAN training finished")
        return d_losses, g_losses
    except Exception as err:
        logging.error(f"[ERR] GAN could not be trained: {err}")
        return None, None    


#%% Visualize generated images
def plot_generated_images(generator, epoch: int ,z_dim:int = 100, examples : int = 10, dim: tuple = (1, 10)):
    """ 
    Generator tarafindan uretilen gorselleri gorsellestirir
    
    Arguments:
        generator: generator objesi
        
        epoch: int, dongu sayisi
        
        z_dim:int , gurultu vektoru boyutu
        
        examples: int, kac gorsel olusturulacagi
        
        dim: tuple , 
        
    Returns
        Herhangi bir deger dondurmemektedir
    """
    if generator is None:
        logging.warning("[WARNING] 'generator' cannot be None")
        return
    
    if not isinstance(epoch, int) or (epoch <= 0):
        logging.warning("[WARNING] 'epoch' must be a positive integer")
        return 
    
    if not isinstance(z_dim, int) or (z_dim <= 0):
        logging.warning("[WARNING] 'z_dim' must be a positive integer")
        return 
    
    if not isinstance(examples, int) or (examples <= 0):
        logging.warning("[WARNING] 'examples' must be a positive integer")
        return 
    
    if not isinstance(dim, tuple):
        logging.warning("[WARNING] 'dim' must be a tuple")
        return 
    
    if not hasattr(generator, "predict"):
        logging.warning("[WARNING] 'generator' object must be have a 'predict' attribute")
        return 
    
    try:
        noise = np.random.normal(0, 1, (examples, z_dim))
        gen_images = generator.predict(noise, verbose = 0)
        gen_images = 0.5 * gen_images + 0.5 
        
        plt.figure(figsize = (10, dim[0] * 1.5))
        for idx in range(gen_images.shape[0]):
            plt.subplot(dim[0], dim[1], idx + 1)
            plt.imshow(gen_images[idx, :, :, 0], cmap ="gray")
            plt.axis("off")
        plt.suptitle(f"Generated Images at Epoch {epoch}")
        plt.tight_layout()
        plt.show()
        plt.close()
    except Exception as err:
        logging.error(f"[ERR] Visualization failed: {err}")
        return 


def run_gans_pipeline():
    # 1. load dataset
    X_train = load_mnist()
    
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None")
        return None 
    
    # 2.preprocessing
    
    X_train_preprocessed = preprocess_data(X_train=X_train)
    
    if X_train_preprocessed is None:
        logging.warning("[WARNING] 'X_train_preprocessed' cannot be None")
        return None 
    
    # 3. build generator and discriminator
    discriminator = build_discriminator()
    generator = build_generator()
    
    if discriminator is None or generator is None:
        logging.warning("[WARNING] 'discriminator' or 'generator' cannot be None")
        return None 
    
    # 4. build gan
    gan = build_gan(generator= generator,
                    discriminator= discriminator)
    
    if gan is None:
        logging.warning("[WARNING] 'gan' cannot be None")
        return None 
    
    
    # 5. train GAN
    decriminator_losses, generator_losses = train_gan(X_train= X_train_preprocessed,
                                                      gan = gan,
                                                      generator = generator,
                                                      discriminator = discriminator)
    
    
    # 6. visualize metrics
    plot_generated_images(generator= generator,
                          epoch = 10000,
                          )
    logging.info("[INFO] GANs pipeline completed successfully")


if __name__ == "__main__":
    run_gans_pipeline()