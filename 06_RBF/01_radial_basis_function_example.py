"""Iris veri seti uzerinde Radial Basis Function katmani olusturmaktadir"""
#%% import libraries
import matplotlib.pyplot as plt 
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer, StandardScaler

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Flatten, Layer, Dense
from tensorflow.keras import backend as K
from tensorflow.keras.callbacks import EarlyStopping
import warnings 
warnings.filterwarnings("ignore")
import logging 



#%% load iris dataset
def load_dataset():
    """ Iris veri setini yukler
    
    Returns:
        iris dataset
    """
    try:
        iris = load_iris()
        logging.info("[INFO] Iris dataset loaded successfully")
        return iris
    except Exception as err:
        logging.error(f"[ERR] Iris dataset could not be loaded: {err}")
        return None 
    

def split_X_and_y(dataset): 
    """Veri setini X ve y olarak ayirir
    
    Arguments:
        dataset: Veri seti
    
    Returns:
        X: Veri setinde yer alan oznitelikler
        y: Veri setindeki hedef degisken
    """ 
    if dataset is None:
        logging.warning("[WARNING] 'dataset' cannot be None")
        return None, None 
    
    if not hasattr(dataset,"data"):
        logging.warning("[WARNING] 'dataset' must be have a 'data' argument")
        return None, None
    
    if not hasattr(dataset,"target"):
        logging.warning("[WARNING] 'dataset' must be have a 'target' argument")
        return None, None
    
    try:
        X = dataset.data
        y = dataset.target
        logging.info("[INFO] Dataset splitted into X and y") 
        return X , y
    except Exception as err:
        logging.error(f"[ERR] Dataset could not splitted: {err}")
        return None , None 

#%% preprocess dataset
def preprocess_dataset(X, y):
    """
    LabelBinarizer kullanilarak one-hot encoding formatina uygun donusum gerceklesir 
    StandardScaler kullanilarak hedef degisken ortalamasi 0, standart sapmasi 1 olacak sekilde standardize edilir
    
    Arguments:
        X: Standardize edilecek oznitelikler dizisi 
        y: Encode edilecek hedef degisken dizisi
    Returns:
        X_scaled: Standardize edilmis, sayisal oznitelikler dizisi 
        
        y_encoded: Encode edilmis hedef degisken dizisini 
    """
    if X is None:
        logging.warning("[WARNING] 'X' argument cannot be None")
        return None, None 
    
    if y is None:
        logging.warning("[WARNING] 'y' argument cannot be None")
        return None, None 
    
    try:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        label_binarizer = LabelBinarizer()
        y_encoded = label_binarizer.fit_transform(y)
        logging.info("[INFO] Preprocessed completed successfully")
        return X_scaled, y_encoded
    except Exception as err:
        logging.error(f"[ERR] Preprocessed failed: {err}")
        return None, None
    
def train_and_test_split(X_scaled, y_encoded, test_size : float = 0.3,
                         random_state:int = 42):
    """Egitim ve test seti olarak ayrim gerceklestirir
    
    Arguments:
        X_scaled: Standardize edilmis oznitelik listesi
        
        y_encoded: Encode edilmis hedef degisken
        
        test_size: float, Test setinin orani

        random_state : int, Kok degeri
    
    Returns:
        X_train: Egitim icin ayrilan oznitelikler
        
        X_test: Test icin ayrilan oznitelikler
        
        y_train: Egitim ici ayrilan hedef degisken
        
        y_test: Test icin ayrilan hedef degisken
    """
    
    if X_scaled is None:
        logging.warning("[WARNING] 'X_scaled' argument cannot be None")
        return None, None, None, None 
    
     
    if y_encoded is None:
        logging.warning("[WARNING] 'y_encoded' argument cannot be None")
        return None, None, None, None 

    if not isinstance(test_size, float) or (test_size <=0):
        logging.warning("[WARNING] 'test_size' argument must be a positive float")
        return None, None, None, None
    
    if not isinstance(random_state, int) or (random_state < 0):
        logging.warning("[WARNING] 'random_state' argument must be a positive integer")
        return None, None, None, None 
    
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_scaled,
            y_encoded,
            test_size= test_size,
            random_state = random_state
            
        )
        logging.info("[INFO] Train and test split completed successfully")
        return X_train, X_test, y_train, y_test
    except Exception as err:
        logging.error(f"[ERR] Train and split failed: {err}")
        return None, None, None, None



#%% define RBFLayer class 
class RBFLayer(Layer):
    """ 
    Layer sinifindan miras(inheritance) alir
    """
    def __init__(self, units, gamma, **kwargs):
        
        """ 
        constructor method, katmanin genel ozelliklerini baslatmak icin gereklidir
        """
        super(RBFLayer, self).__init__(**kwargs) # Layer sinifinin init methodunu cagirir
        
        self.units = units # rbf katmaninda gizli noron sayisi
        self.gamma = K.cast_to_floatx(gamma) # rbf katmaninda yayilim parametresi , rbf duyarliligi
        
        
    
    def build(self, input_shape):
        """ 
            Katmanin agirliklarini tanimlar. Keras tarafindan katman bir input aldiginda
            otomatik olarak cagrilir
        """
        
        # add_weight: # egitilecek agirliklari tanimlamak icin ; shape: agirliklarin boyutunu, 
        self.mu = self.add_weight(name = "mu", 
                                  shape = (int(input_shape[1]), self.units),
                                  initializer = "uniform", #agirliklarin baslangic degeri
                                  trainable = True # agirliklar egitilebilir
                                  ) 
        super(RBFLayer, self).build(input_shape) # layer sinifinin build metodu cagrilarak katman insasi calisir

    def call(self, inputs):
        """ 
        Katman cagrildiginda calisir, ileri besleme (forward propagation) asamasinda cagrilir.
        Bu fonksiyon girdiyi alir ve ciktiyi hesaplar
        """
        
        diff = K.expand_dims(inputs) - self.mu # girdiye bir boyut ekler
        
        l2 = K.sum(K.pow(diff, 2) , axis = 1) # l2 normu hesaplanir
        
        res = K.exp(-1 * self.gamma * l2) # rbf formul = exp(-gamma * l2)

        return res         
    def compute_output_shape(self, input_shape):
        """ 
        Katmanin ciktisinin sekli hakkinda bilgi verir. Keras yardimci fonksiyonlarindan
        bir tanesidir    
        """
        return (input_shape[0], self.units) # ciktinin sekli (num_samples, num_units)


#%% Train model

def build_model(input_shape:tuple = (4, ),
                units:int =10,
                gamma:float|int = 0.5):
    
    if not isinstance(input_shape, tuple):
        logging.warning("[WARNING] 'input_shape' must be non-None tuple ")
        return None
    
    if not isinstance(units , int) or (units <= 0):
        logging.warning("[WARNING] 'units' must be a positive integer")
        return None 
    
    if not isinstance(gamma, (float, int)) or (gamma < 0 or gamma > 1):
        logging.warning("[WARNING] 'gamma' must be a positive float or integer (between 0 and 1)")
        return None 
    
    try:
        model = Sequential()
        model.add(RBFLayer(units = units, gamma= gamma, input_shape = input_shape))
        model.add(Dense(3, activation = 'softmax'))
        
        # compile model
        model.compile(optimizer = 'adam',
                      loss = 'categorical_crossentropy',
                      metrics = ['accuracy'])
        logging.info("[INFO] Model training completed successfully")
        return model
    except Exception as err:
        logging.error(f"[ERR] Model could not be built: {err}")
        return None 

def train_model(model, 
                X_train, 
                y_train,
                callbacks:list = [],
                epochs: int = 250,
                batch_size:int = 4,
                validation_split: float = 0.3):
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None")
        return None
    
    if X_train is None:
        logging.warning("[WARNING] 'X_train' cannot be None")
        return None
    
    if not isinstance(callbacks, list):
        logging.warning("[WARNING] 'callbacks' must be a list")
        return None 
    
    if y_train is None:
        logging.warning("[WARNING] 'y_train' cannot be None")
        return None

    if not isinstance(epochs, int) or (epochs <= 0):
        logging.warning("[WARNING] 'epochs' must be a positive integer")
        return None 
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None 
    
    if not isinstance(validation_split, float) or (0 >=validation_split or validation_split>=1):
        logging.warning("[WARNING] 'validation_split' must be a float (between 0 and 1)")
        return None 
    
    if not hasattr(model, 'fit'): #or not callable(model.fit)
        logging.warning("[WARNING] 'model' must be have a 'fit' attribute")
        return None 
    try:
        history = model.fit(X_train, 
                            y_train, 
                            epochs = epochs, 
                            batch_size = batch_size, 
                            validation_split = validation_split,
                            verbose = 1,
                            callbacks = callbacks)
        logging.info("[INFO] Model trained succesfully")
        return history
    
    except Exception as err:
        logging.error(f"[ERR] Model could not be trained: {err}")
        return None 

#%% Evaluate model"

def evaluate_model(model, X_test, y_test):
    if model is None:
        logging.warning("[WARNING] 'model' cannot be None")
        return None, None 
    
    if X_test is None:
        logging.warning("[WARNING] 'X_test' cannot be None")
        return None, None 
    
    if y_test is None:
        logging.warning("[WARNING] 'y_test' cannot be None")
        return None, None 
    
    if not hasattr(model, 'evaluate'):
        logging.warning("[WARNING] 'model' must be have a 'fit' attribute")
        return None, None 
    
    try:
        loss, accuracy = model.evaluate(X_test, y_test)
        logging.info(f"[INFO] Test Loss: {loss:.3f}, Test Accuracy: {accuracy:.3f}")
        return loss, accuracy
    
    except Exception as err:
        logging.error(f"[ERR] Model evaluation failed: {err}")
        return None, None 

def visualize_loss_and_accuracy(history):
    if history is None:
        logging.warning("[WARNING] 'history' cannot be None")
        return 
    
    if not hasattr(history, 'history'):
        logging.warning("[WARNING] 'history' must be have a 'history' attribute")
        return 
    
    try:
        plt.figure()
        plt.subplot(1, 2, 1)
        plt.plot(history.history['loss'], label = 'Training Loss', marker = 'o', color = "red")
        plt.plot(history.history['val_loss'], label = 'Validation Loss', marker = 's', color  = 'blue')
        plt.title("Training and Validation Loss", fontsize = 16)
        plt.xlabel("Epochs", fontsize = 14)
        plt.ylabel("Loss", fontsize = 14)
        plt.grid(True)
        plt.legend()
        

        plt.subplot(1, 2, 2)
        plt.plot(history.history['accuracy'], label = 'Training Accuracy', marker = 'o', color = "green")
        plt.plot(history.history['val_accuracy'], label = 'Validation Accuracy', marker = 's', color  = 'mediumpurple')
        plt.title("Training and Validation Accuracy", fontsize = 16)
        plt.xlabel("Epochs", fontsize = 14)
        plt.ylabel("Accuracy", fontsize = 14)
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.show()
        plt.close()
    except Exception as err:
        logging.error(f"[ERR] Visualization failed: {err}")
        return 


def setup_early_stopping(monitor: str = 'val_loss',
                         patience:int =3,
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
    


def run_rbf_pipeline():
    # 1. Load dataset
    iris = load_dataset()
    
    if iris is None:
        logging.warning("[WARNING] Iris dataset could not be loaded. Pipeline Failed")
        return None 
    
    # 2.Split into X and y
    X, y = split_X_and_y(dataset= iris)
    
    if X is None:
        logging.warning("[WARNING] X cannot be None. Pipeline failed")
        return None 
    
    # 3. Preprocess data
    
    X_scaled, y_encoded = preprocess_dataset(X = X, y = y)
    
    if X_scaled is None:
        logging.warning("[WARNING] X_scaled cannot be None. Pipeline failed")
        return None 
    
    # 4. Split into X_train, X_test, y_train, y_test
    
    X_train, X_test, y_train, y_test = train_and_test_split(X_scaled = X_scaled,
                                                            y_encoded= y_encoded)
    # 5. Build model
    if X_train is None:
        logging.warning("[WARNING] X_train cannot be None. Pipeline failed")
        return None 
    
    model = build_model()
    
    if model is None:
        logging.warning("[WARNING] model cannot be None. Pipeline failed")
        return None 
    
    early_stopping = setup_early_stopping()
    callbacks_list = [early_stopping]
    # 6. train model
    history = train_model(model = model,
                          X_train = X_train,
                          y_train= y_train,
                          callbacks= callbacks_list)
    
    # 7. Evaluate model
    loss, accuracy = evaluate_model(model = model,
                                    X_test= X_test,
                                    y_test= y_test)
    
    print(f"Training Loss: {loss:.3f}, Training Accuracy: {accuracy:.3f} ")
    
    # 8. Visualize
    visualize_loss_and_accuracy(history = history)
    
if __name__ == '__main__':
    run_rbf_pipeline()
