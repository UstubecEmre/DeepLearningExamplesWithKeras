""" Tensforflow Keras kullanarak derin pekistirmeli ögrenme (Deep Reinforcement Learning) 
algoritmasi gelistirilecektir.

Egitim Ortami: 
    CartPole-v1 ortaminda bir ajan eğitilecek

Amac:
    En yuksek basariyi yakalamak, arabadan cubugu dusurmemek, olabildigince uzun tutmaktir"""

#%% import required libraries
import gymnasium as gym # reinforcement learning icin gelistirme ortami saglar
import numpy as np

from collections import deque # ajanin bellegi icin

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import random

from tqdm import tqdm


#%% create Deep Q Learning Agent Class
class DQLAgent:
    # define constructor (initializer) method
    def __init__(self, env):
        """
        Deep Q Learning icin constructor method.
        Arguments:
            env: Environment, yani cevre (Ajanin egitilecegi ortam)
        """
        self.env = env 
        # define state size (cevrenin gozlem alani)
        self.state_size = env.observation_space.shape[0]
        
        # define action size (cevrede bulunan eylem sayisi (ajanin secebilecegi eylem sayisi) => Sola ve saga gitme)
        self.action_size= env.action_space.n 
        
        # define gamma parameter (Gelecekteki odullerin indirim orani)
        self.gamma = 0.95
        
        # define learning rate (Ogrenme hizi) 
        self.learning_rate = 0.001
        
        # define epsilon argument(Kesfetme orani (epsilon) => 1 ile baslat)
        self.epsilon = 1
        
        # define epsilon decay argument (Epsilonun her iterasyonda azalma orani => Epsilon azaldikca daha fazla ogrenme daha az kesif)
        self.epsilon_decay = 0.995
        
        # assest min discover rate (Minimum kesfetme orani)
        self.epsilon_min = 0.01


        # get Experiments of agent  Ajanin deneyimleri (bellek, gecmis adimlari)
        self.memory = deque(maxlen = 1000) # ogrendikce bellek guclenecek. Maksimum 1000 eleman alabilir
        
        # Build deep q learning model (Derin ogrenme modelini insa et)
        self.model = self.build_model()

    def build_model(self):
        """ 
        DeepQLearning sinir agi modelini olusturur.
        Arguments:
            Herhangi bir arguman almamaktadir.
        """
        
        model = Sequential()
        
        # add an input layer => 48 neural, relu activation function
        model.add(Dense(48, input_dim = self.state_size, activation  ='relu'))
        
        # add a hidden layer (gizli katman ekle)
        model.add(Dense(24, activation = 'relu'))
        
        # add an output layer (Cikis katmani ekle)
        model.add(Dense(self.action_size, activation = 'linear'))
        
        # compile model
        model.compile(loss = 'mse',
                      optimizer = Adam(learning_rate= self.learning_rate ))
        
        return model
        
        
    def remember(self,state, action, reward, next_state, done ):
        """
        Ajanin deneyimlerini (experiments) bellek veri yapisina kaydeder
        Arguments:
            state: Icerisinde bulundugu durum
            action: Yapilacak eylem (sola veya saga gitme)
            reward: Elde edecegi pozitif veya negatif odul
            next_state : Environment (cevre) icersinde gidecegi sonraki durum
            done: Ajanimizin yanip yanmadigi durum

        Returns:

        """
        self.memory.append((state, action, reward, next_state, done))
        
    
    def act(self, state):
        """Ajanin eylem secmesini saglar
        Arguments:
            state: Ajanin durum bilgisi
        
        Returns:
           best_act: En iyi eylem
        """
        
        # Eger rastgele uretilen sayi epsilondan kucukse rastgele eylem secilir (kesif)
        if random.uniform(0, 1) <= self.epsilon:
            return self.env.action_space.sample() # rastgele eylem sec

        
        # Model tarafindan tahmin edilen degerlere gore en iyi eylem secilir
        act_values = self.model.predict(state, verbose = 0)    
        best_act= np.argmax(act_values[0])
        
        return best_act
    
    
    def replay(self, batch_size ):
        """
        Deneyimleri tekrar tekrar gerceklestirerek Deep Q Learning egitilir
        
        Arguments:
            batch_size: Yigin miktari
            
        Returns:
            Herhangi bir deger dondurmez
        """
        
        # Bellekte yeterince deneyim yoksa yeniden oynatma yapilmaz
        if len(self.memory) < batch_size:
            return 
        
        # Bellekten rastgele batch_size kadar deneyim sec
        minibatch = random.sample(self.memory, batch_size)
        
        for state, action, reward, next_state, done in minibatch:
            # Eger bitis durumu varsa, odulu dogrudan hedef aliriz
            if done:
                target = reward 
                
            else:
                target = reward + self.gamma * np.amax(self.model.predict(next_state, verbose = 0)[0])
                
            # Modelin tahmin ettigi oduller
            train_target = self.model.predict(state, verbose = 0)
            
            # Ajanin eyleme gore tahmin edilen odulu guncelle
            train_target[0][action] = target
            
            # Modelin egitimini gerceklestir
            self.model.fit(state, train_target, verbose = 0)
             
                        
    def adaptiveEpsGreedy(self):
        """
        Epsilonun zamanla azalmasini saglar (Kesif ve somuru dengesini saglar)
        Arguments:
            Herhangi bir arguman bulunmamaktadir
        
        Returns:
            Herhangi bir deger dondurmemektedir
        """
        
        if self.epsilon > self.epsilon_min:
            self.epsilon = self.epsilon * self.epsilon_decay
            
#%% test 