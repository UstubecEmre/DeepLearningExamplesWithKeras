""" Tensforflow Keras kullanarak derin pekistirmeli ögrenme (Deep Reinforcement Learning) 
algoritmasi gelistirilecektir.

Egitim Ortami: 
    CartPole-v1 ortaminda bir ajan eğitilecek

Amac:
    En yuksek basariyi yakalamak, arabadan cubugu dusurmemek, olabildigince uzun tutmaktir"""

#%% import required libraries
import gymnasium as gym # reinforcement learning icin gelistirme ortami saglar
import numpy as np
import matplotlib.pyplot as plt
import logging
from collections import deque # ajanin bellegi icin



from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
import random
import pygame
from tqdm import tqdm
from pathlib import Path

logging.basicConfig(level=logging.INFO)

# Add important roots
import os 
PROJECT_ROOT = Path(__file__).resolve().parent.parent # KERASDERINOGRENME
MODELS_PATH = PROJECT_ROOT / "models"
REPORTS_PATH = PROJECT_ROOT / 'reports'
""" 
if not REPORTS_PATH.exists():
    os.makedirs(REPORTS_PATH, exist_ok= True)
else:
    logging.info("[INFO] REPORTS_PATH already exists")
"""
MODELS_PATH.mkdir(parents=True, exist_ok=True)
REPORTS_PATH.mkdir(parents=True, exist_ok=True)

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
        
        # Exploration (kesif)
        if random.uniform(0, 1) <= self.epsilon:
            return self.env.action_space.sample() # rastgele eylem sec

        
        # Model tarafindan tahmin edilen degerlere gore en iyi eylem secilir
        # Exploitation (somuru)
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
        """ fit kullandigi icin her birini tek tek egitir, cok uzun suruyor. 1%| | 8/1000 [11:09<23:03:06, 83.66s/it] 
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
            self.model.fit(state, train_target, epochs = 1, verbose = 0)
            """ 
            
        # Hiz icin NumPy arrayine donusturelim
        states = np.array([i[0][0] for i in minibatch])  # [batch_size, 4]
        actions = np.array([i[1] for i in minibatch]) # [batch_size]
        rewards = np.array([i[2] for i in minibatch]) # [batch_size]
        next_states = np.array([i[3][0] for i in minibatch]) # [batch_size, 4]
        dones = np.array([i[4] for i in minibatch])  # [batch_size]
                        
                        
        # Gelecekteki tum Q degerlerini tek seferde tahmin etsin
        targets = self.model.predict(states, verbose = 0)
        next_q_values = self.model.predict(next_states, verbose = 0)
        
        # BELLMAN denklemi
        for i in range(batch_size):
            if dones[i]:
                targets[i][actions[i]] = rewards[i] # eger bittiyse odule esitle
            else:
                targets[i][actions[i]] = rewards[i] + self.gamma * np.amax(next_q_values[i])
        
        # Bunlari tek seferde egitelim
        self.model.fit(states, targets, epochs = 1, verbose = 0)
        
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
            


#%% gym environmenyt kullanarak dql ajanimizi baslatiyoruz



def train_dql_agent(env,
                    agent:DQLAgent,
                    batch_size: int = 32,
                    episodes: int = 2,
                    visualize_scores: bool = False):
    
    """ 
    DQL Ajanini kullanarak egitim gerceklestirir.
    
    Arguments:
        env: Kullanilacak olan ortam
        agent: Kullanilacak olan ajan
        batch_size: Yigin boyutu
        episodes: Bolumun kac tekrar gerceklestirecegi bilgisi (epoch)
        visualize_scores (bool): Skorlarin gorsellestirilip gorsellestirilmeyecegini belirtir
    Returns:
        agent: Egitilmis ajan bilgisi
    """
    if env is None:
        logging.warning("[WARNING] 'env' cannot be None. It must be environmet")
        return None 
    
    if agent is None or not isinstance(agent, DQLAgent):
        logging.warning("[WARNING] 'agent' must be non-None DQLAgent instance")
        return None 
    
    
    if not isinstance(batch_size, int) or (batch_size <= 0):
        logging.warning("[WARNING] 'batch_size' must be a positive integer")
        return None 
    
    if not isinstance(episodes, int) or (episodes <= 0):
        logging.warning("[WARNING] 'episodes' must be a positive integer")
        return None
    
    if not isinstance(visualize_scores, bool):
        logging.warning("[WARNING] 'visualize_scores' must be a boolean")
        return None
    """
    if not hasattr(action, "act"):
        logging.warning("[WARNING] 'agent' object must be have to 'act' attribute")
        return 
    
    if not hasattr(action, "remember"):
        logging.warning("[WARNING] 'agent' object must be have to 'remember' attribute")
        return 
    
    if not hasattr(action, "replay"):
        logging.warning("[WARNING] 'agent' object must be have to 'replay' attribute")
        return 
    
    if not hasattr(action, "adaptiveEpsGreedy"):
        logging.warning("[WARNING] 'agent' object must be have to 'adaptiveEpsGreedy' attribute")
        return 
    
    if not hasattr(env, 'step'):
        logging.warning("[WARNING] 'env' object must be have to 'step' attribute")
        return 
    """ 
    for attr in ["act", "remember", "replay", "adaptiveEpsGreedy"]:
        if not hasattr(agent, attr):
            logging.warning(f"[WARNING] 'agent' object lacks '{attr}' attribute")
            return None 
    
    scores = []
    try:  
        for e in tqdm(range(episodes)):
            # ortami sifirla ve baslangic durumunu al
            state = env.reset()[0] # ortami sifirlamak
            state = np.reshape(state, [1, 4])
            
            # t => Zaman adimini baslat
            t = 0
            # done olana kadar surdur
            while True:
                # ajan eylem secer
                action = agent.act(state)
                

                # ajanimiz ortamda bu eylemi uygular ve bu eylem sonucunda next_state, reward, done alir
                (next_state, reward, terminated, truncated , info ) = env.step(action)
                
                done = terminated or truncated 
                next_state = np.reshape(next_state, [1, agent.state_size])
                # yapmis oldugu bu adimi yani eylemi ve bu eylem sonucu environment'den gelen bilgileri kaydeder
                agent.remember(state, action, reward, next_state, done)
                
                # mevcut durumu gunceller
                state = next_state
                
                # deneyimlerden yeniden oynatmayi baslatir (reply) => training
                agent.replay(batch_size)
                
                # epsilonu set eder
                agent.adaptiveEpsGreedy()
                # zaman adimini artirir
                
                t = t + 1
                # eger done ise dongutyu kirar ve bolum biter ve yeni bolume baslar
                
                if done:
                    logging.info(f"[INFO]\nEpisode: {e}, Time: {t}")
                    scores.append(t)
                    break 
                
        logging.info("[INFO] DQLAgent trained successfully")
        
        if visualize_scores:
            plt.plot(scores, color = "darkorange", marker = 'o', lw = 1.5)
            plt.title("Agent Development", fontsize = 14, fontweight = 'bold', color = 'dimgray')
            plt.xlabel("Episode", fontsize = 12, fontweight = 'bold', color = 'black')
            plt.ylabel("Score", fontsize = 12, fontweight = 'bold', color = 'black')
            plt.tight_layout()
            # Kaydetmek istenirse => Rapor klasörüne kaydet
            plt.savefig(REPORTS_PATH /"training_performance.png")
            plt.show()
            plt.close()
        return agent
    except Exception as err:
        logging.error(f"[ERR] DQLAgent could not be trained: {err}")
        return None 


#%% test 
import time 
def test_dql_agent(trained_agent,
                   env,
                   visulize_test_scores: bool= False,
                   num_episodes:int = 10
                   )->tuple:
    
    """
    Egitilmis Deep Q Learning ajanini test eder
    
    Arguments:
        trained_agent (DQLAgent): Egitilmis Deep Q Learning ajani
        env (gym.Env): Egitilecegi ortam
        visualize_test_scores (bool, optional): Test skorlarini gorsellestirip gorsellestirmedigimiz
        num_episodes (int, optional): Bolum sayisi (oyunun kac defa ajan tarafindan oynanacagi)
        
    Returns:
        tuple: (test_scores, test_score_avg)
            - test_scores (list):  Ajanin diregi dusurmeden gecirdigi zamanlarin listesi
            - test_score_avg (float): Ajanin bolum basina ortalama skoru
    """
    
    if trained_agent is None:
        logging.warning("[WARNING] 'trained_model' cannot be None")
        return None, None 
    
    if env is None:
        logging.warning("[WARNING] 'env' cannot be None")
        return None, None 
    
    
    if not hasattr(trained_agent, 'act'):
        logging.warning("[WARNING] 'trained_model' must to have an 'act' attribute")
        return None, None 
    
    for attr in ['render', 'reset', 'step']:
        if not hasattr(env, attr):
            logging.warning(f"[WARNING] 'env' must to have an {attr} attribute")
            return None,None        
    
    if not isinstance(num_episodes, int) or (num_episodes <=0):
        logging.warning(f"[WARNING] 'num_episodes' argument must be a positive integer")
        return None, None 
    
    test_scores = []       
    # Kesfi kapatirsak: Yani en iyi bildigini yapmasini istersek
    # original_epsilon = trained_model.epsilon
    # trained_model.epsilon = 0.0  # Rastgeleliği sıfırla

    try:
        
        for episode in range(num_episodes):
            state = env.reset()[0]
            state = np.reshape(state, [1, 4])
            
            time_t = 0 # zaman adimini baslat
            while True:
                env.render() # ortami gorsel olarak render et
                
                action = trained_agent.act(state)
                
                next_state, reward, terminated, truncated, info = env.step(action) # eylemi uygula
                
                done  = terminated or truncated
                next_state = np.reshape(next_state, [1, 4])
                state = next_state
                
                time_t += 1
                """if time_t % 10 == 0:
                    logging.info(f"[INFO] Time Step: {time_t}")"""
                    
                if done:
                    logging.info(f"[INFO] Episode: {episode+1}/{num_episodes}, Score: {time_t}")
                    test_scores.append(time_t)
                    break
                
                
                time.sleep(0.01) # 1 saniye duraklat
            
        # Calculate mean score    
        test_score_avg = np.mean(test_scores)
        logging.info(f"[COMPLETED] Test over. Mean Score: {test_score_avg}")
            
        if visulize_test_scores:
            plt.plot(test_scores, color = "darkgreen", marker = "o", lw = 1.5, label = 'Episode Score')
            
            # Ortalama cizgisi
            plt.axhline(y=test_score_avg, color='red', linestyle='--', linewidth=1.5, 
                        label=f"Mean Score: {test_score_avg:.2d}")
            
            plt.title("DQL Agent: Test Performance Analysis", fontsize = 14, color = "black")
            plt.xlabel("Test Episode", fontsize = 12, fontweight = 'bold', color = 'black')
            plt.ylabel("Score", fontsize = 12, fontweight = 'bold', color = 'black')
            
            # Ortalama degeri metin olarak ekleyelim
            plt.text(0, test_score_avg + 2, f' Avg: {test_score_avg:.2f}', color='red', fontweight='bold')
            
            plt.legend(loc = 'upper left')
            plt.grid(True, linestyle = ':', alpha = 0.6)
            plt.tight_layout()
            plt.show()
            plt.close()
            
        return test_scores, test_score_avg
    except Exception as err:
        logging.error(f"[ERR] Test failed: {err}")
        return None, None 
    # finally:
        # trained_model.epsilon = original_epsilon



def run_dql_pipeline():
    
    # Define environment 
    train_env = gym.make("CartPole-v1")#,render_mode = "human")
    
    if train_env is None:
        logging.warning("[WARNING] 'env' cannot be None. Pipeline failed")
        return None 
    
    
    agent = DQLAgent(env = train_env)

    if agent is None:
        logging.warning("[WARNING] 'agent' cannot be None. Pipeline failed!!!")
        return None 
    
    trained_agent = train_dql_agent(env = train_env,
                                    agent = agent,
                                    batch_size= 32,
                                    episodes= 300, # 1000 egiitm suresi uzun
                                    visualize_scores= True)
    
    train_env.close()
    
    if trained_agent is None:
        logging.warning("[WARNING] 'trained_agent' cannot be None. Pipeline failed!!!")
        return None 
    
    # Modeli kaydetmek istersek
    model_save_path = MODELS_PATH / "cartpole_transformer_v1.keras"
    trained_agent.model.save(model_save_path)
    
    test_env = gym.make("CartPole-v1", render_mode = 'human')
    test_scores, test_score_avg = test_dql_agent(trained_agent = trained_agent,
                   env = test_env,
                   visulize_test_scores= True,
                   num_episodes= 50)

    test_env.close()
    # logging.info(f"Test Scores: {test_scores}, Average of Test Scores: {test_score_avg}")
    
if __name__ == '__main__':
    run_dql_pipeline()
