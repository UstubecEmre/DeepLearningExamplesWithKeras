# **1. Keras ile Derin Öğrenme Uygulamaları**

**Tensorflow ve Keras** kullanarak **derin öğrenme** algoritmaları geliştirilmiştir.
Bu projede sıfırdan başlayarak adım adım derin öğrenme adımları atılmış ve uygulamalarla bilgiler
pekiştirilmiştir.

Bu proje, **BTK Akademi**'de yer alan, değerli eğitmenimiz **Kaan Can YILMAZ** tarafından verilen **Keras ile Derin Öğrenme Uygulamaları** eğitiminden ilham alınmış ve modüler hale getirilmiştir.

## **2. Proje Dizin Yapısı:**

```text
DeepLearningExamplesWithKeras
└── KerasDerinOgrenme
    ├── 01_ANN/
    │   └── 01_ann_example.py
    │
    ├── 02_CNN/
    │   └── 01_cnn_example.py
    │
    ├── 03_RNN/
    │   └── 01_rnn_example.py
    │
    ├── 04_LSTM/
    │   └── 01_lstm_example.py
    │
    ├── 05_GANs/
    │   └── 01_gans_example.py
    │
    ├── 06_RBF/
    │   └── 01_radial_basis_function_example.py
    │
    ├── 07_Autoencoders/
    │   └── 01_autoencoders_example.py
    │
    ├── 08_TransferLearning/
    │   └── 01_transfer_learning_example.py
    │
    ├── 09_ResNets/
    │   └── 01_resnets_example.py
    │
    ├── 10_DeepReinforcementLearning/
    │   └── 01_deep_reinforcement_learning_example.py
    │
    ├── 11_Transformers/
    │   └── 01_transformers_example.py
    │
    ├── deeplearning_keras_env/
    │
    ├── models/
    ├── reports/
    ├── notebooks/
    │
    ├── .gitattributes
    ├── .gitignore
    ├── LICENSE
    ├── README.md
    └── requirements.txt
```

## **3. Projenin Kopyalanması ve Çalıştırılması:**

### **3.1. Projenin Klonlanması:**

```bash
git clone https://github.com/UstubecEmre/DeepLearningExamplesWithKeras.git

cd DeepLearningExamplesWithKeras # ana repoya geçiş

cd KerasDerinOgrenme # repo içindeki ana klasöre geçiş
```

### **3.2. Sanal Ortamın Kurulması:**

```bash
# windows için
python -m venv deeplearning_keras_env
deeplearning_keras_env/Scripts/activate
pip install -r requirements.txt
```

```bash
# linux ve macos için
python -m venv deeplearning_keras_env
source deeplearning_keras_env/bin/activate
pip install -r requirements.txt
```

### **3.3. İstenilen Dosyanın Çalıştırılması:**

```bash
# Örneğin 01_ANN
cd 01_ANN # (ilgili klasöre cd ile geçiş yap)
python 01_ann_example.py # (ilgili py dosyasını çalıştır)
```

## **4. Kullanılan Derin Öğrenme Algoritmaları:**

- ANN (Artificial Neural Network)
- CNN (Convolutional Neural Network)
- RNN (Recurrent Neural Network)
- LSTM (Long-Short Term Memory)
- GANs (Generative Adversarial Networks)
- RBF (Radial Basis Function)
- Autoencoders
- TransferLearning
- ResNets (Residual Networks )
- Deep Reinforcement Learning
- Transformers

## **5. Kullanılan Veri Setleri:**

Veri setleri, dışarıdan indirme zorunluluğu olmadan herkesin kullanımına açık ve erişilebilir **tensorflow.keras.datasets** 'de yer alan veri setlerinden oluşmaktadır.

Bunun dışında **sklearn.datasets**'den de yararlanılmıştır.

Dışarıdan indirilmesi gereken tek veri seti, suni ilaç resimlerinden oluşan **DrugVision** klasörü altında 10 farklı sınıf bulunduran bir görsel veri setidir.

Kaggle üzerinden indirmek isterseniz:

[Pharmaceutical Drugs and Vitamins Synthetic Images](https://www.kaggle.com/datasets/vencerlanz09/pharmaceutical-drugs-and-vitamins-synthetic-images)

## **6. Eğitim Kazanımları:**

Bu repoda, **Derin Öğrenme** algoritmaları, katmanların birbirine bağlanması, pipeline oluşturulması, tip kontrolünün gerçekleştirilmesi vb. uygulamalar bulunmaktadır.

## **7. Geliştirme Tavsiyeleri:**

Hiperparametre ayarlamaları her bir algoritma için gerçekleştirilebilir, farklı veri setlerinde öğrenilenle pekiştirilebilir.

Dosya yapısı en baştan tasarlanarak karmaşanın önüne geçilebilir, config dosyası üzerinden bu işlemler gerçekleştirilebilir.

Örneğin:
artifacts klasörü altında yer alacak

- datasets
- models
- reports
  vb. olacak şekilde yönetimi kolaylaştırılabilir.

Streamlit veya gradio ile görsel bir arayüz oluşturulabilir.
İlk başlarda gerçekleştirilen fonksiyonlarda yer alan **docstring**'ler geliştirilebilir, tip kontrolleri eklenebilir.

Eğer ki değerlendirme metrikleri, görselleştirmeler vb. eklenmek isterse bunlar için özel **kaydetme fonksiyonları** yazılabilir.

CI/CD süreçlerini yönetebilmek amacıyla **Docker**, **Kubernetes** vb. teknolojiler kullanılabilir.

## **8. Geliştirici:**

👨‍💻 Geliştirici Adı: **Emre Üstübeç**

GitHub: **UstubecEmre**

E-posta: **emresb1999@gmail.com**

LinkedIn: **Emre Üstübeç**

## **9. Teşekkür:**

Bu eğitimi düzenleyen, gerçek hayat örnekleri üzerinden hem teorik hem de pratik bilgileri sunan
çok değerli eğitmenimiz **Kaan Can YILMAZ** eğitmenimize ve ücretsiz olarak sunan **BTK Akademi**'ye çok teşekkür ediyorum.

## **10. Lisans:**

Lisans:
📄 Lisans, MIT Lisansı altında paylaşılmıştır.
