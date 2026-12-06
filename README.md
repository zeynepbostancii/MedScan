# MedScan AI — Göğüs Röntgeni Sınıflandırma (NORMAL / PNEUMONIA / COVID)

Göğüs röntgeni (CXR) görüntülerini **NORMAL**, **PNEUMONIA** ve **COVID** olarak sınıflandıran,
kararını **Grad-CAM** ısı haritasıyla açıklayan bir derin öğrenme projesi.
Bir hackathon hazırlığı kapsamında ekip olarak geliştirildi.

## Ne yaptık?

1. **Veri birleştirme:** İki açık veri setini tek bir havuzda topladık (toplam 21.009 görüntü).
   Klasörleri yalnızca izin verilen yollar üzerinden okuduk (whitelist), böylece akciğer maskeleri görüntülerle karışmadı.
2. **Bölme:** Havuzu sabit tohumla (seed 42) %80 eğitim, %10 doğrulama, %10 test olarak ayırdık.
3. **Ön işleme ve veri artırma:** CLAHE ile kontrast iyileştirme; eğitim setine yatay çevirme,
   parlaklık/kontrast ve küçük kaydırma–ölçek–döndürme uygulayıp seti çevrimdışı olarak **3 katına** çıkardık.
   Doğrulama ve test setlerine artırma uygulanmadı.
4. **Model:** `timm` ile **EfficientNet-B4**, 3 sınıf, 224×224 girdi.
5. **Açıklanabilirlik:** Grad-CAM ile modelin röntgenin hangi bölgesine baktığını görselleştirdik.
   Kenarlardaki yazı ve işaretlerin modeli yanıltmasını incelemek için isteğe bağlı **eliptik maske** ekledik.

| Sınıf | Kaynak klasörler |
|---|---|
| COVID | COVID-19 Radiography Database → COVID |
| NORMAL | COVID-19 Radiography Database → Normal, Chest X-Ray (Pneumonia) → NORMAL |
| PNEUMONIA | COVID-19 Radiography Database → Viral Pneumonia, Chest X-Ray (Pneumonia) → PNEUMONIA |

## Repo yapısı

```
src/
  transforms.py      # CLAHE + Albumentations pipeline'ları
  prepare_data.py    # veri setlerini birleştirme ve train/val/test bölme
  augment_train.py   # eğitim setini çevrimdışı 3x artırma
  gradcam.py         # tahmin + Grad-CAM ısı haritası
notebooks/
  evaluate.ipynb     # Colab: test ölçümü, veri sızıntısı analizi, Grad-CAM örnekleri
requirements.txt
```

## Kullanım

```bash
pip install -r requirements.txt

# 1) Verileri data/ altına indirin (aşağıdaki veri setleri), sonra:
python src/prepare_data.py --root data --out data/Final_Dataset

# 2) Eğitim setini 3 katına çıkarın
cd src && python augment_train.py --train ../data/Final_Dataset/train --factor 3

# 3) Eğitilmiş modelle tahmin ve ısı haritası
python gradcam.py --model MedScan_B4.pt --image ornek.png --target COVID --mask
```

Değerlendirme ve sızıntı analizi için `notebooks/evaluate.ipynb` dosyasını Colab'da açıp
ayarlar hücresindeki yolları düzenleyerek çalıştırın. Not defteri test setini ölçer, eğitim ve test
arasında aynı ya da çok benzer röntgenleri perceptual hash ile bulur ve modeli bu görüntüler
çıkarılmış temiz test setinde yeniden ölçer.

Sınıf sırası: `0 = NORMAL`, `1 = PNEUMONIA`, `2 = COVID`.

## Notlar ve bilinen sınırlamalar

- **Eğitim kodu ve ağırlıklar bu repoda yok.** Model eğitimi ekip arkadaşım tarafından ayrı bir not defterinde yapıldı;
  eğitilmiş ağırlıklar (~71 MB) boyut nedeniyle eklenmedi.
- **Olası veri sızıntısı:** COVID-19 Radiography Database'in Normal ve Viral Pneumonia görüntülerinin bir kısmı
  Chest X-Ray (Pneumonia) veri setinden alınmıştır. İki set birleştirildiği için aynı görüntü hem eğitim hem test
  setine düşmüş olabilir; bu yüzden test sonuçları iyimser çıkabilir. `notebooks/evaluate.ipynb` bu
  görüntüleri perceptual hash ile bulup temiz test setinde ayrıca ölçüm yapar.
- EfficientNet-B4'ün özgün çözünürlüğü 380×380'dir; hız için 224×224 kullanıldı.
- Eğitimde CLAHE uygulanırken `gradcam.py` notebook'taki çıkarım adımını izler (yalnızca yeniden boyutlandırma + ImageNet normalizasyonu).
- Bu proje eğitim amaçlıdır; **tıbbi tanı için kullanılamaz.**

## Veri setleri

Veriler repoya eklenmemiştir, kaynaklarından indirilmelidir:

- **COVID-19 Radiography Database** (Kaggle). Atıf:
  M.E.H. Chowdhury et al., "Can AI help in screening Viral and COVID-19 pneumonia?", *IEEE Access*, vol. 8, pp. 132665–132676, 2020;
  T. Rahman et al., "Exploring the Effect of Image Enhancement Techniques on COVID-19 Detection using Chest X-ray Images", arXiv:2012.02238, 2020.
- **Chest X-Ray Images (Pneumonia)** — Kaggle, paultimothymooney/chest-xray-pneumonia.

## Teknolojiler

PyTorch · timm (EfficientNet-B4) · Albumentations · OpenCV · pytorch-grad-cam · split-folders
