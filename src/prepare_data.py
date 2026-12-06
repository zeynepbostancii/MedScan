"""İki açık veri setini tek havuzda birleştirir ve %80/%10/%10 böler.

Kullanım:
    python src/prepare_data.py --root data --out data/Final_Dataset
`root` altında şu klasörler beklenir:
    COVID-19_Radiography_Dataset/{COVID,Normal,Viral Pneumonia}/images
    Raw_Pneumonia/{train,val,test}/{NORMAL,PNEUMONIA}
Yalnızca izin verilen klasörler okunur (whitelist), böylece maske dosyaları
görüntülerle karışmaz.
"""
import argparse
import os
import shutil

import splitfolders
from tqdm import tqdm

GECERLI_UZANTILAR = ('.jpg', '.jpeg', '.png')


def kaynak_listesi(root):
    covid = os.path.join(root, 'COVID-19_Radiography_Dataset')
    raw = os.path.join(root, 'Raw_Pneumonia')
    liste = [
        (os.path.join(covid, 'COVID', 'images'), 'COVID'),
        (os.path.join(covid, 'Normal', 'images'), 'NORMAL'),
        (os.path.join(covid, 'Viral Pneumonia', 'images'), 'PNEUMONIA'),
    ]
    for bolum in ('train', 'val', 'test'):
        for sinif in ('NORMAL', 'PNEUMONIA'):
            liste.append((os.path.join(raw, bolum, sinif), sinif))
    return liste


def havuz_olustur(kaynaklar, hedef):
    os.makedirs(hedef, exist_ok=True)
    toplam = 0
    for kaynak, sinif in kaynaklar:
        if not os.path.isdir(kaynak):
            print(f'[UYARI] Bulunamadı, atlanıyor: {kaynak}')
            continue
        sinif_hedef = os.path.join(hedef, sinif)
        os.makedirs(sinif_hedef, exist_ok=True)
        dosyalar = [f for f in os.listdir(kaynak)
                    if os.path.isfile(os.path.join(kaynak, f))
                    and f.lower().endswith(GECERLI_UZANTILAR)]
        etiket = os.path.basename(os.path.dirname(kaynak))
        print(f'[BİLGİ] {etiket}/{os.path.basename(kaynak)} -> {sinif} ({len(dosyalar)} dosya)')
        for f in tqdm(dosyalar, leave=False):
            # Kaynak adını öne ekleyerek isim çakışmalarını önle
            hedef_yol = os.path.join(sinif_hedef, f'{etiket}_{f}')
            if not os.path.exists(hedef_yol):
                shutil.copy2(os.path.join(kaynak, f), hedef_yol)
                toplam += 1
    print(f'[BAŞARILI] Havuza {toplam} görüntü eklendi.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', default='data')
    p.add_argument('--pool', default='data/Temiz_Egitim_Verisi')
    p.add_argument('--out', default='data/Final_Dataset')
    p.add_argument('--seed', type=int, default=42)
    a = p.parse_args()

    havuz_olustur(kaynak_listesi(a.root), a.pool)
    splitfolders.ratio(a.pool, output=a.out, seed=a.seed, ratio=(0.8, 0.1, 0.1), move=False)
    print(f'[BAŞARILI] Train/Val/Test bölündü: {a.out}')


if __name__ == '__main__':
    main()
