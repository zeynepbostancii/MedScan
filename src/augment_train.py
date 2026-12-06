"""Yalnızca eğitim setini çevrimdışı olarak 3 katına çıkarır (val/test dokunulmaz).

Kullanım:
    python src/augment_train.py --train data/Final_Dataset/train --factor 3
"""
import argparse
import os

import cv2
from tqdm import tqdm

from transforms import train_transform


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train', default='data/Final_Dataset/train')
    p.add_argument('--factor', type=int, default=3)
    a = p.parse_args()

    for sinif in sorted(os.listdir(a.train)):
        klasor = os.path.join(a.train, sinif)
        if not os.path.isdir(klasor):
            continue
        # Daha önce üretilmiş kopyaları tekrar çoğaltma
        resimler = [f for f in os.listdir(klasor)
                    if f.lower().endswith(('.png', '.jpg', '.jpeg')) and '_aug' not in f]
        for ad in tqdm(resimler, desc=sinif):
            img = cv2.imread(os.path.join(klasor, ad))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            kok, uzanti = os.path.splitext(ad)
            for i in range(a.factor):
                out = train_transform(image=img)['image']
                cv2.imwrite(os.path.join(klasor, f'{kok}_aug{i}{uzanti}'),
                            cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
    print('[BAŞARILI] Eğitim seti artırıldı.')


if __name__ == '__main__':
    main()
