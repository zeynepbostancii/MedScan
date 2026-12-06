"""Eğitilmiş EfficientNet-B4 ile tahmin + Grad-CAM ısı haritası.

Kullanım:
    python src/gradcam.py --model MedScan_B4.pt --image ornek.png [--target COVID] [--mask]
"""
import argparse

import cv2
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from torchvision import transforms

SINIFLAR = ['NORMAL', 'PNEUMONIA', 'COVID']
IMAGE_SIZE = 224


def model_yukle(yol):
    model = timm.create_model('efficientnet_b4', pretrained=False, num_classes=len(SINIFLAR))
    model.load_state_dict(torch.load(yol, map_location='cpu'))
    return model.eval()


def eliptik_maske(h, w):
    """Görüntü kenarlarındaki yazı/işaretleri gizleyen, akciğerleri kapsayan elips."""
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (int(w * 0.48), int(h * 0.48)), 0, 0, 360, 255, -1)
    return m


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--target', choices=SINIFLAR, help='Isı haritasının hedef sınıfı (varsayılan: tahmin)')
    p.add_argument('--mask', action='store_true', help='Kenarları eliptik maskeyle karart')
    p.add_argument('--out', default='gradcam_sonuc.png')
    a = p.parse_args()

    model = model_yukle(a.model)
    img = np.array(Image.open(a.image).convert('RGB').resize((IMAGE_SIZE, IMAGE_SIZE)))
    maske = eliptik_maske(IMAGE_SIZE, IMAGE_SIZE) if a.mask else None
    if maske is not None:
        img[maske == 0] = 0

    tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    x = tf(Image.fromarray(img)).unsqueeze(0)

    with torch.no_grad():
        olasilik = torch.softmax(model(x), dim=1)[0]
    tahmin = int(olasilik.argmax())
    hedef = SINIFLAR.index(a.target) if a.target else tahmin
    print('Olasılıklar: ' + ', '.join(f'{s} %{p*100:.1f}' for s, p in zip(SINIFLAR, olasilik.tolist())))
    print(f'Tahmin: {SINIFLAR[tahmin]}')

    cam = GradCAM(model=model, target_layers=[model.conv_head])
    harita = cam(input_tensor=x, targets=[ClassifierOutputTarget(hedef)])[0]
    if maske is not None:
        harita[maske == 0] = 0
    gorsel = show_cam_on_image(np.float32(img) / 255.0, harita, use_rgb=True)

    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    ax[0].imshow(img); ax[0].set_title('Girdi'); ax[0].axis('off')
    ax[1].imshow(gorsel); ax[1].set_title(f'Grad-CAM ({SINIFLAR[hedef]})'); ax[1].axis('off')
    plt.suptitle(f'Tahmin: {SINIFLAR[tahmin]} (%{olasilik[tahmin]*100:.1f})')
    plt.tight_layout(); plt.savefig(a.out, dpi=150)
    print(f'Kaydedildi: {a.out}')


if __name__ == '__main__':
    main()
