"""Ön işleme ve veri artırma pipeline'ları (Albumentations)."""
import albumentations as A
import cv2

IMAGE_SIZE = 224

# Eğitim seti: CLAHE ile kontrast iyileştirme + hafif geometrik/ışık çeşitlendirmesi
train_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    # Kemik ve yumuşak doku sınırlarını belirginleştiren adaptif histogram eşitleme
    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
    A.HorizontalFlip(p=0.5),
    # Farklı doz/ışınlama koşullarını taklit eder
    A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.2),
    # Çekim sırasındaki küçük duruş farklarını taklit eder
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.05, rotate_limit=10,
                       border_mode=cv2.BORDER_CONSTANT, p=0.5),
])

# Doğrulama/test seti: yalnızca ön işleme, artırma yok
val_test_transform = A.Compose([
    A.Resize(IMAGE_SIZE, IMAGE_SIZE),
    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1.0),
])
