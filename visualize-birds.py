import json
import os
import cv2
import matplotlib.pyplot as plt

# 1. Dosya Yollarını Tanımla
# Not: Klasör isimlerini (datasets/train vb.) kendi yapına göre güncelle
ANNOTATIONS_PATH = "datasets\Drone-Vs-Bird\\train\_annotations.coco.json" 
IMAGES_DIR = "datasets\Drone-Vs-Bird\\train"

with open(ANNOTATIONS_PATH, "r") as f:
    coco_data = json.load(f)

# Görselleri ID'lerine göre hızlıca bulmak için bir sözlük oluşturalım
images_dict = {img['id']: img for img in coco_data['images']}

# Sınıf 0 ve Sınıf 1 için birer örnek etiket bulalım
example_0 = None
example_1 = None

print("Toplam image dosya sayisi, ",len(coco_data["images"]))
print("Toplam annotation dosya sayisi", len(coco_data["annotations"]))

for ann in coco_data['annotations']:
    if ann['category_id'] == 1 and example_0 is None:
        example_0 = ann
    if ann['category_id'] == 2 and example_1 is None:
        example_1 = ann
    if example_0 and example_1:
        break

examples = [("Sınıf 0 (Bird)", example_0), ("Sınıf 1 (Bird)", example_1)]

# Plot ayarları
fig, axes = plt.subplots(1, 2, figsize=(14, 7))

for idx, (title, ann) in enumerate(examples):
    if ann is None:
        print(f"{title} için örnek bulunamadı!")
        continue
        
    # Görsel detaylarını al
    img_info = images_dict[ann['image_id']]
    img_path = os.path.join(IMAGES_DIR, img_info['file_name'])
    
    # Görseli oku ve RGB'ye çevir (OpenCV varsayılan olarak BGR okur)
    img = cv2.imread(img_path)
    if img is None:
        print(f"Görsel yüklenemedi: {img_path}")
        continue
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # COCO Bounding Box formatı: [x_min, y_min, width, height]
    bbox = ann['bbox']
    x, y, w, h = int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])
    
    # Kutuyu görsel üzerine çiz (Kırmızı renk, kalınlık 3)
    cv2.rectangle(img, (x, y), (x + w, y + h), (255, 0, 0), 3)
    
    # Görseli subplot'a ekle
    axes[idx].imshow(img)
    axes[idx].set_title(f"{title}\nDosya: {img_info['file_name']}")
    axes[idx].axis('off')

plt.tight_layout()
plt.show()