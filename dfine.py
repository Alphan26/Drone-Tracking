import torch
from PIL import Image, ImageDraw
from transformers import pipeline

print("DFINE modeli Hugging Face uzerinden yukleniyor")
device = 0 if torch.cuda.is_available() else -1
detector = pipeline("object-detection", model="ustc-community/dfine-nano-coco", device=device)

image_path = "images/drone-3.jpg"
image = Image.open(image_path)

print("DFINE tahmini baslatiliyor")
predictions = detector(image, threshold=0.50)
print(f"TESPIT SONUCLARI ({len(predictions)} nesne bulundu)")

draw = ImageDraw.Draw(image)

for pred in predictions:
    box = pred["box"]
    score = pred["score"]
    label = pred["label"]

    print(f"Nesne: {label} | Guven skoru: %{score*100:.2f}")

    xmin, ymin, xmax, ymax = box["xmin"], box["ymin"], box["xmax"], box["ymax"]

    draw.rectangle([(xmin, ymin),(xmax,ymax)], outline="red", width=3)
    draw.text((xmin, ymin - 12), f"{label} {score:.2f}", fill="red")

output_path = "dfine_prediction.png"
image.save(output_path)
print(f"\nSonuç görseli '{output_path}' olarak kaydedildi.")

# Görseli ekranda aç (VS Code içinde veya Windows fotoğraf görüntüleyicide açılır)
image.show()