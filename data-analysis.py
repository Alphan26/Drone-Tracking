import json
import matplotlib.pyplot as plt
from collections import Counter

with open("datasets\drone-detection-new.v5-new-train.coco\\valid\_annotations.coco.json","r") as f:
    coco_data = json.load(f)

categories = {cat["id"] : cat["name"] for cat in coco_data["categories"]}
print("Veri setindeki siniflar", categories)

annotation_counts = Counter([ann["category_id"] for ann in coco_data["annotations"]])

for cat_id, count in annotation_counts.items():
    print(f"Sinif: {categories[cat_id]} => Toplam etiket sayisi: {count}")
