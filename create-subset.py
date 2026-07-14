import os
import json
import random
import shutil

def create_coco_subset(src_dir, dest_dir, num_images=1000):
    src_img_dir = os.path.join(src_dir, "images")
    src_ann_file = os.path.join(src_dir, "annotations.json")
    
    dest_img_dir = os.path.join(dest_dir, "images")
    dest_ann_file = os.path.join(dest_dir, "annotations.json")
    
    os.makedirs(dest_img_dir, exist_ok=True)
    
    print(f"Orijinal etiketler okunuyor: {src_ann_file}")
    with open(src_ann_file, 'r', encoding='utf-8') as f:
        coco_data = json.load(f)
        
    images = coco_data.get('images', [])
    annotations = coco_data.get('annotations', [])
    categories = coco_data.get('categories', [])
    
    if len(images) <= num_images:
        print(f"Uyarı: Mevcut resim sayısı ({len(images)}) istenen miktardan az. Tümü kopyalanıyor.")
        sampled_images = images
    else:
        sampled_images = random.sample(images, num_images)
    
    # Adım 1: Yeni ID eşlemelerini oluştur (Eski ID -> Yeni ID)
    # COCO formatında ID'lerin kopmaması için yeniden indeksleme yapıyoruz
    id_mapping = {}
    new_images = []
    
    for new_id, img in enumerate(sampled_images, start=1):
        old_id = img['id']
        id_mapping[old_id] = new_id
        
        # Resim nesnesinin kopyasını al ve ID'sini güncelle
        new_img = img.copy()
        new_img['id'] = new_id
        new_images.append(new_img)
        
    # Adım 2: Sadece seçilen resimlere ait etiketleri filtrele ve image_id'leri güncelle
# Adım 2: Sadece seçilen resimlere ait etiketleri filtrele ve image_id'leri güncelle
    new_annotations = []
    ann_id_counter = 1
    
    for ann in annotations:
        old_image_id = ann['image_id']
        if old_image_id in id_mapping:
            new_ann = ann.copy()
            new_ann['id'] = ann_id_counter
            new_ann['image_id'] = id_mapping[old_image_id]
            new_ann['category_id'] = 0  # <-- Burayı ekledik! Gelen tüm ID'leri 0'a eşitliyoruz.
            new_annotations.append(new_ann)
            ann_id_counter += 1
            
    # Adım 3: Yeni JSON dosyasını oluştur ve kaydet
    # Modelin kafası karışmasın diye kategori listesini de elle 0 olarak güncelliyoruz.
    subset_coco = {
        "images": new_images,
        "annotations": new_annotations,
        "categories": [{"id": 0, "name": "drone"}] # <-- Burayı sabit olarak 0 yaptık!
    }
    
    with open(dest_ann_file, 'w', encoding='utf-8') as f:
        json.dump(subset_coco, f, indent=4, ensure_ascii=False)
        
    # Adım 4: Disk üzerindeki resim dosyalarını yeni klasöre kopyala
    print(f"{len(new_images)} adet resim kopyalanıyor...")
    copied_count = 0
    for img in sampled_images:
        file_name = img['file_name']
        src_img_path = os.path.join(src_img_dir, file_name)
        dest_img_path = os.path.join(dest_img_dir, file_name)
        
        if os.path.exists(src_img_path):
            shutil.copy(src_img_path, dest_img_path)
            copied_count += 1
        else:
            print(f"Hata: Resim klasörde bulunamadı -> {src_img_path}")
            
    print(f"İşlem tamamlandı! {copied_count} resim kopyalandı ve {dest_ann_file} başarıyla oluşturuldu.\n")

if __name__ == "__main__":
    BASE_SRC = "C:/Users/Alphan Elmas/Desktop/MyFiles/MyProjects/My-Company/Drone-Tracking/datasets/coco"
    BASE_DEST = "C:/Users/Alphan Elmas/Desktop/MyFiles/MyProjects/My-Company/Drone-Tracking/datasets/mini_coco"
    
    print("--- TRAIN SETİ OLUŞTURULUYOR ---")
    create_coco_subset(
        src_dir=os.path.join(BASE_SRC, "train"),
        dest_dir=os.path.join(BASE_DEST, "train"),
        num_images=1000
    )
    
    print("--- VAL SETİ OLUŞTURULUYOR ---")
    create_coco_subset(
        src_dir=os.path.join(BASE_SRC, "val"),
        dest_dir=os.path.join(BASE_DEST, "val"),
        num_images=200
    )