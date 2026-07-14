#!/usr/bin/env python3
"""
WOSDETC annotation formatini D-FINE (COCO detection format) icin donusturur.

WOSDETC format (her .txt dosyasinda, videoyla ayni isimde):
    framenum num_objs_in_frame obj1_x_left obj1_y_top obj1_w obj1_h obj1_class ...

Yapilanlar:
    1. Her video dosyasindan (avi/mp4/mpg) ilgili frame'ler cikarilir (sadece
       annotation'da gecen frame numaralari -> gereksiz disk kullanimi olmaz)
    2. COCO formatinda images / annotations / categories json'lari uretilir
    3. Train / val split otomatik yapilir (video bazinda, frame bazinda degil,
       boylece ayni videonun frame'leri hem train hem val'e sizmaz)

Kullanim:
    python wosdetc_to_coco.py \
        --videos_dir /path/to/videos \
        --annotations_dir /path/to/annotations \
        --output_dir /path/to/output \
        --val_ratio 0.15

Cikti yapisi:
    output_dir/
        train/
            images/*.jpg
            annotations.json
        val/
            images/*.jpg
            annotations.json

D-FINE custom dataset config'inde bu iki klasoru ve json'lari gostermen yeterli
(coco_detection.yml benzeri bir yaml'da img_folder / ann_file alanlarini
train ve val icin bu path'lere ayarla).
"""

import argparse
import json
import os
import random
import sys
from pathlib import Path

import cv2

VIDEO_EXTENSIONS = [".avi", ".mp4", ".mpg", ".mov", ".mkv"]

# Veriyi bolduk
# Videoyu bulduk

def find_video_file(videos_dir: Path, stem: str):
    """Annotation dosyasinin stem'ine (uzantisiz adina) karsilik gelen videoyu bulur."""
    for ext in VIDEO_EXTENSIONS:
        candidate = videos_dir / f"{stem}{ext}"
        if candidate.exists():
            return candidate
    # buyuk/kucuk harf farklarina karsi esnek arama
    for f in videos_dir.iterdir():
        if f.stem.lower() == stem.lower() and f.suffix.lower() in VIDEO_EXTENSIONS:
            return f
    return None


def parse_annotation_file(txt_path: Path):
    """
    Her satiri parse eder, dondurur:
        { frame_num: [ (x, y, w, h, class_name), ... ] }
    """
    frame_objects = {}
    with open(txt_path, "r") as f:
        for line_no, raw_line in enumerate(f, 1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            try:
                frame_num = int(parts[0])
                num_objs = int(parts[1])
            except (ValueError, IndexError):
                print(f"  [!] {txt_path.name} satir {line_no}: parse edilemedi, atlaniyor -> {line}")
                continue

            objs = []
            idx = 2
            for _ in range(num_objs):
                if idx + 4 >= len(parts):
                    print(f"  [!] {txt_path.name} satir {line_no}: eksik alan, atlaniyor")
                    break
                x, y, w, h = map(int, parts[idx:idx + 4])
                cls = parts[idx + 4]
                objs.append((x, y, w, h, cls))
                idx += 5

            frame_objects[frame_num] = objs
    return frame_objects


def extract_frames(video_path: Path, frame_numbers, out_images_dir: Path, prefix: str):
    """
    Verilen frame numaralarini videodan cikarir ve jpg olarak kaydeder.
    Donen deger: { frame_num: (filename, width, height) }
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"  [!] Video acilamadi: {video_path}")
        return {}

    saved = {}
    wanted = set(frame_numbers)
    frame_idx = 0
    max_wanted = max(wanted) if wanted else -1

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx in wanted:
            h, w = frame.shape[:2]
            filename = f"{prefix}_{frame_idx:06d}.jpg"
            out_path = out_images_dir / filename
            cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
            saved[frame_idx] = (filename, w, h)
        frame_idx += 1
        if frame_idx > max_wanted:
            break

    cap.release()
    missing = wanted - set(saved.keys())
    if missing:
        print(f"  [!] {video_path.name}: {len(missing)} frame videoda bulunamadi "
              f"(annotation dosyasi videodan uzun/farkli olabilir) -> ornek: {sorted(missing)[:5]}")
    return saved


def build_coco(entries, categories):
    """entries: list of dicts with keys image, annotations(list of (x,y,w,h,cls))"""
    cat_name_to_id = {name: i + 1 for i, name in enumerate(categories)}

    images = []
    annotations = []
    ann_id = 1

    for img_id, e in enumerate(entries, 1):
        images.append({
            "id": img_id,
            "file_name": e["file_name"],
            "width": e["width"],
            "height": e["height"],
        })
        for (x, y, w, h, cls) in e["objects"]:
            if cls not in cat_name_to_id:
                # beklenmeyen yeni sinif gorulursen otomatik ekle
                cat_name_to_id[cls] = len(cat_name_to_id) + 1
            annotations.append({
                "id": ann_id,
                "image_id": img_id,
                "category_id": cat_name_to_id[cls],
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
            })
            ann_id += 1

    categories_out = [{"id": cid, "name": name} for name, cid in
                       sorted(cat_name_to_id.items(), key=lambda kv: kv[1])]

    return {
        "images": images,
        "annotations": annotations,
        "categories": categories_out,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos_dir", required=True, type=Path)
    ap.add_argument("--annotations_dir", required=True, type=Path)
    ap.add_argument("--output_dir", required=True, type=Path)
    ap.add_argument("--val_ratio", type=float, default=0.15, help="video bazinda validation orani")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    random.seed(args.seed)

    ann_files = sorted(args.annotations_dir.glob("*.txt")) # burda glob fonksiyonu bilmedigim bir fonksiyon
    if not ann_files:
        print(f"[!] {args.annotations_dir} icinde .txt dosyasi bulunamadi.")
        sys.exit(1)

    print(f"{len(ann_files)} annotation dosyasi bulundu.")
    # Elimizdeki veriyi train ve validationa bolduk
    # video bazinda train/val split
    stems = [f.stem for f in ann_files]
    random.shuffle(stems)
    n_val = max(1, int(len(stems) * args.val_ratio))
    val_stems = set(stems[:n_val])
    train_stems = set(stems[n_val:])
    print(f"Train video: {len(train_stems)} | Val video: {len(val_stems)}")

    all_categories = set()
    split_entries = {"train": [], "val": []}

    for txt_path in ann_files:
        stem = txt_path.stem
        split = "val" if stem in val_stems else "train"

        video_path = find_video_file(args.videos_dir, stem)
        if video_path is None:
            print(f"  [!] {stem}: eslesen video bulunamadi, atlaniyor")
            continue

        frame_objects = parse_annotation_file(txt_path)   # Burayi anlamadim
        if not frame_objects:
            print(f"  [!] {stem}: annotation bos, atlaniyor")
            continue

        out_images_dir = args.output_dir / split / "images"
        out_images_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{split}] {stem}: {len(frame_objects)} frame cikariliyor -> {video_path.name}")
        saved = extract_frames(video_path, frame_objects.keys(), out_images_dir, prefix=stem)

        for frame_num, (filename, w, h) in saved.items():
            objs = frame_objects[frame_num]
            for (_, _, _, _, cls) in objs:
                all_categories.add(cls)
            split_entries[split].append({
                "file_name": filename,
                "width": w,
                "height": h,
                "objects": objs,
            })

    categories = sorted(all_categories)
    print(f"\nBulunan siniflar: {categories}")

    for split in ["train", "val"]:
        entries = split_entries[split]
        if not entries:
            print(f"[!] {split} split'i bos, json uretilmiyor")
            continue
        coco = build_coco(entries, categories)
        out_json = args.output_dir / split / "annotations.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        with open(out_json, "w") as f:
            json.dump(coco, f)
        print(f"{split}: {len(coco['images'])} goruntu, {len(coco['annotations'])} kutu -> {out_json}")

    print("\nBitti. D-FINE config'inde train/val icin img_folder ve ann_file alanlarini "
          "asagidaki gibi ayarla:")
    print(f"  train img_folder: {args.output_dir / 'train' / 'images'}")
    print(f"  train ann_file  : {args.output_dir / 'train' / 'annotations.json'}")
    print(f"  val   img_folder: {args.output_dir / 'val' / 'images'}")
    print(f"  val   ann_file  : {args.output_dir / 'val' / 'annotations.json'}")


if __name__ == "__main__":
    main()