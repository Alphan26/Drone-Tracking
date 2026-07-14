"""
COCO annotation dosyalarindaki category_id degerlerini yeniden esler (remap).

Yapilan degisiklik:
    category_id: 1 -> 0
    category_id: 2 -> 1

Bu islem hem "annotations" listesindeki her kaydin category_id alaninda,
hem de "categories" listesindeki her kategorinin "id" alaninda uygulanir.
Boylece iki liste birbiriyle tutarli kalir.

Kullanim:
    python remap_category_ids.py "C:\\Users\\Alphan Elmas\\Desktop\\MyFiles\\MyProjects\\My-Company\\Drone-Tracking\\datasets\\Drone-Vs-Bird"

Bu komut, verilen klasorun altindaki train/valid/test alt klasorlerinde
bulunan _annotations.coco.json dosyalarini otomatik bulup guncelleyecektir.

Not: Islem dosyayi DOGRUDAN uzerine yazar (in-place). Guvenlik icin
her dosyanin yaninda otomatik olarak bir .bak yedegi olusturulur.
"""

import json
import shutil
import sys
from pathlib import Path

# Eski id -> yeni id eslemesi
ID_MAP = {1: 0, 2: 1}

# Aranacak split klasor adlari ve olasi dosya adlari
SPLIT_FOLDERS = ["train", "valid", "test"]
ANNOTATION_FILENAMES = ["_annotations.coco.json", "_annotations_coco.json"]


def remap_annotation_file(json_path: Path, id_map: dict = ID_MAP, make_backup: bool = True) -> None:
    """Tek bir COCO annotation dosyasindaki category_id degerlerini yeniden esler."""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    if make_backup:
        backup_path = json_path.with_suffix(json_path.suffix + ".bak")
        shutil.copy2(json_path, backup_path)

    changed_annotations = 0
    for ann in data.get("annotations", []):
        old_id = ann.get("category_id")
        if old_id in id_map:
            ann["category_id"] = id_map[old_id]
            changed_annotations += 1

    changed_categories = 0
    for cat in data.get("categories", []):
        old_id = cat.get("id")
        if old_id in id_map:
            cat["id"] = id_map[old_id]
            changed_categories += 1

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"[OK] {json_path}")
    print(f"     -> {changed_annotations} annotation, {changed_categories} category guncellendi.")


def find_annotation_file(split_dir: Path) -> Path | None:
    """Bir split klasorunde (train/valid/test) annotation dosyasini bulur."""
    for fname in ANNOTATION_FILENAMES:
        candidate = split_dir / fname
        if candidate.exists():
            return candidate
    return None


def remap_dataset(dataset_root: str, splits: list = SPLIT_FOLDERS, id_map: dict = ID_MAP) -> None:
    """
    dataset_root altindaki train/valid/test klasorlerini gezip
    her birindeki annotation dosyasini gunceller.
    """
    root = Path(dataset_root)
    if not root.exists():
        print(f"[HATA] Klasor bulunamadi: {root}")
        return

    found_any = False
    for split in splits:
        split_dir = root / split
        if not split_dir.exists():
            print(f"[ATLA] '{split}' klasoru bulunamadi: {split_dir}")
            continue

        json_path = find_annotation_file(split_dir)
        if json_path is None:
            print(f"[ATLA] '{split}' icinde annotation dosyasi bulunamadi.")
            continue

        found_any = True
        remap_annotation_file(json_path, id_map=id_map)

    if not found_any:
        print("[UYARI] Hicbir annotation dosyasi bulunup guncellenemedi.")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Kullanim: python remap_category_ids.py <dataset_root_klasoru>")
        sys.exit(1)

    dataset_root_arg = sys.argv[1]
    remap_dataset(dataset_root_arg)