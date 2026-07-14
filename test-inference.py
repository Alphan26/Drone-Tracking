import cv2
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction

def run_sahi_yolo11_inference(image_path, model_path="yolov8n.pt"):
    print("YOLO8 modeli SAHI formatinda yukleniyor...")
    detection_model = AutoDetectionModel.from_pretrained(
        model_type="ultralytics",
        model_path=model_path,
        device=0,
        confidence_threshold=0.25
    )
    print("Inference basliyor")
    result = get_sliced_prediction(
        image_path,
        detection_model,
        slice_height=512,
        slice_width=512,
        overlap_height_ratio=0.2,
        overlap_width_ratio=0.2
    )
    print("Tahminler birlestiriliyor ve sonuc gorseller kaydediliyor.")
    result.export_visuals(
        export_dir="sahi_output/",
        file_name="sahi_yolo8_prediction"
    )
    print("Islem tamamlandi")

if __name__ == "__main__":
    test_image = "images/drone-3.jpg"

    try:
        run_sahi_yolo11_inference(test_image)
    except Exception as e:
        print(f"Hata olustu {e}")
  