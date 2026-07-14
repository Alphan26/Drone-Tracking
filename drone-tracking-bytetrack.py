"""
D-FINE-S (TensorRT) + ByteTrack ile uctan uca drone/kus takip pipeline'i.
Latency ve FPS ölçümleri dahildir.

Kurulum:
    pip3 install supervision

Kullanim:
    - video_path degiskenini kendi video dosyanizla degistirin
    - canli kamera icin video_path = 0 (ya da /dev/video1 gibi index) yapin
    - class_names sozlugunu kendi egitim veri setinizdeki sinif sirasina gore duzenleyin
"""

import cv2
import numpy as np
import tensorrt as trt
import pycuda.driver as cuda
import pycuda.autoinit  # noqa: F401
import time
import supervision as sv
from collections import deque


class PerformanceMonitor:
    """Performans ölçümleri için yardımcı sınıf"""
    
    def __init__(self, window_size=30):
        self.window_size = window_size
        self.timings = {
            'read': deque(maxlen=window_size),
            'preprocess': deque(maxlen=window_size),
            'inference': deque(maxlen=window_size),
            'postprocess': deque(maxlen=window_size),
            'tracking': deque(maxlen=window_size),
            'annotation': deque(maxlen=window_size),
            'write': deque(maxlen=window_size),
            'total': deque(maxlen=window_size)
        }
        self.frame_count = 0
        self.start_time = time.time()
    
    def start_timer(self):
        """Zaman ölçümü başlat"""
        return time.time()
    
    def measure(self, name, start_time):
        """Belirtilen işlemin süresini ölç"""
        elapsed = (time.time() - start_time) * 1000  # milisaniye
        self.timings[name].append(elapsed)
        return elapsed
    
    def measure_total(self, start_time):
        """Toplam frame süresini ölç"""
        elapsed = (time.time() - start_time) * 1000
        self.timings['total'].append(elapsed)
        self.frame_count += 1
        return elapsed
    
    def get_stats(self, name):
        """Belirtilen işlemin istatistiklerini getir"""
        if not self.timings[name]:
            return None
        values = list(self.timings[name])
        return {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': min(values),
            'max': max(values),
            'p95': np.percentile(values, 95),
            'p99': np.percentile(values, 99)
        }
    
    def get_fps(self):
        """Anlık FPS değerini getir"""
        if not self.timings['total']:
            return 0
        return 1000 / np.mean(list(self.timings['total']))
    
    def print_summary(self):
        """Özet raporu yazdır"""
        total_time = time.time() - self.start_time
        
        print("\n" + "=" * 70)
        print(" PERFORMANS RAPORU")
        print("=" * 70)
        print(f" Toplam Frame       : {self.frame_count}")
        print(f" Toplam Süre        : {total_time:.2f} saniye")
        print(f" Ortalama FPS       : {self.frame_count / total_time:.2f}")
        print("\n" + "-" * 70)
        print(" İŞLEM SÜRELERİ (milisaniye)")
        print("-" * 70)
        print(f"{'İşlem':15} {'Ortalama':>10} {'Std':>8} {'Min':>8} {'Max':>8} {'P95':>8} {'P99':>8}")
        print("-" * 70)
        
        for name in self.timings.keys():
            stats = self.get_stats(name)
            if stats:
                print(f"{name:15} {stats['mean']:10.2f} {stats['std']:8.2f} "
                      f"{stats['min']:8.2f} {stats['max']:8.2f} "
                      f"{stats['p95']:8.2f} {stats['p99']:8.2f}")
            else:
                print(f"{name:15} {'N/A':>10} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8} {'N/A':>8}")
        
        print("=" * 70)
        
        # Pipeline analizi (sadece mevcut verilerle)
        total_stats = self.get_stats('total')
        if total_stats:
            total_mean = total_stats['mean']
            print(f"\n Pipeline Analizi (toplam süre: {total_mean:.2f}ms):")
            
            inference_stats = self.get_stats('inference')
            if inference_stats:
                print(f"  - Inference     : {inference_stats['mean']/total_mean*100:.1f}%")
            
            tracking_stats = self.get_stats('tracking')
            if tracking_stats:
                print(f"  - Tracking      : {tracking_stats['mean']/total_mean*100:.1f}%")
            
            annotation_stats = self.get_stats('annotation')
            if annotation_stats:
                print(f"  - Annotation    : {annotation_stats['mean']/total_mean*100:.1f}%")
            
            read_stats = self.get_stats('read')
            if read_stats:
                print(f"  - Read          : {read_stats['mean']/total_mean*100:.1f}%")
            
            write_stats = self.get_stats('write')
            if write_stats:
                print(f"  - Write         : {write_stats['mean']/total_mean*100:.1f}%")
            
            postprocess_stats = self.get_stats('postprocess')
            if postprocess_stats:
                print(f"  - Postprocess   : {postprocess_stats['mean']/total_mean*100:.1f}%")
        
        print("=" * 70)


class TRTDetector:
    """TensorRT engine'i yukler, her frame icin preprocess + inference yapar."""
    
    def __init__(self, engine_path: str, conf_thresh: float = 0.5, input_size: int = 640):
        self.conf_thresh = conf_thresh
        self.input_size = input_size

        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as runtime:
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()
        self.stream = cuda.Stream()

        self.outputs = []
        self.input_size_binding = None
        self.input_data_binding = None

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = self.engine.get_tensor_shape(name)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            size = trt.volume(shape)

            host_mem = cuda.pagelocked_empty(size, dtype=dtype)
            cuda_mem = cuda.mem_alloc(host_mem.nbytes)
            self.context.set_tensor_address(name, int(cuda_mem))

            binding = {"name": name, "host": host_mem, "cuda": cuda_mem, "dtype": dtype}

            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                if "size" in name.lower():
                    self.input_size_binding = binding
                else:
                    self.input_data_binding = binding
            else:
                self.outputs.append(binding)

        if self.input_data_binding is None:
            raise RuntimeError("Ana goruntu input tensor'u bulunamadi.")

        print(f"[INFO] Engine yuklendi: {engine_path}")
        print(f"[INFO] Output tensorlar: {[o['name'] for o in self.outputs]}")

    def _preprocess(self, frame: np.ndarray):
        """Görüntü ön işleme"""
        h, w = frame.shape[:2]
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return np.ascontiguousarray(img), (h, w)

    def infer(self, frame: np.ndarray, monitor=None):
        """Inference işlemini gerçekleştir"""
        # Preprocess
        if monitor:
            pre_start = monitor.start_timer()
        
        img_data, (h, w) = self._preprocess(frame)
        
        if monitor:
            monitor.measure('preprocess', pre_start)

        if self.input_size_binding is not None:
            size_dtype = self.input_size_binding["dtype"]
            np.copyto(self.input_size_binding["host"], np.array([h, w], dtype=size_dtype))
            cuda.memcpy_htod_async(self.input_size_binding["cuda"], self.input_size_binding["host"], self.stream)

        data_dtype = self.input_data_binding["dtype"]
        np.copyto(self.input_data_binding["host"], img_data.ravel().astype(data_dtype))
        cuda.memcpy_htod_async(self.input_data_binding["cuda"], self.input_data_binding["host"], self.stream)

        self.context.execute_async_v3(stream_handle=self.stream.handle)

        for out in self.outputs:
            cuda.memcpy_dtoh_async(out["host"], out["cuda"], self.stream)
        self.stream.synchronize()

        boxes = scores = labels = None
        for out in self.outputs:
            n = out["name"].lower()
            if "box" in n:
                boxes = out["host"].reshape(-1, 4).astype(np.float32).copy()
            elif "score" in n:
                scores = out["host"].astype(np.float32).copy()
            elif "label" in n:
                labels = out["host"].astype(np.int32).copy()

        if boxes is None or scores is None:
            return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32)

        if labels is None:
            labels = np.zeros_like(scores, dtype=np.int32)

        mask = scores > self.conf_thresh
        return boxes[mask], scores[mask], labels[mask]


class DroneTracker:
    """Drone/kus takip sistemi"""
    
    def __init__(self, engine_path: str, class_names: dict, conf_thresh: float = 0.5):
        self.detector = TRTDetector(engine_path, conf_thresh)
        self.tracker = sv.ByteTrack()
        self.box_annotator = sv.BoxAnnotator()
        self.label_annotator = sv.LabelAnnotator()
        self.class_names = class_names
        self.monitor = PerformanceMonitor()
        
    def process_frame(self, frame: np.ndarray):
        """Tek bir frame'i işle"""
        frame_time = self.monitor.start_timer()
        
        # 1. Inference (detection) - preprocess içeride ölçülüyor
        infer_start = self.monitor.start_timer()
        boxes, scores, labels = self.detector.infer(frame, self.monitor)
        self.monitor.measure('inference', infer_start)
        
        # 2. Postprocessing
        post_start = self.monitor.start_timer()
        if len(boxes) > 0:
            detections = sv.Detections(xyxy=boxes, confidence=scores, class_id=labels)
        else:
            detections = sv.Detections.empty()
        self.monitor.measure('postprocess', post_start)
        
        # 3. Tracking
        track_start = self.monitor.start_timer()
        detections = self.tracker.update_with_detections(detections)
        self.monitor.measure('tracking', track_start)
        
        # 4. Annotation
        annot_start = self.monitor.start_timer()
        labels_text = [
            f"#{tid} {self.class_names.get(int(cid), str(cid))} {conf:.2f}"
            for tid, cid, conf in zip(detections.tracker_id, detections.class_id, detections.confidence)
        ]
        
        annotated = self.box_annotator.annotate(scene=frame.copy(), detections=detections)
        annotated = self.label_annotator.annotate(scene=annotated, detections=detections, labels=labels_text)
        self.monitor.measure('annotation', annot_start)
        
        # 5. Toplam süre
        self.monitor.measure_total(frame_time)
        
        return annotated
    
    def get_performance_report(self):
        """Performans raporunu al"""
        return self.monitor.print_summary()


def main():
    # --- Ayarlar ---
    engine_path = "dfine_s_coco_fp16.engine"
    video_path = "drone-video-2.mp4"      # canli kamera icin: 0
    output_path = "output_tracked.mp4"
    conf_thresh = 0.5
    display_fps_interval = 30  # Her 30 frame'de bir FPS göster
    
    # Egitim veri setinizdeki class_id sirasina gore duzenleyin
    class_names = {0: "drone", 1: "bird"}
    
    # Tracker oluştur
    tracker = DroneTracker(engine_path, class_names, conf_thresh)
    
    # Video kaynağını aç
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Video/kamera acilamadi: {video_path}")
    
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))
    
    print(f"[INFO] Video açıldı: {w}x{h}, {fps_in:.2f} FPS")
    print("[INFO] İşlem başlıyor...")
    print("-" * 70)
    
    frame_count = 0
    
    try:
        while True:
            # Frame oku
            read_start = time.time()
            ret, frame = cap.read()
            if not ret:
                break
            tracker.monitor.measure('read', read_start)
            
            # Frame'i işle
            annotated = tracker.process_frame(frame)
            
            # Yaz
            write_start = time.time()
            writer.write(annotated)
            tracker.monitor.measure('write', write_start)
            
            frame_count += 1
            
            # Periyodik FPS gösterimi
            if frame_count % display_fps_interval == 0:
                fps = tracker.monitor.get_fps()
                total_stats = tracker.monitor.get_stats('total')
                infer_stats = tracker.monitor.get_stats('inference')
                
                total_mean = total_stats['mean'] if total_stats else 0
                infer_mean = infer_stats['mean'] if infer_stats else 0
                
                print(f"[Frame {frame_count:6d}] "
                      f"FPS: {fps:5.1f} | "
                      f"Latency: {total_mean:6.2f}ms | "
                      f"Inference: {infer_mean:6.2f}ms")
    
    except KeyboardInterrupt:
        print("\n[INFO] Kullanıcı tarafından durduruldu.")
    
    finally:
        # Performans raporu
        tracker.get_performance_report()
        
        # Kaynakları temizle
        cap.release()
        writer.release()
        print(f"[INFO] Cikti kaydedildi: {output_path}")


if __name__ == "__main__":
    main()