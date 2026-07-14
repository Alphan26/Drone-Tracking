import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from PIL import Image

def init_vit_model(num_classes=1):
    print("Vision transformer Vit-B/16 modeli yukleniyor")
    weights = ViT_B_16_Weights.DEFAULT
    model = vit_b_16(weights=weights)
    in_features = model.heads[0].in_features
    model.heads[0] = nn.Linear(in_features, num_classes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    transform = weights.transforms()

    return model, transform, device

def run_vit_inference(image_path, model, transform, device):
    model.eval()
    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)
    print(f"ViT girdi tensor boyutu (Batch, Channel, Height, Width): {input_tensor.shape}")

    with torch.no_grad():
        outputs = model(input_tensor)
        prediction = torch.sigmoid(outputs)
    
    return prediction.item()

if __name__ == "__main__":
    try:
        model, transform, device = init_vit_model(num_classes=1)
        test_image_path = "images/drone-3.jpg"
        score = run_vit_inference(test_image_path,model,transform,device)
        print(f"Test Tamamlandi! Resimde Drone Olma Ihtimali: %{score * 100:.2f}")
    except Exception as e:
        print(f"Bir hata meydana geldi {e}")