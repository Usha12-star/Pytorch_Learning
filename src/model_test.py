import os
import torch
from PIL import Image, ImageDraw
import torchvision.transforms as transforms
from model import SimpleCNN
from dataset import get_dataloaders

# device
device = torch.device("cpu")

# get class names
_, _, _, classes = get_dataloaders()

# load model
model = SimpleCNN(num_classes=len(classes))
model.load_state_dict(torch.load("model_epoch_5.pth", map_location=device))
model.to(device)
model.eval()

# transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()])

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
img_path = os.path.join(BASE_DIR, "data/test/rose/160954292_6c2b4fda65_n.jpg")
img = Image.open(img_path).convert("RGB")

img_tensor = transform(img).unsqueeze(0).to(device)

# prediction
with torch.no_grad():
    output = model(img_tensor)
    probs = torch.softmax(output, dim=1)

    confidence, pred = torch.max(probs, dim=1)

print("Predicted class:", pred.item())
print("Predicted flower:", classes[pred.item()])
print("Confidence:", confidence.item())

# save result image
img_pil = img.copy()
draw = ImageDraw.Draw(img_pil)

label = f"{classes[pred.item()]}"
draw.text((10, 10), label, fill="red")

img_pil.save("result.jpg")

print("Saved result image as result.jpg")