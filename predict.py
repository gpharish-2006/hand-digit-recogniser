from model import CNN
from dataset_loader import transform
from train import used_device
import torch as t
from PIL import Image, ImageOps

model = CNN().to(used_device)
model.load_state_dict(t.load("hand_digit_cnn.pth", map_location=used_device))
model.eval()

def predict_image(path):
    img = Image.open(path).convert("RGBA")

    background = Image.new("RGBA", img.size, (255, 255, 255, 255))
    img = Image.alpha_composite(background, img)

    img = img.convert("L")
    img = ImageOps.invert(img)

    processed_img = img.copy()

    img = transform(img)
    img = img.unsqueeze(0).to(used_device)

    with t.no_grad():
        output = model(img)
        prob = t.softmax(output, dim=1)

        prediction = prob.argmax(dim=1).item()
        confidence = prob.max().item()

    return prediction, confidence, processed_img