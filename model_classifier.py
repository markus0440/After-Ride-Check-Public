import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn
import pandas as pd
from typing import Tuple, Optional, Union

def _ensure_pil(img_or_path: Union[str, Image.Image]) -> Tuple[Image.Image, Optional[str]]:
    if isinstance(img_or_path, Image.Image):
        return img_or_path.convert("RGB"), None
    elif isinstance(img_or_path, str):
        img = Image.open(img_or_path).convert("RGB")
        return img, img_or_path
    else:
        raise TypeError("img_or_path должен быть путем (str) или PIL.Image.Image")

class ResnetModelClassifier():
    def __init__(self, path_trained_params_model, classes, device):
        self.device = device
        self.classes = classes

        self.model = models.resnet50(weights=None)
        self.model.fc = nn.Linear(self.model.fc.in_features, len(classes)) #TO_DO нормально считывать кол-во классов
        self.model.load_state_dict(torch.load(path_trained_params_model, map_location='cpu'))
        self.model.to(device)

        self.model.eval()

        self.transform = transforms.Compose([
            #transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def predict(self, image):
        img, _ = _ensure_pil(image)
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        with torch.no_grad():
            preds = self.model(img_tensor)
            probabilities = torch.nn.functional.softmax(preds[0], dim=0)

        sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)

        top_classes = [(self.classes[idx], sorted_probs[i].item())
                       for i, idx in enumerate(sorted_indices)]

        return sorted_probs, top_classes
    

if __name__ == "__main__":
    state = torch.load("checkpoints/car_classifier.pth", map_location='cpu')
    sd = state["state_dict"] if isinstance(state, dict) and "state_dict" in state else state
    print(sd["fc.weight"].shape, sd["fc.bias"].shape)

    
