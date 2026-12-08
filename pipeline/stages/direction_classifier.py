import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


class DirectionClassifierModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Linear(16 * 8 * 8, 64), nn.ReLU(), nn.Linear(64, 4)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class DirectionClassifier:
    def __init__(self, model_path):
        self.model_path = model_path
        self._load_model()

    def _load_model(self):
        device = torch.device("cpu")
        self.model = DirectionClassifierModel().to(device)
        self.model.load_state_dict(
            torch.load(self.model_path, map_location=device, weights_only=True)
        )
        self.model.eval()
        self.device = device
        self.transform = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ]
        )

    def crop_bbox(self, img_np, xyxy):
        x1, y1, x2, y2 = map(int, xyxy)
        h, w = img_np.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        crop = img_np[y1:y2, x1:x2]
        return Image.fromarray(crop).resize((32, 32), Image.BILINEAR)

    def predict_rotations(self, img_np, bbox):
        pil_crop = self.crop_bbox(img_np, bbox)
        tensor = self.transform(pil_crop).unsqueeze(0).to(self.device)
        with torch.no_grad():
            output = self.model(tensor)
            prob = torch.softmax(output, dim=1)
            conf, pred = torch.max(prob, 1)

        return pred.item(), conf.item()
