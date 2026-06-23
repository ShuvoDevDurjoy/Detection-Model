from torch.utils.data import Dataset
import numpy as np
import pandas as pd
from PIL import Image
from config import *
from utils import iou_width_height
import pathlib

class DevDataset(Dataset):
    def __init__(
            self,
            csv_path,
            image_path,
            label_path,
            num_anchors=3,
            grids=default_grids,
            anchors=default_anchors,
            box_format='center',
            num_classes=20,
            transform=None
    ):
        self.root_image_path = pathlib.Path(image_path)
        self.root_label_path = pathlib.Path(label_path)
        self.csv_path = csv_path
        self.image_size = 416
        self.annotations = pd.read_csv(self.csv_path)
        self.transform = transform
        self.box_format = 'center'
        self.A = num_anchors
        self.S = grids
        self.C = num_classes

        self.anchors = torch.tensor(anchors, dtype=torch.float32).reshape(-1, 2)

    def __len__(self):
        return len(self.annotations)

    def _to_center_form(self, x, y, w, h):
        if self.box_format == "center":
            return x, y, w, h
        cx = x + w / 2
        cy = y + h / 2
        return cx, cy, w, h

    def __getitem__(self, index):
        image_path = self.root_image_path / self.annotations.iloc[index, 0]
        label_path = self.root_label_path / self.annotations.iloc[index, 1]

        image = Image.open(image_path).convert("RGB")
        image = image.resize((self.image_size, self.image_size))
        image = np.array(image)

        labels = np.loadtxt(label_path, delimiter=" ", ndmin=2)
        boxes = []
        for row in labels.tolist():
            class_id, x, y, w, h = row
            cx, cy, bw, bh = self._to_center_form(x, y, w, h)
            boxes.append([cx, cy, bw, bh, class_id])

        if self.transform:
            augmented = self.transform(image=image, bboxes=boxes)
            image = augmented["image"]
            boxes = augmented["bboxes"]

        image = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        targets = [torch.zeros((self.A, S, S, 5 + self.C)) for S in self.S]

        for box in boxes:
            cx, cy, w, h, class_id = box
            iou_anchors = iou_width_height(torch.tensor([w, h]), self.anchors)
            anchor_indices = iou_anchors.argsort(descending=True, dim=0)
            num_scales = len(self.S)
            has_anchor = [False] * num_scales

            for anchor_idx in anchor_indices:
                scale_idx = anchor_idx // self.A
                pos_on_anchor = anchor_idx % self.A
                S = self.S[scale_idx]
                i = min(int(cy * S), S - 1)
                j = min(int(cx * S), S - 1)
                anchor_taken = targets[scale_idx][pos_on_anchor, i, j, 0]

                if not anchor_taken and not has_anchor[scale_idx]:
                    targets[scale_idx][pos_on_anchor, i, j, 0] = 1

                    x_cell = S * cx - j
                    y_cell = S * cy - i
                    w_cell = w * S
                    h_cell = h * S

                    box_coords = torch.tensor([x_cell, y_cell, w_cell, h_cell])
                    targets[scale_idx][pos_on_anchor, i, j, 1: 5] = box_coords
                    targets[scale_idx][pos_on_anchor, i, j, 5 + int(class_id)] = 1
                    has_anchor[scale_idx] = True
                elif not anchor_taken and iou_anchors[anchor_idx] > 0.5:
                    targets[scale_idx][pos_on_anchor, i, j, 0] = -1
        return image, tuple(targets)
