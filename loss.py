import torch
import torch.nn as nn
from utils import intersection_over_union


class DevLoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        self.entropy = nn.CrossEntropyLoss()

        self.lambda_class = 1
        self.lambda_noobj = 10
        self.lambda_obj = 1
        self.lambda_box = 10

    def forward(self, predictions, targets, anchors):
        obj = targets[..., 0] == 1
        nobj = targets[..., 1] == 0

        # nobj loss
        nobj_loss = self.bce(predictions[..., 0: 1][nobj], targets[..., 0:1][nobj])

        # obj loss
        anchors = anchors.reshape(1, len(anchors), 1, 1, 2)
        box_preds = torch.cat(
            [
                torch.sigmoid(predictions[..., 1: 3]),
                torch.exp(predictions[..., 3: 5]) * anchors
            ],
            dim=-1
        )

        ious = intersection_over_union(box_preds[obj], targets[..., 1: 5][obj], box_format='center').detach()
        obj_loss = self.bce(predictions[..., 0: 1][obj], ious * targets[..., 0:1][obj])

        # box loss
        predicted_boxes = predictions[..., 1: 5].clone()
        predicted_boxes[..., 0: 2] = torch.sigmoid(predicted_boxes[..., 0: 2])
        target_boxes = targets[..., 1: 5].clone()
        target_boxes[..., 2: 4] = torch.log(1e-16 + target_boxes[..., 2: 4] / anchors)
        box_loss = self.mse(predicted_boxes[obj], target_boxes[obj])

        # class loss
        class_loss = self.entropy(predictions[..., 5:][obj], targets[..., 5:][obj].argmax(-1))

        total_loss = (
                self.lambda_noobj * nobj_loss
                + self.lambda_obj * obj_loss
                + self.lambda_box * box_loss
                + self.lambda_class * class_loss
        )

        return total_loss