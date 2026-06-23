import torch
import torchvision
import numpy as np
import pandas as pd


##################################
# Intersection over Union
# for boxes considering they are centered at the same origin
##################################

def iou_width_height(box1, box2):
    intersection = torch.min(box1[..., 0], box2[..., 0]) * torch.min(box1[..., 1], box2[..., 1])
    union = (box1[..., 0] * box1[..., 1]) + (box2[..., 0] * box2[..., 1]) - intersection
    return intersection / union


#####################################
# Intersection over Union
#####################################

def intersection_over_union(box1, box2, box_format='center'):
    # convert center format to corner coordinate
    if box_format == 'center':
        box1_x1 = box1[..., 0: 1] - box1[..., 2: 3] / 2
        box1_x2 = box1[..., 0: 1] + box1[..., 2: 3] / 2
        box1_y1 = box1[..., 1: 2] - box1[..., 3: 4] / 2
        box1_y2 = box1[..., 1: 2] + box1[..., 3: 4] / 2

        box2_x1 = box2[..., 0: 1] - box2[..., 2: 3] / 2
        box2_x2 = box2[..., 0: 1] + box2[..., 2: 3] / 2
        box2_y1 = box2[..., 1: 2] - box2[..., 3: 4] / 2
        box2_y2 = box2[..., 1: 2] + box2[..., 3: 4] / 2
    else:  # case when the boxes are already in corner format (not used in this case)
        box1_x1 = box1[..., 0: 1]
        box1_y1 = box1[..., 1: 2]
        box1_x2 = box1[..., 2: 3]
        box1_y2 = box1[..., 3: 4]

        box2_x1 = box2[..., 0: 1]
        box2_y1 = box2[..., 1: 2]
        box2_x2 = box2[..., 2: 3]
        box2_y2 = box2[..., 3: 4]

    # intersection points
    x1 = torch.max(box1_x1, box2_x1)
    y1 = torch.max(box1_y1, box2_y1)
    x2 = torch.min(box1_x2, box2_x2)
    y2 = torch.min(box1_y2, box2_y2)

    # safety measurement to overcome the case of no intersection
    intersection = (x2 - x1).clamp(0) * (y2 - y1).clamp(0)

    box1_area = (box1_x2 - box1_x1) * (box1_y2 - box1_y1)
    box2_area = (box2_x2 - box2_x1) * (box2_y2 - box2_y1)

    union = box1_area + box2_area - intersection

    return intersection / union



############################################
# Utility function to convert
# xywh boxes to xyxy
############################################
def xywh2xyxy(box):
    dup_box = box.clone()
    dup_box[..., 0] = box[..., 0] - box[..., 2] / 2
    dup_box[..., 1] = box[..., 1] - box[..., 3] / 2
    dup_box[..., 2] = box[..., 0] + box[..., 2] / 2
    dup_box[..., 1] = box[..., 1] + box[..., 3] / 2

    return dup_box


################################################
# converts Raw predictions as cell to grid boxes and anchors
###############################################

def cell_to_bboxes(predictions, anchors, is_preds=True):
    B, A, S, _, _ = predictions.shape
    num_anchors = len(anchors)
    bounding_boxes = predictions[..., 1: 5]
    if is_preds:
        anchors = anchors.reshape((1, A, 1, 1, 2))
        box_preds = bounding_boxes.clone()
        bounding_boxes[..., 0: 2] = torch.sigmoid(box_preds[..., 0: 2])
        bounding_boxes[..., 2: 4] = torch.exp(box_preds[..., 2: 4]) * anchors
        scores = torch.sigmoid(predictions[..., 0: 1])
        best_class = torch.argmax(predictions[..., 5:], dim=-1).unsqueeze(-1)
    else:
        scores = predictions[..., 0: 1]
        best_class = predictions[..., 5: 6]

    cell_indices = (
        torch.arange(S)
        .repeat(B, A, S, 1)
        .unsqueeze(-1)
        .to(predictions.device)
    )

    x = (cell_indices + bounding_boxes[..., 0: 1]) * (1 / S)
    y = (cell_indices.permute(0, 1, 3, 2, 4) + bounding_boxes[..., 1: 2]) * (1 / S)
    w_h = bounding_boxes[..., 2: 4]
    converted_box = torch.cat((scores, x, y, w_h, best_class.float()), dim=-1).reshape((B, A * S * S, 6))
    return converted_box



##########################################
#Non Max Suppression
#########################################

def nms(predictions, iou_thres=0.5, conf_thres=0.5):
    B, _, _ = predictions.shape
    outputs = [torch.zeros((0, 6), device=DEVICE)] * B
    for xi, X in enumerate(predictions):
        X = X[X[..., 0] > conf_thres]

        # a little bit of optimization
        # remove all the class which have conf less than we need
        if X.shape[0] == 0:
            continue

        boxes_xyxy = xywh2xyxy(X[..., 1: 5])
        scores = X[..., 0]
        class_ids = X[..., 5: 6]

        max_wh = 10
        boxes_xyxy = boxes_xyxy + class_ids * max_wh

        keep = torchvision.ops.nms(boxes_xyxy, scores, iou_thres)

        scores = scores.unsqueeze(-1)
        outputs[xi] = torch.cat((scores[keep], boxes_xyxy[keep], class_ids[keep]), dim=-1)

    return outputs
