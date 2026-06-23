import torch
import yaml

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

default_anchors = [
    [(0.28, 0.22), (0.38, 0.48), (0.9, 0.78)],
    [(0.07, 0.15), (0.15, 0.11), (0.14, 0.29)],
    [(0.02, 0.03), (0.04, 0.07), (0.08, 0.06)]
]
default_grids = [13, 26, 52]

def get_network_from_config(num_classes):
    network_config = [
        (3, 32, 3, 1),
        (32, 64, 3, 2),
        ["R", 1],
        (64, 128, 3, 2),
        ["R", 2],
        (128, 256, 3, 2),
        ["R", 8],   # route -> small-object head (52x52)
        (256, 512, 3, 2),
        ["R", 8],   # route -> medium-object head (26x26)
        (512, 1024, 3, 2),
        ["R", 4],   # route -> large-object head (13x13)
        (1024, 512, 1, 1),
        (512, 1024, 3, 1),
        (1024, 512, 1, 1),
        ["S", 512, 3, num_classes],
        (512, 256, 1, 1),
        ["U", 2],
        (256 + 512, 256, 1, 1),
        (256, 512, 3, 1),
        (512, 256, 1, 1),
        ["S", 256, 3, num_classes],
        (256, 128, 1, 1),
        ["U", 2],
        (128 + 256, 128, 1, 1),
        (128, 256, 3, 1),
        (256, 128, 1, 1),
        ["S", 128, 3, num_classes]
    ]

    return network_config

data_config = {
    "train_image_path": "/kaggle/input/datasets/shuvodev2312319642/hagrid/kaggle/working/hagrid/images/",
    "train_label_path": "/kaggle/input/datasets/shuvodev2312319642/hagrid/kaggle/working/hagrid/labels/",
    "csv_path": "data.csv",
    "C": 19, #num of classes
    "A": 3, #num of anchors (followed from yolo paper)
    "anchors": [ #anchors for each scale (for 3 anchors each)
        [(0.28, 0.22), (0.38, 0.48), (0.9, 0.78)],
        [(0.07, 0.15), (0.15, 0.11), (0.14, 0.29)],
        [(0.02, 0.03), (0.04, 0.07), (0.08, 0.06)]
    ],
    "image_size": 416,
    "S": [13, 26, 52], #size of scales
    "classes": [
        #for simplicity i have not used class names
        #model does not care about class names rather their number
        #they will be used while predicting
    ]
}


def get_config(yaml_file_path):
    with open(yaml_file_path, "r") as f:
        data = yaml.safe_load(f)

    # check if required keys are given or not
    required = ["train_csv_path", "train", "num_classes"]

    for key in required:
        if key not in data:
            raise KeyError(f"Required key '{key}' is missing")

    data['test'] = data.get('test', '')
    data['validation'] = data.get('validation', '')

    # Classes
    if "classes" not in data:
        data["classes"] = {
            i: str(i)
            for i in range(data["num_classes"])
        }
    else:
        if len(data["classes"]) != data["num_classes"]:
            raise ValueError(
                f"num_classes={data['num_classes']} "
                f"but classes contains {len(data['classes'])} entries"
            )

    return data