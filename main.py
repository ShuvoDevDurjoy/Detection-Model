import torch
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from


class MyModel:
    def __init__(self):
        self.anchor_idx = 0

    def train_model(
            config,
            epochs=1,
            batch_size=16,
            learning_rate=1e-4,
            transform=None,
            checkpoint_path="model.pt",
            device=DEVICE
    ):
        # decode the config
        csv_file = config["csv_path"]
        train_image_path = config["train_image_path"]
        train_label_path = config["train_label_path"]
        num_anchors = config["A"]
        num_classes = config["C"]
        anchors = config["anchors"]

        # training dataset
        training_dataset = DevDataset(
            csv_file,
            train_image_path,
            train_label_path,
            num_anchors=num_anchors,
            grids=default_grids,
            anchors=anchors,
            num_classes=num_classes
        )
        training_dataloader = DataLoader(training_dataset, batch_size=batch_size, shuffle=True)

        model = DevModel(in_channels=3, num_classes=num_classes, num_anchors=num_anchors).to(device)
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        loss_fn = DevLoss()

        scaled_anchors = (
                torch.tensor(anchors)
                * torch.tensor(config["S"]).unsqueeze(1).unsqueeze(1).repeat(1, num_anchors, 2)
        ).to(device)

        model.train()

        for epoch in range(epochs):
            loop = tqdm(training_dataloader, leave=True)
            running_loss = 0.0

            for batch_idx, (image, target) in enumerate(loop):
                x = image.to(device)
                y0, y1, y2 = target[0].to(device), target[1].to(device), target[2].to(device)

                outputs = model(x)
                loss = (
                        loss_fn(outputs[0], y0, scaled_anchors[0])
                        + loss_fn(outputs[1], y1, scaled_anchors[1])
                        + loss_fn(outputs[2], y2, scaled_anchors[2])
                )

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                running_loss += loss.item()
                loop.set_postfix(loss=loss.item(), avg_loss=running_loss / (batch_idx + 1))
            print(f"Epoch: {epoch + 1} / {epochs} ---- avg loss: {running_loss / len(training_dataloader):.4f}")

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "epoch": epoch,
                    "config": config,
                },
                checkpoint_path,
            )

        return model

    def plot_predictions(images, bboxes, columns=4):
        img_len = len(images)
        cols = min(columns, img_len)
        rows = int(np.ceil(img_len / cols))

        fig, axes = plt.subplots(rows, cols, figsize=(cols * 5, rows * 5))
        if img_len == 1:
            axes = np.array([axes])
        axes = axes.flatten()

        for idx in range(img_len):
            image = images[idx]
            boxes = bboxes[idx]

            axes[idx].imshow(image)
            H, W, _ = image.shape  # Extracted spatial dimension shape correctly

            # Convert tensor boxes to numpy array for safer structural iterations
            if isinstance(boxes, torch.Tensor):
                boxes = boxes.cpu().numpy()

            for x1, y1, x2, y2, score, class_id in boxes:
                # Fixed the coordinates to correctly reference point coordinates to image size
                rect = patches.Rectangle(
                    (x1 * W, y1 * H),
                    (x2 - x1) * W,
                    (y2 - y1) * H,
                    linewidth=2,
                    edgecolor="red",
                    facecolor="none"
                )
                axes[idx].add_patch(rect)
                axes[idx].text(x1 * W, y1 * H - 5, f"Cls: {int(class_id)} ({score:.2f})",
                               color="white", bbox=dict(facecolor="red", alpha=0.5))
            axes[idx].axis('off')

        # Turn off unused subplots axes panels
        for i in range(img_len, len(axes)):
            axes[i].axis('off')
        plt.tight_layout()
        plt.show()

    def predict(model, image_paths, config, conf_thres=0.5, iou_thres=0.45, device='cuda'):
        model.eval()

        images = []
        for img_path in image_paths:
            image = Image.open(img_path).convert("RGB")
            image = image.resize((config['image_size'], config['image_size']))
            image = np.array(image, dtype=np.float32) / 255.0
            images.append(image)

        img_tensor = torch.from_numpy(np.array(images)).permute(0, 3, 1, 2).to(device)

        # Correctly parsing anchors by matching individual output scale mappings
        anchors = torch.tensor(config['anchors'], dtype=torch.float32).to(device)

        with torch.no_grad():
            raw_outputs = model(img_tensor)
            all_boxes = []

            # Parse each scale scale prediction safely
            for i, output in enumerate(raw_outputs):
                # Isolate matching grouped anchors for this scale (e.g. 3 anchors per scale)
                scale_anchors = anchors[i * 3: (i + 1) * 3]
                boxes_scale = cell_to_boxes(output, scale_anchors, is_preds=True)
                all_boxes.append(boxes_scale)

            # Concat predictions from all scales across the anchor dimension
            all_boxes = torch.cat(all_boxes, dim=1)
            all_boxes = nms(all_boxes, conf_thres=conf_thres, iou_thres=iou_thres)

        plot_predictions(images, all_boxes)

    def predict_video(model, video_path, output_path, config, conf_thres=0.5, iou_thres=0.45, device='cuda'):
        """
        Processes an input video frame by frame, runs YOLOv3 inference,
        draws bounding boxes, and saves the output to a new video file.
        """
        model.eval()

        # 1. Open the video file
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise FileNotFoundError(f"Could not open video file: {video_path}")

        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 2. Set up the VideoWriter (using MP4V codec for high compatibility)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        # Pre-parse anchors to the chosen device
        anchors = torch.tensor(config['anchors'], dtype=torch.float32).to(device)

        print(f"Processing video: {video_path} ({total_frames} frames)...")

        frame_count = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break  # End of video reached

            # Convert frame from BGR (OpenCV default) to RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 3. Preprocess the frame exactly like a single image
            pil_img = Image.fromarray(frame_rgb).resize((config['image_size'], config['image_size']))
            img_np = np.array(pil_img, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)  # Shape: (1, 3, 416, 416)

            # 4. Model Inference
            with torch.no_grad():
                raw_outputs = model(img_tensor)
                all_boxes = []

                for i, output in enumerate(raw_outputs):
                    scale_anchors = anchors[i * 3: (i + 1) * 3]
                    boxes_scale = cell_to_boxes(output, scale_anchors, is_preds=True)
                    all_boxes.append(boxes_scale)

                all_boxes = torch.cat(all_boxes, dim=1)
                # Run NMS (returns a list length 1 since batch size is 1)
                batch_boxes = nms(all_boxes, conf_thres=conf_thres, iou_thres=iou_thres)[0]

            # 5. Draw the boxes onto the original OpenCV frame
            if isinstance(batch_boxes, torch.Tensor):
                batch_boxes = batch_boxes.cpu().numpy()

            for box in batch_boxes:
                x1, y1, x2, y2, score, class_id = box

                # Map normalized [0, 1] coordinates back to actual video dimensions
                ix1, iy1 = int(x1 * width), int(y1 * height)
                ix2, iy2 = int(x2 * width), int(y2 * height)

                # Draw bounding box rectangle (BGR color format for cv2: (0, 0, 255) is Red)
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (0, 0, 255), 2)

                # Add class label text
                label = f"Cls: {int(class_id)} {score:.2f}"
                cv2.putText(frame, label, (ix1, iy1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 0, 255), 2)

            # Write the annotated frame to the output video stream
            out.write(frame)

            frame_count += 1
            if frame_count % 50 == 0:
                print(f" Progress: {frame_count}/{total_frames} frames processed...")

        # 6. Cleanup resources
        cap.release()
        out.release()
        print(f"Finished! Video successfully saved to: {output_path}")

    def predict_webcam(model, config, conf_thres=0.5, iou_thres=0.45, device='cuda'):
        """
        Opens the local webcam stream, performs real-time YOLOv3 detection,
        and displays the results in a live pop-up window.
        """
        model.eval()

        # 1. Initialize webcam (0 is usually the default built-in camera)
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            raise RuntimeError("Could not open webcam. If you are on a remote server/Kaggle, "
                               "live windows are not natively supported.")

        # Setup window properties
        cv2.namedWindow("YOLOv3 Live Webcam Detection", cv2.WINDOW_NORMAL)

        # Pre-parse anchors to device
        anchors = torch.tensor(config['anchors'], dtype=torch.float32).to(device)

        print("Starting webcam stream... Press 'q' to exit.")

        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            height, width, _ = frame.shape

            # 2. Preprocess frame: BGR -> RGB -> Resize -> Normalize -> Tensor
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(frame_rgb).resize((config['image_size'], config['image_size']))
            img_np = np.array(pil_img, dtype=np.float32) / 255.0
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).to(device)

            # 3. Model Inference
            with torch.no_grad():
                raw_outputs = model(img_tensor)
                all_boxes = []

                for i, output in enumerate(raw_outputs):
                    scale_anchors = anchors[i * 3: (i + 1) * 3]
                    boxes_scale = cell_to_boxes(output, scale_anchors, is_preds=True)
                    all_boxes.append(boxes_scale)

                all_boxes = torch.cat(all_boxes, dim=1)
                batch_boxes = nms(all_boxes, conf_thres=conf_thres, iou_thres=iou_thres)[0]

            # 4. Draw boxes onto the live frame
            if isinstance(batch_boxes, torch.Tensor):
                batch_boxes = batch_boxes.cpu().numpy()

            for box in batch_boxes:
                x1, y1, x2, y2, score, class_id = box

                # Scale coordinates back to native window sizes
                ix1, iy1 = int(x1 * width), int(y1 * height)
                ix2, iy2 = int(x2 * width), int(y2 * height)

                # Draw bbox and add text label
                cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), (0, 255, 0), 2)  # Green color for live look
                label = f"Cls {int(class_id)}: {score:.2f}"
                cv2.putText(frame, label, (ix1, iy1 - 10), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, (0, 255, 0), 2)

            # 5. Display the frame in the interactive window
            cv2.imshow("YOLOv3 Live Webcam Detection", frame)

            # 6. Break the loop if the user presses the 'q' key
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        # Cleanup and close everything out gracefully
        cap.release()
        cv2.destroyAllWindows()
        print("Webcam stream stopped successfully.")


if __name__ == '__main__':
    main()