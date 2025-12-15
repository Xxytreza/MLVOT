import cv2
import os
import numpy as np
from reid_kalman_iou_tracker import ReIDKalmanIoUTracker
from reid_feature_extractor import ReIDFeatureExtractor
from detection_loader import load_detections, save_tracking_results, load_ground_truth


# Color palette for different track IDs
COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (128, 255, 0),
    (0, 255, 128), (128, 0, 255), (0, 128, 255), (192, 192, 192), (128, 128, 128)
]


def get_color_for_id(track_id):
    return COLORS[track_id % len(COLORS)]


def main():
    # Configuration
    sequence_name = "ADL-Rundle-6"
    base_path = os.path.join("..", sequence_name)
    img_path = os.path.join(base_path, "img1")
    
    # ReID model path
    reid_model_path = "../reid_osnet_x025_market1501.onnx"
    
    # Create results directory
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Choose detection source
    detection_source = "Yolov5s"
    det_file = os.path.join(base_path, "det", detection_source, "det.txt")
    
    # Output files
    output_file = os.path.join(results_dir, f"{sequence_name}_{detection_source}_reid_tracking_results.txt")
    
    # Optional: Load ground truth
    gt_file = os.path.join(base_path, "gt", "gt.txt")
    show_ground_truth = False
    
    # Tracker parameters
    max_age = 60          # Maximum missed frames
    min_hits = 60         # Minimum matches before showing predictions
    iou_threshold = 0.3   # IoU threshold
    alpha = 0.7           # Weight for IoU component
    beta = 0.3            # Weight for appearance similarity
    dt = 0.1              # Kalman time step
    
    # Visualization
    show_predictions = True
    
    print("\nInitializing ReID feature extractor...")
    reid_extractor = ReIDFeatureExtractor(reid_model_path, input_size=(128, 64))
    
    # Load detections
    print("Loading detections...")
    detections_dict = load_detections(det_file)
    print(f"Loaded detections for {len(detections_dict)} frames")
    
    # Load ground truth (optional)
    gt_dict = {}
    if show_ground_truth and os.path.exists(gt_file):
        print("Loading ground truth...")
        gt_dict = load_ground_truth(gt_file)
        print(f"Loaded ground truth for {len(gt_dict)} frames")
    
    # Initialize tracker
    tracker = ReIDKalmanIoUTracker(
        reid_extractor=reid_extractor,
        max_age=max_age,
        min_hits=min_hits,
        iou_threshold=iou_threshold,
        alpha=alpha,
        beta=beta,
        dt=dt
    )
    
    all_results = []
    
    # Get frame numbers
    frame_numbers = sorted(detections_dict.keys())
    total_frames = len(frame_numbers)
    
    save_video = True
    video_writer = None
    if save_video:
        output_video_file = os.path.join(results_dir, f"{sequence_name}_{detection_source}_reid_tracking.avi")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        fps = 30
        frame_size = None
    
    print(f"\nProcessing {total_frames} frames...")
    print("Press 'q' to quit, 'p' to pause, SPACE to step frame by frame")
    paused = False
    
    for idx, frame_id in enumerate(frame_numbers):
        # Load frame
        img_file = os.path.join(img_path, f"{frame_id:06d}.jpg")
        
        if not os.path.exists(img_file):
            print(f"Warning: Image {img_file} not found, skipping...")
            continue
        
        frame = cv2.imread(img_file)
        
        if frame is None:
            print(f"Warning: Could not read {img_file}, skipping...")
            continue
        
        # Initialize video writer
        if save_video and video_writer is None:
            frame_size = (frame.shape[1], frame.shape[0])
            video_writer = cv2.VideoWriter(output_video_file, fourcc, fps, frame_size)
        
        # Get detections
        detections = detections_dict.get(frame_id, [])
        
        # Update tracker (includes ReID feature extraction)
        tracked_objects = tracker.update(detections, frame, frame_id)
        
        # Store results (only matched, not predictions)
        for track_id, bbox, _, is_predicted in tracked_objects:
            if not is_predicted:
                all_results.append((frame_id, track_id, bbox))
        
        # Visualization
        if show_ground_truth and frame_id in gt_dict:
            for gt_id, gt_bbox in gt_dict[frame_id]:
                x, y, w, h = [int(v) for v in gt_bbox]
                cv2.rectangle(frame, (x, y), (x + w, y + h), (128, 128, 128), 1)
        
        # Draw tracked objects
        for track_id, bbox, predicted_bbox, is_predicted in tracked_objects:
            color = get_color_for_id(track_id)
            
            # Draw prediction (dashed)
            if show_predictions and is_predicted:
                px, py, pw, ph = [int(v) for v in predicted_bbox]
                dash_length = 5
                for i in range(0, int(pw), dash_length * 2):
                    cv2.line(frame, (px + i, py), (px + min(i + dash_length, int(pw)), py), color, 1)
                    cv2.line(frame, (px + i, py + int(ph)), (px + min(i + dash_length, int(pw)), py + int(ph)), color, 1)
                for i in range(0, int(ph), dash_length * 2):
                    cv2.line(frame, (px, py + i), (px, py + min(i + dash_length, int(ph))), color, 1)
                    cv2.line(frame, (px + int(pw), py + i), (px + int(pw), py + min(i + dash_length, int(ph))), color, 1)
            
            # Draw bbox (solid)
            x, y, w, h = [int(v) for v in bbox]
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            
            # Label
            label = f"ID: {track_id}"
            if is_predicted:
                label += " (Pred)"
            
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.6
            thickness = 2
            (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
            cv2.rectangle(frame, (x, y - text_height - 10), (x + text_width, y), color, -1)
            cv2.putText(frame, label, (x, y - 5), font, font_scale, (255, 255, 255), thickness)
        
        # Frame info
        info_text = f"Frame: {frame_id}/{frame_numbers[-1]} | Tracks: {len(tracked_objects)} | Detections: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "ReID-Enhanced Tracking (IoU + Appearance)", (10, 60), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        
        # Progress
        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"Processed {idx + 1}/{total_frames} frames ({(idx+1)/total_frames*100:.1f}%)")
        
        # Display
        cv2.imshow('ReID Tracking', frame)
        
        # Write video
        if save_video and video_writer is not None:
            video_writer.write(frame)
        
        # Keyboard input
        if paused:
            key = cv2.waitKey(0) & 0xFF
        else:
            key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            print("\nTracking stopped by user")
            break
        elif key == ord('p'):
            paused = not paused
            print(f"{'Paused' if paused else 'Resumed'}")
        elif key == ord(' '):
            paused = True
    
    cv2.destroyAllWindows()
    if save_video and video_writer is not None:
        video_writer.release()
        print(f"Video saved to: {output_video_file}")
    
    print(f"\nSaving tracking results...")
    save_tracking_results(all_results, output_file, sequence_name)

if __name__ == "__main__":
    main()
