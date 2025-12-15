import cv2
import os
import numpy as np
from iou_tracker import IoUTracker
from detection_loader import load_detections, save_tracking_results, load_ground_truth


COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255),
    (0, 255, 255), (128, 0, 0), (0, 128, 0), (0, 0, 128), (128, 128, 0),
    (128, 0, 128), (0, 128, 128), (255, 128, 0), (255, 0, 128), (128, 255, 0),
    (0, 255, 128), (128, 0, 255), (0, 128, 255), (192, 192, 192), (128, 128, 128)
]


def get_color_for_id(track_id):
    return COLORS[track_id % len(COLORS)]


def draw_bbox(frame, bbox, track_id, color, show_id=True):
    x, y, w, h = [int(v) for v in bbox]
    
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
    
    if show_id:
        label = f"ID: {track_id}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.6
        thickness = 2
        
        # Get text size for background
        (text_width, text_height), baseline = cv2.getTextSize(label, font, font_scale, thickness)
        
        # Draw background rectangle for text
        cv2.rectangle(frame, (x, y - text_height - 10), (x + text_width, y), color, -1)
        
        # Draw text
        cv2.putText(frame, label, (x, y - 5), font, font_scale, (255, 255, 255), thickness)


def main():
    """
    Main function to run Multiple Object Tracking.
    """
    # Configuration
    sequence_name = "ADL-Rundle-6"
    base_path = os.path.join("..", sequence_name)
    img_path = os.path.join(base_path, "img1")
    
    # Create results directory
    results_dir = "results"
    os.makedirs(results_dir, exist_ok=True)
    
    # Choose detection source: 'public-dataset', 'Yolov5s', or 'Yolov5l'
    detection_source = "Yolov5s"  # Change this to use different detections
    det_file = os.path.join(base_path, "det", detection_source, "det.txt")
    
    # Output file in results directory
    output_file = os.path.join(results_dir, f"{sequence_name}_{detection_source}_tracking_results.txt")
    
    # Optional: Load ground truth for comparison
    gt_file = os.path.join(base_path, "gt", "gt.txt")
    show_ground_truth = False  # Set to True to overlay ground truth
    
    max_age = 30          # Maximum frames to keep track alive without detection
    min_hits = 3          # Minimum hits before track is confirmed
    iou_threshold = 0.3   # IoU threshold for matching

    detections_dict = load_detections(det_file)
    
    gt_dict = {}
    if show_ground_truth and os.path.exists(gt_file):
        gt_dict = load_ground_truth(gt_file)
    
    tracker = IoUTracker(max_age=max_age, min_hits=min_hits, iou_threshold=iou_threshold)
    
    all_results = []
    
    frame_numbers = sorted(detections_dict.keys())
    total_frames = len(frame_numbers)
    
    save_video = True
    video_writer = None
    if save_video:
        output_video_file = os.path.join(results_dir, f"{sequence_name}_{detection_source}_tracking.avi")
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        fps = 30
        frame_size = None
    
    print(f"\nProcessing {total_frames} frames...")
    print("Press 'q' to quit, 'p' to pause, SPACE to step frame by frame")
    
    paused = False
    
    for idx, frame_id in enumerate(frame_numbers):
        img_file = os.path.join(img_path, f"{frame_id:06d}.jpg")
        
        if not os.path.exists(img_file):
            print(f"Warning: Image {img_file} not found, skipping...")
            continue
        
        frame = cv2.imread(img_file)
        
        if frame is None:
            print(f"Warning: Could not read {img_file}, skipping...")
            continue
        
        # Initialize video writer with first frame
        if save_video and video_writer is None:
            frame_size = (frame.shape[1], frame.shape[0])
            video_writer = cv2.VideoWriter(output_video_file, fourcc, fps, frame_size)
        
        # Get detections for current frame
        detections = detections_dict.get(frame_id, [])
        
        # Update tracker
        tracked_objects = tracker.update(detections, frame_id)
        
        # Store results
        for track_id, bbox in tracked_objects:
            all_results.append((frame_id, track_id, bbox))
        
        # Draw ground truth (if enabled)
        if show_ground_truth and frame_id in gt_dict:
            for gt_id, gt_bbox in gt_dict[frame_id]:
                draw_bbox(frame, gt_bbox, gt_id, (128, 128, 128), show_id=False)
        
        # Draw tracked objects
        for track_id, bbox in tracked_objects:
            color = get_color_for_id(track_id)
            draw_bbox(frame, bbox, track_id, color, show_id=True)
        
        # Add frame information
        info_text = f"Frame: {frame_id}/{frame_numbers[-1]} | Tracks: {len(tracked_objects)} | Detections: {len(detections)}"
        cv2.putText(frame, info_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 
                   0.7, (255, 255, 255), 2, cv2.LINE_AA)
        
        # Show progress
        if (idx + 1) % 50 == 0 or idx == 0:
            print(f"Processed {idx + 1}/{total_frames} frames ({(idx+1)/total_frames*100:.1f}%)")
        
        # Display frame
        cv2.imshow('Multiple Object Tracking', frame)
        
        # Write to video
        if save_video and video_writer is not None:
            video_writer.write(frame)
        
        # Handle keyboard input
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
