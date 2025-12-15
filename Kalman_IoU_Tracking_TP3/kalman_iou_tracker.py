
import numpy as np
from scipy.optimize import linear_sum_assignment
from KalmanFilter import KalmanFilter


class KalmanTrack:

    def __init__(self, track_id, bbox, frame_id, dt=0.1):
        self.id = track_id
        self.bbox = bbox  # [x, y, width, height]
        self.missed = 0  # Consecutive missed frames (like reference code)
        self.total_matches = 1  # Total successful matches over track lifetime
        self.age = 1
        self.start_frame = frame_id
        u_x = 0  # No constant acceleration assumption
        u_y = 0
        std_acc = 1.0  # Process noise
        x_std_meas = 5.0  # Lower measurement noise for better filtering
        y_std_meas = 5.0  # Lower measurement noise for better filtering
        
        self.kf = KalmanFilter(dt, u_x, u_y, std_acc, x_std_meas, y_std_meas)
        
        cx, cy = self._bbox_to_centroid(bbox)
        self.kf.x = np.array([[cx], [cy], [0], [0]])  # [x, y, vx, vy]
        
        # Store predicted bbox for visualization
        self.predicted_bbox = bbox
        
    def _bbox_to_centroid(self, bbox):
        x, y, w, h = bbox
        cx = x + w / 2
        cy = y + h / 2
        return cx, cy
    
    def _centroid_to_bbox(self, cx, cy):
        x, y, w, h = self.bbox
        new_x = cx - w / 2
        new_y = cy - h / 2
        return [new_x, new_y, w, h]
    
    def predict(self):
        predicted_state = self.kf.predict()
        
        # Extract predicted centroid
        pred_cx = predicted_state[0][0]
        pred_cy = predicted_state[1][0]
        
        # Convert predicted centroid to bounding box
        self.predicted_bbox = self._centroid_to_bbox(pred_cx, pred_cy)
        
        # Don't update age/missed here - that's done in tracker.update()
        return self.predicted_bbox
        
    def update(self, bbox):
        x, y, w, h = bbox
        _, _, old_w, old_h = self.bbox
        
        # Use smoothed size update to avoid jitter
        alpha = 0.7  # Smoothing factor
        new_w = alpha * w + (1 - alpha) * old_w
        new_h = alpha * h + (1 - alpha) * old_h
        
        self.bbox = [x, y, new_w, new_h]
        
        # Convert detection to centroid for Kalman update
        cx, cy = self._bbox_to_centroid(bbox)
        z = np.array([[cx], [cy]])
        
        # Kalman filter update
        self.kf.update(z)
        
        # Update track state (like reference: reset missed counter)
        self.missed = 0
        self.total_matches += 1  # Increment total matches
        self.age += 1
        
        # Update bbox with Kalman-filtered position
        filtered_cx = self.kf.x[0][0]
        filtered_cy = self.kf.x[1][0]
        self.bbox = self._centroid_to_bbox(filtered_cx, filtered_cy)


class KalmanIoUTracker:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3, dt=0.1):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.dt = dt
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
        
    def compute_iou(self, bbox1, bbox2):
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        # Calculate coordinates of intersection rectangle
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        # Check if there is an intersection
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        # Calculate intersection area
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        
        # Calculate union area
        bbox1_area = w1 * h1
        bbox2_area = w2 * h2
        union_area = bbox1_area + bbox2_area - intersection_area
        
        # Compute IoU
        iou = intersection_area / union_area if union_area > 0 else 0.0
        
        return iou
    
    def create_similarity_matrix(self, detections):
        N = len(self.tracks)
        M = len(detections)
        
        if N == 0 or M == 0:
            return np.empty((N, M))
        
        iou_matrix = np.zeros((N, M))
        
        for i, track in enumerate(self.tracks):
            # Use predicted position from Kalman filter
            predicted_bbox = track.predicted_bbox
            
            for j, detection in enumerate(detections):
                bbox_det = detection[:4]  # [x, y, width, height]
                iou_matrix[i, j] = self.compute_iou(predicted_bbox, bbox_det)
        
        return iou_matrix
    
    def associate_detections_to_tracks(self, detections):
        if len(self.tracks) == 0:
            return [], list(range(len(self.tracks))), list(range(len(detections)))
        
        if len(detections) == 0:
            return [], list(range(len(self.tracks))), []
        
        # Create IoU similarity matrix using Kalman predictions
        iou_matrix = self.create_similarity_matrix(detections)
        
        # Convert to cost matrix (Hungarian algorithm minimizes cost)
        # Cost = 1 - IoU
        cost_matrix = 1 - iou_matrix
        
        # Apply Hungarian algorithm
        track_indices, detection_indices = linear_sum_assignment(cost_matrix)
        
        # Filter matches based on IoU threshold
        matches = []
        unmatched_tracks = []
        unmatched_detections = list(range(len(detections)))
        
        for track_idx, det_idx in zip(track_indices, detection_indices):
            if iou_matrix[track_idx, det_idx] >= self.iou_threshold:
                matches.append((track_idx, det_idx))
                unmatched_detections.remove(det_idx)
            else:
                unmatched_tracks.append(track_idx)
        
        # Add tracks that were not assigned
        all_track_indices = set(range(len(self.tracks)))
        matched_track_indices = set([m[0] for m in matches])
        unmatched_tracks.extend(list(all_track_indices - matched_track_indices - set(unmatched_tracks)))
        
        return matches, unmatched_tracks, unmatched_detections
    
    def update(self, detections, frame_id):
        self.frame_count += 1
        
        # Step 1: Mark all tracks as missed (like reference)
        for track in self.tracks:
            track.missed += 1
            track.age += 1
        
        # Step 2: Kalman Filter Prediction for all tracks
        for track in self.tracks:
            track.predict()
        
        # Step 3: Associate detections to tracks using predicted positions
        matches, unmatched_tracks, unmatched_detections = self.associate_detections_to_tracks(detections)
        
        # Step 4: Kalman Filter Update for matched tracks
        for track_idx, det_idx in matches:
            bbox = detections[det_idx][:4]
            self.tracks[track_idx].update(bbox)
        
        # Step 5: Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            bbox = detections[det_idx][:4]
            new_track = KalmanTrack(self.next_id, bbox, frame_id, self.dt)
            self.tracks.append(new_track)
            self.next_id += 1
        
        # Step 6: Remove old tracks (like reference)
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        
        # Return tracked objects with reference-style logic
        tracked_objects = []
        for track in self.tracks:
            if track.missed == 0:
                # Just matched - ALWAYS show
                tracked_objects.append((track.id, track.bbox, track.predicted_bbox, False))
            elif track.total_matches >= self.min_hits and track.missed <= 5:
                # Established track showing prediction
                tracked_objects.append((track.id, track.predicted_bbox, track.predicted_bbox, True))
        
        return tracked_objects
    
    def get_all_tracks(self):
        return [(track.id, track.bbox, track.predicted_bbox) for track in self.tracks]
