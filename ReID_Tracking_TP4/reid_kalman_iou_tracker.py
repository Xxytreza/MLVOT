import numpy as np
from scipy.optimize import linear_sum_assignment
from KalmanFilter import KalmanFilter


class ReIDKalmanTrack:

    def __init__(self, track_id, bbox, frame_id, features=None, dt=0.1):


        self.id = track_id
        self.bbox = bbox
        self.missed = 0
        self.total_matches = 1
        self.age = 1
        self.start_frame = frame_id
        
        # Store ReID features
        self.features = features if features is not None else np.zeros(512, dtype=np.float32)
        
        # Initialize Kalman Filter with initial position
        cx, cy = self._bbox_to_centroid(bbox)
        u_x = 1
        u_y = 1
        std_acc = 1.0
        x_std_meas = 0.1
        y_std_meas = 0.1
        
        self.kf = KalmanFilter(dt, cx, cy, u_x, u_y, std_acc, x_std_meas, y_std_meas)
        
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
        pred_cx = predicted_state[0][0]
        pred_cy = predicted_state[1][0]
        self.predicted_bbox = self._centroid_to_bbox(pred_cx, pred_cy)
        return self.predicted_bbox
        
    def update(self, bbox, features=None):
        
        x, y, w, h = bbox
        _, _, old_w, old_h = self.bbox
        
        # Smooth size update
        alpha = 0.7
        new_w = alpha * w + (1 - alpha) * old_w
        new_h = alpha * h + (1 - alpha) * old_h
        
        self.bbox = [x, y, new_w, new_h]
        
        # Update Kalman filter
        cx, cy = self._bbox_to_centroid(bbox)
        z = np.array([[cx], [cy]])
        self.kf.update(z)
        
        # Update features with exponential moving average
        if features is not None:
            beta = 0.9  # EMA smoothing factor
            self.features = beta * self.features + (1 - beta) * features
            # Re-normalize
            norm = np.linalg.norm(self.features)
            if norm > 0:
                self.features = self.features / norm
        
        # Update track state
        self.missed = 0
        self.total_matches += 1
        self.age += 1
        
        # Update bbox with Kalman-filtered position
        filtered_cx = self.kf.x[0][0]
        filtered_cy = self.kf.x[1][0]
        self.bbox = self._centroid_to_bbox(filtered_cx, filtered_cy)


class ReIDKalmanIoUTracker:
    
    def __init__(self, reid_extractor, max_age=20, min_hits=30, 
                 iou_threshold=0.3, alpha=0.5, beta=0.5, dt=0.1):
        self.reid_extractor = reid_extractor
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.alpha = alpha  # IoU weight
        self.beta = beta    # Appearance weight
        self.dt = dt
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
        
    def compute_iou(self, bbox1, bbox2):
        x1, y1, w1, h1 = bbox1
        x2, y2, w2, h2 = bbox2
        
        x_left = max(x1, x2)
        y_top = max(y1, y2)
        x_right = min(x1 + w1, x2 + w2)
        y_bottom = min(y1 + h1, y2 + h2)
        
        if x_right < x_left or y_bottom < y_top:
            return 0.0
        
        intersection_area = (x_right - x_left) * (y_bottom - y_top)
        bbox1_area = w1 * h1
        bbox2_area = w2 * h2
        union_area = bbox1_area + bbox2_area - intersection_area
        
        iou = intersection_area / union_area if union_area > 0 else 0.0
        return iou
    
    def create_combined_cost_matrix(self, detections, detection_features, frame):
        N = len(self.tracks)
        M = len(detections)
        
        if N == 0 or M == 0:
            return np.empty((N, M))
        
        # IoU matrix
        iou_matrix = np.zeros((N, M))
        for i, track in enumerate(self.tracks):
            predicted_bbox = track.predicted_bbox
            for j, detection in enumerate(detections):
                bbox_det = detection[:4]
                iou_matrix[i, j] = self.compute_iou(predicted_bbox, bbox_det)
        
        # Appearance similarity matrix (cosine similarity)
        appearance_matrix = np.zeros((N, M))
        for i, track in enumerate(self.tracks):
            for j, det_features in enumerate(detection_features):
                # Use cosine similarity (dot product of normalized vectors)
                similarity = self.reid_extractor.compute_cosine_similarity(
                    track.features, det_features
                )
                appearance_matrix[i, j] = similarity
        
        # Combined cost: α * (1-IoU) + β * (1-CosineSim)
        iou_cost = 1.0 - iou_matrix
        appearance_cost = 1.0 - appearance_matrix
        combined_matrix = self.alpha * iou_cost + self.beta * appearance_cost
        
        return combined_matrix
    
    def associate_detections_to_tracks(self, detections, detection_features, frame):

        if len(self.tracks) == 0:
            return [], [], list(range(len(detections)))
        
        if len(detections) == 0:
            return [], list(range(len(self.tracks))), []
        
        # Create combined cost matrix
        cost_matrix = self.create_combined_cost_matrix(
            detections, detection_features, frame
        )
        
        # Apply Hungarian algorithm
        track_indices, detection_indices = linear_sum_assignment(cost_matrix)
        
        # Filter matches based on minimum threshold
        matches = []
        unmatched_tracks = []
        unmatched_detections = list(range(len(detections)))
        
        for track_idx, det_idx in zip(track_indices, detection_indices):
            # Accept match if cost is below 1.0 (reasonable match)
            if cost_matrix[track_idx, det_idx] < 1.0:
                matches.append((track_idx, det_idx))
                unmatched_detections.remove(det_idx)
            else:
                unmatched_tracks.append(track_idx)
        
        # Add tracks that were not assigned
        all_track_indices = set(range(len(self.tracks)))
        matched_track_indices = set([m[0] for m in matches])
        unmatched_tracks.extend(list(all_track_indices - matched_track_indices - set(unmatched_tracks)))
        
        return matches, unmatched_tracks, unmatched_detections
    
    def update(self, detections, frame, frame_id):
        self.frame_count += 1
        
        # Mark all tracks as missed
        for track in self.tracks:
            track.missed += 1
            track.age += 1
        
        # Predict all tracks
        for track in self.tracks:
            track.predict()
        
        # Extract ReID features for all detections
        detection_features = []
        for detection in detections:
            bbox = detection[:4]
            features = self.reid_extractor.extract_features(frame, bbox)
            detection_features.append(features)
        
        # Associate using combined similarity
        matches, unmatched_tracks, unmatched_detections = self.associate_detections_to_tracks(
            detections, detection_features, frame
        )
        
        # Update matched tracks
        for track_idx, det_idx in matches:
            bbox = detections[det_idx][:4]
            features = detection_features[det_idx]
            self.tracks[track_idx].update(bbox, features)
        
        # Create new tracks for unmatched detections
        for det_idx in unmatched_detections:
            bbox = detections[det_idx][:4]
            features = detection_features[det_idx]
            new_track = ReIDKalmanTrack(self.next_id, bbox, frame_id, features, self.dt)
            self.tracks.append(new_track)
            self.next_id += 1
        
        # Remove old tracks
        self.tracks = [t for t in self.tracks if t.missed <= self.max_age]
        
        # Return tracked objects
        tracked_objects = []
        for track in self.tracks:
            if track.missed == 0:
                # Just matched - show actual box
                tracked_objects.append((track.id, track.bbox, track.predicted_bbox, False))
            elif track.total_matches >= self.min_hits and track.missed <= 5:
                # Established track showing prediction
                tracked_objects.append((track.id, track.predicted_bbox, track.predicted_bbox, True))
        
        return tracked_objects
