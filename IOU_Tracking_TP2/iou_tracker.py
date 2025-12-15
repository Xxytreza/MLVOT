import numpy as np
from scipy.optimize import linear_sum_assignment


class Track:
    def __init__(self, track_id, bbox, frame_id):
        self.id = track_id
        self.bbox = bbox  # [x, y, width, height]
        self.frames_since_update = 0
        self.hits = 1
        self.age = 1
        self.start_frame = frame_id
        
    def update(self, bbox):
        self.bbox = bbox
        self.frames_since_update = 0
        self.hits += 1
        self.age += 1
        
    def predict(self):
        self.age += 1
        self.frames_since_update += 1


class IoUTracker:
    def __init__(self, max_age=30, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.tracks = []
        self.next_id = 1
        self.frame_count = 0
        
    def compute_iou(self, bbox1, bbox2):
        # Extract coordinates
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
            for j, detection in enumerate(detections):
                bbox_det = detection[:4]  # [x, y, width, height]
                iou_matrix[i, j] = self.compute_iou(track.bbox, bbox_det)
        
        return iou_matrix
    
    def associate_detections_to_tracks(self, detections):
        if len(self.tracks) == 0:
            return [], list(range(len(self.tracks))), list(range(len(detections)))
        
        if len(detections) == 0:
            return [], list(range(len(self.tracks))), []
        
        # Create IoU similarity matrix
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
        
        matches, unmatched_tracks, unmatched_detections = self.associate_detections_to_tracks(detections)
        
        for track_idx, det_idx in matches:
            bbox = detections[det_idx][:4]
            self.tracks[track_idx].update(bbox)
        
        for track_idx in sorted(unmatched_tracks, reverse=True):
            self.tracks[track_idx].predict()
            if self.tracks[track_idx].frames_since_update > self.max_age:
                self.tracks.pop(track_idx)
        for det_idx in unmatched_detections:
            bbox = detections[det_idx][:4]
            new_track = Track(self.next_id, bbox, frame_id)
            self.tracks.append(new_track)
            self.next_id += 1
        
        tracked_objects = []
        for track in self.tracks:
            if track.hits >= self.min_hits or self.frame_count <= self.min_hits:
                tracked_objects.append((track.id, track.bbox))
        
        return tracked_objects
    
    def get_all_tracks(self):
        return [(track.id, track.bbox) for track in self.tracks]
