import numpy as np
import cv2
import onnxruntime as ort


class ReIDFeatureExtractor:
    def __init__(self, model_path, input_size=(128, 64)):

        self.model_path = model_path
        self.input_size = input_size  # (height, width)
        
        # Load ONNX model
        try:
            self.session = ort.InferenceSession(model_path)
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            print(f"ReID model loaded: {model_path}")
            print(f"Input shape: {self.session.get_inputs()[0].shape}")
            print(f"Output shape: {self.session.get_outputs()[0].shape}")
        except Exception as e:
            print(f"Error loading ReID model: {e}")
            raise
    
    def preprocess_patch(self, image_patch):
        
      
        # Resize to model input size
        roi_input = cv2.resize(image_patch, (self.input_size[1], self.input_size[0]))
        
        # Convert BGR to RGB
        roi_input = cv2.cvtColor(roi_input, cv2.COLOR_BGR2RGB)
        
        # Convert to float32
        roi_input = roi_input.astype(np.float32)
        
        # ImageNet normalization (applied directly to pixel values 0-255)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        roi_input = (roi_input - mean) / std
        
        # Transpose from HWC to CHW
        roi_input = np.moveaxis(roi_input, -1, 0)
        
        # Add batch dimension
        object_patch = roi_input.astype('float32')
        object_patch = np.expand_dims(object_patch, axis=0)
        
        return object_patch
    
    def extract_features(self, image, bbox):
        x, y, w, h = [int(v) for v in bbox]
        
        # Clip to image boundaries
        img_h, img_w = image.shape[:2]
        x = max(0, min(x, img_w - 1))
        y = max(0, min(y, img_h - 1))
        x2 = max(x + 1, min(x + w, img_w))
        y2 = max(y + 1, min(y + h, img_h))
        
        if x2 <= x or y2 <= y:
            # Return zero vector if invalid bbox
            return np.zeros(512, dtype=np.float32)
        
        # Extract patch
        patch = image[y:y2, x:x2]
        
        if patch.size == 0:
            return np.zeros(512, dtype=np.float32)
        
        # Preprocess
        preprocessed = self.preprocess_patch(patch)
        
        # Run inference
        try:
            features = self.session.run([self.output_name], {self.input_name: preprocessed})[0]
            features = features.flatten()
            
            # L2 normalize features
            norm = np.linalg.norm(features)
            if norm > 0:
                features = features / norm
            
            return features
        except Exception as e:
            print(f"Error extracting features: {e}")
            return np.zeros(512, dtype=np.float32)
    
    def compute_cosine_similarity(self, features1, features2):
        
        return np.dot(features1, features2)
    
    def compute_euclidean_distance(self, features1, features2):
        return np.linalg.norm(features1 - features2)
    
    def compute_normalized_similarity(self, features1, features2):
        distance = self.compute_euclidean_distance(features1, features2)
        return 1.0 / (1.0 + distance)
