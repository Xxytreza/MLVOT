import numpy as np


def load_detections(det_file_path):
    detections_dict = {}
    
    try:
        with open(det_file_path, 'r') as f:
            for line in f:
                # Parse values (try both comma and space separated)
                if ',' in line:
                    values = line.strip().split(',')
                else:
                    values = line.strip().split()
                
                if len(values) < 7:
                    continue
                
                frame = int(float(values[0]))
                # id = int(float(values[1]))  # Not used in detection
                bb_left = float(values[2])
                bb_top = float(values[3])
                bb_width = float(values[4])
                bb_height = float(values[5])
                conf = float(values[6])
                
                # Initialize frame list if not exists
                if frame not in detections_dict:
                    detections_dict[frame] = []
                
                # Store detection as [x, y, width, height, confidence]
                detection = [bb_left, bb_top, bb_width, bb_height, conf]
                detections_dict[frame].append(detection)
                
    except FileNotFoundError:
        print(f"Error: Detection file not found: {det_file_path}")
        return {}
    except Exception as e:
        print(f"Error loading detections: {e}")
        return {}
    
    return detections_dict


def save_tracking_results(results, output_file_path, sequence_name):
    try:
        with open(output_file_path, 'w') as f:
            for frame_id, track_id, bbox in results:
                x, y, width, height = bbox
                line = f"{frame_id},{track_id},{x},{y},{width},{height},1,-1,-1,-1\n"
                f.write(line)
        
        print(f"Tracking results saved to: {output_file_path}")
        print(f"Total tracked instances: {len(results)}")
        
    except Exception as e:
        print(f"Error saving tracking results: {e}")


def load_ground_truth(gt_file_path):
    gt_dict = {}
    
    try:
        with open(gt_file_path, 'r') as f:
            for line in f:
                # Parse values (try both comma and space separated)
                if ',' in line:
                    values = line.strip().split(',')
                else:
                    values = line.strip().split()
                
                if len(values) < 7:
                    continue
                
                frame = int(float(values[0]))
                track_id = int(float(values[1]))
                bb_left = float(values[2])
                bb_top = float(values[3])
                bb_width = float(values[4])
                bb_height = float(values[5])
                
                if frame not in gt_dict:
                    gt_dict[frame] = []
                
                gt_dict[frame].append((track_id, [bb_left, bb_top, bb_width, bb_height]))
                
    except FileNotFoundError:
        print(f"Error: Ground truth file not found: {gt_file_path}")
        return {}
    except Exception as e:
        print(f"Error loading ground truth: {e}")
        return {}
    
    return gt_dict
