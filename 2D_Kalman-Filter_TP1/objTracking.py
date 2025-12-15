import numpy as np
import cv2
from Detector import detect
from KalmanFilter import KalmanFilter


def main():
    dt = 0.1          # Time for one cycle (sampling time)
    u_x = 1           # Acceleration in x-direction
    u_y = 1           # Acceleration in y-direction
    std_acc = 1       # Process noise magnitude
    x_dt_meas = 0.1   # Standard deviation of measurement in x-direction
    y_dt_meas = 0.1   # Standard deviation of measurement in y-direction
    
    kf = KalmanFilter(dt, u_x, u_y, std_acc, x_dt_meas, y_dt_meas)
    
    video_path = 'video/randomball.avi'
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video file {video_path}")
        return
    
    trajectory = []
    frames_list = []  # Store frames for video saving
    
    # Get video properties for output
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print("Starting object tracking...")
    print("Press 'q' to quit")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        
        if not ret:
            print("End of video or error reading frame")
            break
        
        frame_count += 1
        
        centers = detect(frame)
        
        if len(centers) > 0:
            detected_center = centers[0]
            x_meas = detected_center[0][0]
            y_meas = detected_center[1][0]
            
            predicted_state = kf.predict()
            x_pred = int(predicted_state[0][0])
            y_pred = int(predicted_state[1][0])
            
            z = np.array([[x_meas], [y_meas]])
            estimated_state = kf.update(z)
            x_est = int(estimated_state[0][0])
            y_est = int(estimated_state[1][0])
            
            trajectory.append((x_est, y_est))
            
            cv2.circle(frame, (int(x_meas), int(y_meas)), 5, (0, 255, 0), -1)
            cv2.putText(frame, "Measured", (int(x_meas) + 10, int(y_meas) - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            
            rect_size = 20
            cv2.rectangle(frame, 
                         (x_pred - rect_size // 2, y_pred - rect_size // 2),
                         (x_pred + rect_size // 2, y_pred + rect_size // 2),
                         (255, 0, 0), 2)
            cv2.putText(frame, "Predicted", (x_pred + 10, y_pred - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
            
            cv2.rectangle(frame, 
                         (x_est - rect_size // 2, y_est - rect_size // 2),
                         (x_est + rect_size // 2, y_est + rect_size // 2),
                         (0, 0, 255), 2)
            cv2.putText(frame, "Estimated", (x_est + 10, y_est + 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
            
        else:
            predicted_state = kf.predict()
            x_pred = int(predicted_state[0][0])
            y_pred = int(predicted_state[1][0])
            
            rect_size = 20
            cv2.rectangle(frame, 
                         (x_pred - rect_size // 2, y_pred - rect_size // 2),
                         (x_pred + rect_size // 2, y_pred + rect_size // 2),
                         (255, 0, 0), 2)
            cv2.putText(frame, "Predicted (No Detection)", (x_pred + 10, y_pred - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        if len(trajectory) > 1:
            for i in range(1, len(trajectory)):
                cv2.line(frame, trajectory[i-1], trajectory[i], (255, 255, 0), 2)
        
        cv2.putText(frame, f"Frame: {frame_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        frames_list.append(frame.copy())  # Save frame for video
        
        cv2.imshow('Object Tracking - Kalman Filter', frame)
        
        key = cv2.waitKey(30) & 0xFF
        if key == ord('q'):
            print("Quit requested by user")
            break
    
    cap.release()
    cv2.destroyAllWindows()
    print(f"Tracking complete. Total frames processed: {frame_count}")
    
    # Save video
    if len(frames_list) > 0:
        output_path = 'tp1_kalman_tracking.avi'
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        out = cv2.VideoWriter(output_path, fourcc, fps, (frame_width, frame_height))
        
        print(f"Saving video to {output_path}...")
        for frame in frames_list:
            out.write(frame)
        
        out.release()
        print(f"Video saved successfully: {output_path}")


if __name__ == "__main__":
    main()
