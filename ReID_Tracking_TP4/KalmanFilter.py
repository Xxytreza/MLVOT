import numpy as np
class KalmanFilter:
    def __init__(self, dt, x, y, u_x, u_y, std_acc, x_sdt_meas, y_sdt_meas):
        # Time step
        self.dt = dt
        
        # Control input vector
        self.u = np.array([[u_x], [u_y]])
        
        # Initial state with x, y position
        self.x = np.array([[x], [y], [0], [0]])
        
        # State transition matrix A
        self.A = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1]
        ])
        
        # Control input matrix B
        self.B = np.array([
            [0.5 * dt**2, 0],
            [0, 0.5 * dt**2],
            [dt, 0],
            [0, dt]
        ])
        
        # Measurement mapping matrix H
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0]
        ])
        
        # Process noise covariance matrix Q
        self.Q = np.array([
            [dt**4 / 4, 0, dt**3 / 2, 0],
            [0, dt**4 / 4, 0, dt**3 / 2],
            [dt**3 / 2, 0, dt**2, 0],
            [0, dt**3 / 2, 0, dt**2]
        ]) * std_acc**2
        
        # Measurement noise covariance matrix R
        self.R = np.array([
            [x_sdt_meas**2, 0],
            [0, y_sdt_meas**2]
        ])
        
        # Initial error covariance matrix P
        self.P = np.eye(4)

    def predict(self):
        # Predict state
        self.x = np.dot(self.A, self.x) + np.dot(self.B, self.u)
        
        # Predict error covariance
        self.P = np.dot(np.dot(self.A, self.P), self.A.T) + self.Q
        
        return self.x

    def update(self, z):
        # Compute innovation covariance
        S = np.dot(np.dot(self.H, self.P), self.H.T) + self.R
        
        # Compute Kalman gain
        K = np.dot(np.dot(self.P, self.H.T), np.linalg.inv(S))
        
        # Update state estimate
        self.x = self.x + np.dot(K, (z - np.dot(self.H, self.x)))
        
        # Update error covariance
        I = np.eye(4)
        self.P = np.dot((I - np.dot(K, self.H)), self.P)
        
        return self.x
