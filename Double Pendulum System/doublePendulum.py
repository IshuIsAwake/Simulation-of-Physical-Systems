import numpy as np 
from typing import Callable, Optional, Dict, List, Union, Tuple

class DoublePendulum:
    def __init__(self , G: float , L: Union[List[float], np.ndarray], M: Union[List[float], np.ndarray], Initial_state: Union[List[float], np.ndarray]):
        self.G = G 
        self.L1= L[0] 
        self.L2 = L[1] 
        self.M1 = M[0] 
        self.M2 = M[1] 
        self.Init = Initial_state
        self.current = Initial_state

    def derivative(self, t , state):
        theta1, w1, theta2, w2 = state
        delta = theta2 - theta1
        den1 = (self.M1 + self.M2) * self.L1 - self.M2 * self.L1 * np.cos(delta) * np.cos(delta)
        den2 = (self.L2/self.L1) * den1
        dw1 = (self.M2 * self.L1 * w1 * w1 * np.sin(delta) * np.cos(delta)+ self.M2 * self.G * np.sin(theta2) * np.cos(delta)+ self.M2 * self.L2 * w2 * w2 * np.sin(delta) - (self.M1 + self.M2) * self.G * np.sin(theta1)) / den1
        dw2 = (- self.M2 * self.L2 * w2 * w2 * np.sin(delta) * np.cos(delta) + (self.M1 + self.M2) * self.G * np.sin(theta1) * np.cos(delta)- (self.M1 + self.M2) * self.L1 * w1 * w1 * np.sin(delta)  - (self.M1 + self.M2) * self.G * np.sin(theta2)) / den2
        return np.array([w1, dw1, w2, dw2])
    
    def getCurrentState(self):
        return self.current 
    
    def iterate(self):
        self.current = self.derivative(self.current)

    def getInit(self):
        return self.Init

    def compute_trajectory(self, state_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:

        theta1 = state_matrix[:, 0]
        theta2 = state_matrix[:, 2]

        x1 = self.L1 * np.sin(theta1)
        y1 = -self.L1 * np.cos(theta1)

        x2 = x1 + self.L2 * np.sin(theta2)
        y2 = y1 - self.L2 * np.cos(theta2)

        return x1, y1, x2, y2