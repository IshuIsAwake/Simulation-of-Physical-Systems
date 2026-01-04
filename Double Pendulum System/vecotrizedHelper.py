import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Optional, Dict, List, Union, Tuple
from doublePendulum import DoublePendulum as dp

class GeneralSolver:
    def __init__(self, derivative_func: Callable[[float, np.ndarray], np.ndarray], start_t: float, start_state: Union[float, List[float], np.ndarray], step_size: float = 0.01, model=None):
        
        self.f = derivative_func
        self.t0 = start_t
        self.h = step_size
        
        # This stores the physics model like double pendulum or 3 body etc. 
        self.model = model
        
        self.y0 = np.array(start_state, dtype=float).flatten()
        self.dimension = len(self.y0)
        
        self.df: Optional[pd.DataFrame] = None
        self.has_actual = False

        self.font_title = {'family': 'serif', 'color': 'black', 'size': 20, 'weight': 'bold'}
        self.font_label = {'family': 'sans-serif', 'color': 'darkblue', 'size': 14, 'style': 'italic'}

    def solve(self, t_end: float, method: str = "RK4", tol: float = 1e-6) -> pd.DataFrame: 

        methods_map = {
            "RK4": self._solve_rk4,
            "RK45": lambda t, y, h: self._solve_rk45(t, y, h, tol)
        }
        
        if method not in methods_map:
            raise ValueError(f"Method {method} not supported. Choose 'RK4' or 'RK45'.")

        t_values = [self.t0]
        y_values = [self.y0]
        
        curr_t = self.t0
        curr_y = self.y0
        curr_h = self.h 

        solver = methods_map[method]
        
        print(f"Starting simulation using {method} (Dim: {self.dimension})...")
        
        while curr_t < t_end:
            if curr_t + curr_h > t_end:
                curr_h = t_end - curr_t

            new_t, new_y, new_h = solver(curr_t, curr_y, curr_h)
        
            curr_t = new_t
            curr_y = new_y
            curr_h = new_h 
            
            t_values.append(curr_t)
            y_values.append(curr_y)

        y_matrix = np.vstack(y_values)
        
        data = {"Time": t_values}
        for i in range(self.dimension):
            data[f"State_{i}"] = y_matrix[:, i]
            
        self.df = pd.DataFrame(data)
        
        if self.model is not None and hasattr(self.model, "compute_trajectory"):
            state_matrix = self.df.iloc[:, 1:].to_numpy()
            try: 
                # Currently hadcoded for double pendulum
                x1, y1, x2, y2 = self.model.compute_trajectory(state_matrix)
                self.df["x1"] = x1
                self.df["y1"] = y1
                self.df["x2"] = x2
                self.df["y2"] = y2
            except Exception as e:
                print(f"Warning: Could not auto-compute trajectory. Reason: {e}")

        self.method_used = method
        return self.df

    def _solve_rk4(self, t: float, y: np.ndarray, h: float) -> Tuple[float, np.ndarray, float]:
        k1 = self.f(t, y)
        k2 = self.f(t + 0.5*h, y + 0.5*h*k1)
        k3 = self.f(t + 0.5*h, y + 0.5*h*k2)
        k4 = self.f(t + h, y + h*k3)
        y_next = y + (h / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        return t + h, y_next, h 

    def _solve_rk45(self, t: float, y: np.ndarray, h: float, tol: float) -> Tuple[float, np.ndarray, float]:
        c = [0, 1/5, 3/10, 3/5, 1, 7/8]
        a = [[],[1/5],[3/40, 9/40],[3/10, -9/10, 6/5],[-11/54, 5/2, -70/27, 35/27],[1631/55296, 175/512, 575/13824, 44275/110592, 253/4096]]
        b5 = [37/378, 0, 250/621, 125/594, 0, 512/1771] 
        b4 = [2825/27648, 0, 18575/48384, 13525/55296, 277/14336, 1/4] 

        max_rel_error = 0.0

        while True:
            k = [np.zeros_like(y) for _ in range(6)]
            k[0] = self.f(t, y)
            k[1] = self.f(t + c[1]*h, y + h*(a[1][0]*k[0]))
            k[2] = self.f(t + c[2]*h, y + h*(a[2][0]*k[0] + a[2][1]*k[1]))
            k[3] = self.f(t + c[3]*h, y + h*(a[3][0]*k[0] + a[3][1]*k[1] + a[3][2]*k[2]))
            k[4] = self.f(t + c[4]*h, y + h*(a[4][0]*k[0] + a[4][1]*k[1] + a[4][2]*k[2] + a[4][3]*k[3]))
            k[5] = self.f(t + c[5]*h, y + h*(a[5][0]*k[0] + a[5][1]*k[1] + a[5][2]*k[2] + a[5][3]*k[3] + a[5][4]*k[4]))

            y_5th = y + h * sum(b5[i] * k[i] for i in range(6))
            y_4th = y + h * sum(b4[i] * k[i] for i in range(6))

            error = np.abs(y_5th - y_4th)
            max_rel_error = np.max(error)
            if max_rel_error == 0:
                scale = 2.0
            else:
                scale = 0.9 * (tol / max_rel_error)**0.2

            if max_rel_error < tol:
                next_h = h * min(scale, 2.0) 
                return t + h, y_5th, next_h
            else:
                h = h * max(scale, 0.1)

    def save_results(self, filename: str):
        if self.df is None:
            print("Error: No data to save. Run solve() first.")
            return
        try:
            if filename.endswith('.csv'):
                self.df.to_csv(filename, index=False)
            elif filename.endswith('.xlsx'):
                self.df.to_excel(filename, index=False)
            print(f"Saved to {filename}")
        except Exception as e:
            print(f"Error saving file: {e}")

    def plot_time_series(self, states_to_plot: List[int] = None, title: str = "System Evolution"):
        if self.df is None: return

        plt.figure(figsize=(12, 6))
        
        if states_to_plot is None:
            states_to_plot = range(self.dimension)

        for i in states_to_plot:
            col_name = f"State_{i}"
            if col_name in self.df.columns:
                plt.plot(self.df["Time"], self.df[col_name], label=f"y[{i}]", linewidth=1.5)

        self._apply_plot_layout(title, "Time (s)", "State Value")

    def plot_phase(self, x_state_idx: int, y_state_idx: int, title: str = "Phase Space"):
        if self.df is None: return
        
        col_x = f"State_{x_state_idx}"
        col_y = f"State_{y_state_idx}"

        plt.figure(figsize=(10, 10))
        plt.scatter(self.df[col_x], self.df[col_y], c=self.df["Time"], cmap='jet', s=1)
        plt.colorbar(label='Time')
        self._apply_plot_layout(title, f"y[{x_state_idx}]", f"y[{y_state_idx}]")

    def plot_trajectory(self, title: str = "Mass Positions vs Time" , req = ["x1", "y1", "x2", "y2"]):

        if self.df is None: 
            return
        
        required = req
        if not all(col in self.df.columns for col in required):
            print("Trajectory data missing. Ensure you passed the 'model' to GeneralSolver and it has 'compute_trajectory'.")
            return

        plt.figure(figsize=(12, 6))
        for col in required:
            label = f"{col} (Mass 1)" if "1" in col else f"{col} (Mass 2)"
            plt.plot(self.df["Time"], self.df[col], label=label, linewidth=1.5)

        self._apply_plot_layout(title, "Time (s)", "Position (m)")

    def _apply_plot_layout(self, title, xlabel, ylabel):
        plt.title(title, **self.font_title)
        plt.xlabel(xlabel, **self.font_label)
        plt.ylabel(ylabel, **self.font_label)
        plt.grid(True, which='both', alpha=0.3, linestyle="--")
        plt.legend()
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    obj1 = dp(9.81 , [1,1] , [1,1] , [np.pi , 0, np.pi, 0])
    
    objsolver = GeneralSolver(obj1.derivative, start_t=0, start_state=obj1.Init, step_size=0.01, model=obj1)
    
    objsolver.solve(t_end=60, method="RK4") 
    
    objsolver.plot_time_series(states_to_plot=[0, 2], title="Double Pendulum Angles")

    objsolver.plot_phase(x_state_idx=0 , y_state_idx=1)
    
    objsolver.plot_trajectory()
