import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Optional, Dict, Union, List

class FirstOrder:
    def __init__(self, step_size: float, start_x: float, start_y: float, derivative_func: Callable[[float, float], float]):# Note fprime takes x y and returns what dy/dx equals
        self.h = step_size
        self.x0 = start_x
        self.y0 = start_y
        self.f = derivative_func
        
        self.df: Optional[pd.DataFrame] = None
        self.has_actual: bool = False

        # Styles
        self.font_title = {'family': 'serif', 'color': 'black', 'size': 20, 'weight': 'bold'}
        self.font_label = {'family': 'sans-serif', 'color': 'darkblue', 'size': 14, 'style': 'italic'}

    def solve(self, n_terms: int, actual_func: Optional[Callable[[float], float]] = None) -> pd.DataFrame: # Note, only for explicit functions, hence the single argument
        
        x_values = [self.x0 + self.h * i for i in range(n_terms + 1)]

        y_euler = [self.y0]
        y_heun = [self.y0]
        y_mid = [self.y0]
        y_rk4 = [self.y0]

        
        for i in range(n_terms):
            xn = x_values[i]
            
            e_curr = y_euler[-1]
            h_curr = y_heun[-1]
            m_curr = y_mid[-1]
            r_curr = y_rk4[-1]

            # Euler
            y_euler.append(e_curr + self.h * self.f(xn, e_curr))

            # Heun
            slope_a = self.f(xn, h_curr)
            predictor = h_curr + self.h * slope_a
            slope_b = self.f(xn + self.h, predictor)
            y_heun.append(h_curr + (self.h / 2.0) * (slope_a + slope_b))

            # Midpoint (RK2)
            k1_m = self.f(xn, m_curr)
            y_mid_step = m_curr + 0.5 * self.h * k1_m
            k2_m = self.f(xn + 0.5 * self.h, y_mid_step)
            y_mid.append(m_curr + self.h * k2_m)

            # RK4
            k1 = self.f(xn, r_curr)
            k2 = self.f(xn + 0.5 * self.h, r_curr + 0.5 * self.h * k1)
            k3 = self.f(xn + 0.5 * self.h, r_curr + 0.5 * self.h * k2)
            k4 = self.f(xn + self.h, r_curr + self.h * k3)
            y_rk4.append(r_curr + (self.h / 6.0) * (k1 + 2*k2 + 2*k3 + k4))

        
        data = {
            "X": x_values,
            "Euler": y_euler,
            "Heun": y_heun,
            "Midpoint": y_mid,
            "RK4": y_rk4
        }

        if actual_func:
            self.has_actual = True
            data["Actual"] = [actual_func(x) for x in x_values]
            self.df = pd.DataFrame(data)
            
            self.df["Err_Euler"] = self.df["Actual"] - self.df["Euler"]
            self.df["Err_Heun"] = self.df["Actual"] - self.df["Heun"]
            self.df["Err_Midpoint"] = self.df["Actual"] - self.df["Midpoint"]
            self.df["Err_RK4"] = self.df["Actual"] - self.df["RK4"]
        else:
            self.has_actual = False
            self.df = pd.DataFrame(data)

        return self.df

    def save_results(self, filename: str):
        # Run solve first
        if self.df is None:
            print("Error: No data to save. Run solve() first.")
            return

        try:
            if filename.endswith('.csv'):
                self.df.to_csv(filename, index=False)
                print(f"Successfully saved to {filename}")
            elif filename.endswith('.xlsx'):
                # Requires 'openpyxl' library installed
                self.df.to_excel(filename, index=False)
                print(f"Successfully saved to {filename}")
            else:
                print("Error: Unsupported file extension. Please use .csv or .xlsx")
        except ImportError as e:
            print(f"Missing dependency for export: {e}")
        except Exception as e:
            print(f"Error saving file: {e}")

    # Private method
    def _get_plot_styles(self, user_styles: Optional[Dict]) -> Dict: # User can send plot styles
        defaults = {
            "Actual":   {"color": "black",  "linestyle": "-",  "label": "Actual"},
            "Euler":    {"color": "red",    "linestyle": "--", "label": "Euler"},
            "Heun":     {"color": "green",  "linestyle": ":",  "label": "Heun"},
            "Midpoint": {"color": "orange", "linestyle": "-.", "label": "Midpoint"},
            "RK4":      {"color": "blue",   "linestyle": "-",  "label": "RK4"}
        }
        if user_styles:
            for method, style in user_styles.items():
                if method in defaults:
                    defaults[method].update(style) # Update only the ones user provided
        return defaults

    def plot(self, fig_size=(12, 6), styles: Optional[Dict] = None, title: str = "Numerical Solutions" ,Actual:bool = True , Euler: bool = True , Heun: bool = True, Midpoint: bool = True , RK4: bool = True, xbins: int = 40 , ybins: int = 20):
        # Run solve first 
        if self.df is None:
            print("Error: Run solve() method first.")
            return

        plt.figure(figsize=fig_size)
        style_dict = self._get_plot_styles(styles)
        
        methods = []
        if (Euler):
            methods.append("Euler") 

        if (Heun):
            methods.append("Heun")
        
        if (Midpoint):
            methods.append("Midpoint")
        
        if (RK4):
            methods.append("RK4")
        
        if self.has_actual and Actual:
            methods.insert(0, "Actual")

        for method in methods:
            plt.plot(self.df["X"], self.df[method], **style_dict[method])

        plt.locator_params(axis = "x" , nbins = xbins )
        plt.locator_params(axis="y" , nbins = ybins)
        self._apply_plot_layout(title, "X", "Y")

    def plot_error(self, fig_size=(12, 6), styles: Optional[Dict] = None, absolute: bool = False , Euler: bool = True , Heun: bool = True, Midpoint: bool = True , RK4: bool = True, xbins: int = 40 , ybins: int = 20):
        # Solve on pen paper first
        if self.df is None or not self.has_actual:
            print("Error: Cannot plot error without analytical solution.")
            return

        plt.figure(figsize=fig_size)
        style_dict = self._get_plot_styles(styles)
        
        methods = []
        if (Euler):
            methods.append("Euler") 

        if (Heun):
            methods.append("Heun")
        
        if (Midpoint):
            methods.append("Midpoint")
        
        if (RK4):
            methods.append("RK4")

        for method in methods:
            error_col = f"Err_{method}"
            y_data = self.df[error_col].abs() if absolute else self.df[error_col] # take mod if user wants it
            
            params = style_dict[method].copy()
            params["label"] = f"{method} Error"
            plt.plot(self.df["X"], y_data, **params)

        title = "Absolute Error" if absolute else "Numerical Error"
        plt.locator_params(axis = "x" , nbins = xbins )
        plt.locator_params(axis="y" , nbins = ybins)
        self._apply_plot_layout(title, "X", "Error")

    # Private method
    def _apply_plot_layout(self, title, xlabel, ylabel):
        plt.title(title, **self.font_title) # Unpacking the dicts. 
        plt.xlabel(xlabel, **self.font_label)
        plt.ylabel(ylabel, **self.font_label)
        plt.grid(True, which='both', alpha=0.6, linestyle="--")
        plt.xticks(rotation = 90)
        plt.minorticks_on()
        plt.legend()
        plt.tight_layout()
        plt.show()

class SecondOrder:
    def __init__(self, step_size: float, start_x: float, start_y: float, start_ydash: float, second_derivative_func: Callable[[float, float, float], float]):

        self.h = step_size
        self.x0 = start_x
        self.y0 = start_y
        self.ydash0 = start_ydash
        self.f = second_derivative_func 
        
        self.df: Optional[pd.DataFrame] = None
        self.has_actual: bool = False


        self.font_title = {'family': 'serif', 'color': 'black', 'size': 20, 'weight': 'bold'}
        self.font_label = {'family': 'sans-serif', 'color': 'darkblue', 'size': 14, 'style': 'italic'}

    def solve(self, n_terms: int, actual_func: Optional[Callable[[float], float]] = None) -> pd.DataFrame:
        
        x_values = [self.x0 + self.h * i for i in range(n_terms + 1)]
        
        # Euler
        y_euler = [self.y0]
        ydash_euler = [self.ydash0]

        # Heun
        y_heun = [self.y0]
        ydash_heun = [self.ydash0]
        
        # Midpoint
        y_mid = [self.y0]
        ydash_mid = [self.ydash0]
        
        # RK4
        y_rk4 = [self.y0]
        ydash_rk4 = [self.ydash0]

        for i in range(n_terms):
            # Note: ydash is v
            xn = x_values[i]
            
            e_y, e_v = y_euler[-1], ydash_euler[-1]
            h_y, h_v = y_heun[-1], ydash_heun[-1]
            m_y, m_v = y_mid[-1], ydash_mid[-1]
            r_y, r_v = y_rk4[-1], ydash_rk4[-1]

            # Euler
            y_euler.append(e_y + self.h * e_v)
            ydash_euler.append(e_v + self.h * self.f(xn, e_y, e_v))

            slope_a_y = h_v
            slope_a_v = self.f(xn, h_y, h_v)
            
            # Heun
            pred_y = h_y + self.h * slope_a_y
            pred_v = h_v + self.h * slope_a_v
            
            slope_b_y = pred_v
            slope_b_v = self.f(xn + self.h, pred_y, pred_v)
            
            y_heun.append(h_y + (self.h / 2.0) * (slope_a_y + slope_b_y))
            ydash_heun.append(h_v + (self.h / 2.0) * (slope_a_v + slope_b_v))

            # Midpoint
            k1_y = m_v
            k1_v = self.f(xn, m_y, m_v)

            mid_y_step = m_y + 0.5 * self.h * k1_y
            mid_v_step = m_v + 0.5 * self.h * k1_v

            k2_y = mid_v_step
            k2_v = self.f(xn + 0.5 * self.h, mid_y_step, mid_v_step)
            
            y_mid.append(m_y + self.h * k2_y)
            ydash_mid.append(m_v + self.h * k2_v)

            # RK 4
            k1_y = r_v
            k1_v = self.f(xn, r_y, r_v)

            k2_y = r_v + 0.5 * self.h * k1_v
            k2_v = self.f(xn + 0.5 * self.h, r_y + 0.5 * self.h * k1_y, r_v + 0.5 * self.h * k1_v)

            k3_y = r_v + 0.5 * self.h * k2_v
            k3_v = self.f(xn + 0.5 * self.h, r_y + 0.5 * self.h * k2_y, r_v + 0.5 * self.h * k2_v)

            k4_y = r_v + self.h * k3_v
            k4_v = self.f(xn + self.h, r_y + self.h * k3_y, r_v + self.h * k3_v)
            
            y_rk4.append(r_y + (self.h / 6.0) * (k1_y + 2*k2_y + 2*k3_y + k4_y))
            ydash_rk4.append(r_v + (self.h / 6.0) * (k1_v + 2*k2_v + 2*k3_v + k4_v))

        data = {
            "X": x_values,
            "Euler": y_euler,
            "Heun": y_heun,
            "Midpoint": y_mid,
            "RK4": y_rk4,
            "Vel_Euler":ydash_euler , 
            "Vel_Heun": ydash_heun, 
            "Vel_Midpoint": ydash_mid,
            "Vel_RK4": ydash_rk4
        }

        if actual_func:
            self.has_actual = True
            data["Actual"] = [actual_func(x) for x in x_values]
            self.df = pd.DataFrame(data)
            
            self.df["Err_Euler"] = self.df["Actual"] - self.df["Euler"]
            self.df["Err_Heun"] = self.df["Actual"] - self.df["Heun"]
            self.df["Err_Midpoint"] = self.df["Actual"] - self.df["Midpoint"]
            self.df["Err_RK4"] = self.df["Actual"] - self.df["RK4"]
        else:
            self.has_actual = False
            self.df = pd.DataFrame(data)

        return self.df

    def save_results(self, filename: str):
        # Run solve first
        if self.df is None:
            print("Error: No data to save. Run solve() first.")
            return

        try:
            if filename.endswith('.csv'):
                self.df.to_csv(filename, index=False)
                print(f"Successfully saved to {filename}")
            elif filename.endswith('.xlsx'):
                # Requires 'openpyxl' library installed
                self.df.to_excel(filename, index=False)
                print(f"Successfully saved to {filename}")
            else:
                print("Error: Unsupported file extension. Please use .csv or .xlsx")
        except ImportError as e:
            print(f"Missing dependency for export: {e}")
        except Exception as e:
            print(f"Error saving file: {e}")

    # Private method
    def _get_plot_styles(self, user_styles: Optional[Dict]) -> Dict:
        defaults = {
            "Actual":   {"color": "black",  "linestyle": "-",  "label": "Actual"},
            "Euler":    {"color": "red",    "linestyle": "--", "label": "Euler"},
            "Heun":     {"color": "green",  "linestyle": ":",  "label": "Heun"},
            "Midpoint": {"color": "orange", "linestyle": "-.", "label": "Midpoint"},
            "RK4":      {"color": "blue",   "linestyle": "-",  "label": "RK4"}
        }
        if user_styles:
            for method, style in user_styles.items():
                if method in defaults:
                    defaults[method].update(style)
        return defaults

    def plot(self, fig_size=(12, 6), styles: Optional[Dict] = None, title: str = "Second Order Solutions", Actual:bool = True , Euler: bool = True , Heun: bool = True, Midpoint: bool = True , RK4: bool = True, xbins: int = 40 , ybins: int = 20):
        # Run solve first 
        if self.df is None:
            print("Error: Run solve() method first.")
            return

        plt.figure(figsize=fig_size)
        style_dict = self._get_plot_styles(styles)
        
        methods = []
        if (Euler):
            methods.append("Euler") 

        if (Heun):
            methods.append("Heun")
        
        if (Midpoint):
            methods.append("Midpoint")
        
        if (RK4):
            methods.append("RK4")
        
        if self.has_actual and Actual:
            methods.insert(0, "Actual")

        for method in methods:
            plt.plot(self.df["X"], self.df[method], **style_dict[method])

        plt.locator_params(axis = "x" , nbins = xbins )
        plt.locator_params(axis="y" , nbins = ybins)
        self._apply_plot_layout(title, "X", "Y")

    def plot_error(self, fig_size=(12, 6), styles: Optional[Dict] = None, absolute: bool = False , Euler: bool = True , Heun: bool = True, Midpoint: bool = True , RK4: bool = True, xbins: int = 40 , ybins: int = 20):
        # Solve on pen paper first
        if self.df is None or not self.has_actual:
            print("Error: Cannot plot error without analytical solution.")
            return

        plt.figure(figsize=fig_size)
        style_dict = self._get_plot_styles(styles)
        
        methods = []
        if (Euler):
            methods.append("Euler") 

        if (Heun):
            methods.append("Heun")
        
        if (Midpoint):
            methods.append("Midpoint")
        
        if (RK4):
            methods.append("RK4")

        for method in methods:
            error_col = f"Err_{method}"
            y_data = self.df[error_col].abs() if absolute else self.df[error_col]
            
            params = style_dict[method].copy()
            params["label"] = f"{method} Error"
            plt.plot(self.df["X"], y_data, **params)

        title = "Absolute Error" if absolute else "Numerical Error"
        plt.locator_params(axis = "x" , nbins = xbins )
        plt.locator_params(axis="y" , nbins = ybins)
        self._apply_plot_layout(title, "X", "Error")

    # Private method
    def _apply_plot_layout(self, title, xlabel, ylabel):
        plt.title(title, **self.font_title)
        plt.xlabel(xlabel, **self.font_label)
        plt.ylabel(ylabel, **self.font_label)
        plt.grid(True, which='both', alpha=0.6, linestyle="--")
        plt.xticks(rotation = 90)
        plt.minorticks_on()
        plt.legend()
        plt.tight_layout()
        plt.show()