import pygame
import numpy as np
from typing import Optional, Callable, Dict, List
import pandas as pd
from NumericalAnalysis import SecondOrder

class NumericalVisualizer:
    def __init__(self, width: int = 1200, height: int = 700):
        pygame.init()
        
        # Display settings
        self.WIDTH = width
        self.HEIGHT = height
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Numerical Methods Visualizer")
        
        # Layout
        self.ANIMATION_WIDTH = int(self.WIDTH * 0.6)
        self.GRAPH_WIDTH = self.WIDTH - self.ANIMATION_WIDTH
        self.ANIMATION_RECT = pygame.Rect(0, 0, self.ANIMATION_WIDTH, self.HEIGHT)
        self.GRAPH_RECT = pygame.Rect(self.ANIMATION_WIDTH, 0, self.GRAPH_WIDTH, self.HEIGHT)
        
        # Colors
        self.COLORS = {
            'background': (0, 0, 0),
            'Actual': (255, 255, 255),
            'Euler': (255, 0, 0),
            'Heun': (0, 255, 0),
            'Midpoint': (255, 165, 0),
            'RK4': (0, 100, 255),
            'ui_bg': (40, 40, 40),
            'ui_text': (200, 200, 200),
            'ui_active': (100, 200, 100),
            'grid': (50, 50, 50),
            'axis': (100, 100, 100)
        }
        
        # Fonts
        self.font_large = pygame.font.Font(None, 48)
        self.font_medium = pygame.font.Font(None, 32)
        self.font_small = pygame.font.Font(None, 24)
        
        # Simulation state
        self.clock = pygame.time.Clock()
        self.FPS = 60
        self.running = True
        self.paused = False
        self.current_frame = 0
        self.speed = 1.0
        
        # Data
        self.solver: Optional[SecondOrder] = None
        self.df: Optional[pd.DataFrame] = None
        self.total_frames = 0
        self.time_values = []
        
        # Method visibility
        self.visible_methods = {
            'Actual': True,
            'Euler': True,
            'Heun': True,
            'Midpoint': True,
            'RK4': True
        }
        
        # Trail settings
        self.max_trail_length = 10
        self.trails = {method: [] for method in self.visible_methods.keys()}
        
        # Pre-render trail surfaces for better performance
        self.trail_surface = pygame.Surface((self.ANIMATION_WIDTH, self.HEIGHT), pygame.SRCALPHA)
        
        # Animation center and scale
        self.center_x = self.ANIMATION_WIDTH // 2
        self.center_y = self.HEIGHT // 2
        self.scale = 50  # pixels per unit
        
        # UI Elements
        self.buttons = self._create_buttons()
        self.checkboxes = self._create_checkboxes()
        self.slider = self._create_slider()
        
        # Phase space toggle
        self.show_phase_space = False
        
    def _create_buttons(self) -> List[Dict]:
        button_y = 20
        button_width = 100
        button_height = 40
        spacing = 120
        
        return [
            {
                'rect': pygame.Rect(self.WIDTH - 350, button_y, button_width, button_height),
                'text': 'Play',
                'action': 'toggle_pause',
                'color': self.COLORS['ui_active']
            },
            {
                'rect': pygame.Rect(self.WIDTH - 230, button_y, button_width, button_height),
                'text': 'Reset',
                'action': 'reset',
                'color': self.COLORS['ui_bg']
            },
            {
                'rect': pygame.Rect(self.WIDTH - 110, button_y, 100, button_height),
                'text': 'Phase',
                'action': 'toggle_phase',
                'color': self.COLORS['ui_bg']
            }
        ]
    
    def _create_checkboxes(self) -> List[Dict]:
        checkbox_x = 20
        checkbox_y = 20
        checkbox_size = 25
        spacing = 35
        
        checkboxes = []
        for i, method in enumerate(['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']):
            checkboxes.append({
                'rect': pygame.Rect(checkbox_x, checkbox_y + i * spacing, checkbox_size, checkbox_size),
                'method': method,
                'color': self.COLORS[method]
            })
        
        return checkboxes
    
    def _create_slider(self) -> Dict:
        slider_width = 200
        slider_height = 20
        slider_x = self.WIDTH - slider_width - 20
        slider_y = self.HEIGHT - 60
        
        return {
            'rect': pygame.Rect(slider_x, slider_y, slider_width, slider_height),
            'handle_x': slider_x + slider_width // 2,
            'dragging': False,
            'min_speed': 0.1,
            'max_speed': 5.0
        }
    
    def setup_simulation(self, 
                        step_size: float,
                        start_x: float,
                        start_y: float,
                        start_ydash: float,
                        derivative_func: Callable[[float, float, float], float],
                        n_terms: int,
                        actual_func: Optional[Callable[[float], float]] = None,
                        scale: float = 50):
        """
        Setup the simulation with a second order differential equation.
        
        Parameters:
        - step_size: Step size for numerical methods
        - start_x: Initial x (time) value
        - start_y: Initial position
        - start_ydash: Initial velocity
        - derivative_func: Function f(x, y, y') that returns y''
        - n_terms: Number of steps to compute
        - actual_func: Optional analytical solution
        - scale: Pixels per unit for visualization
        """
        self.solver = SecondOrder(step_size, start_x, start_y, start_ydash, derivative_func)
        self.df = self.solver.solve(n_terms, actual_func)
        self.total_frames = len(self.df)
        self.time_values = self.df['X'].tolist()
        self.scale = scale
        self.current_frame = 0
        
        # Reset trails
        for method in self.trails.keys():
            self.trails[method] = []
        
        # Update visibility based on available data
        if actual_func is None:
            self.visible_methods['Actual'] = False
    
    def _get_position(self, method: str, frame: int) -> tuple:
        """Get the position of a method at a given frame"""
        if frame >= self.total_frames:
            frame = self.total_frames - 1
        
        y_value = self.df[method].iloc[frame]
        x_pos = self.center_x
        y_pos = self.center_y - int(y_value * self.scale)
        
        return (x_pos, y_pos)
    
    def _draw_animation_panel(self):
        """Draw the main animation panel with moving masses"""
        # Draw panel background
        pygame.draw.rect(self.screen, self.COLORS['background'], self.ANIMATION_RECT)
        
        # Draw center line
        pygame.draw.line(self.screen, self.COLORS['axis'], 
                        (self.center_x, 0), (self.center_x, self.HEIGHT), 2)
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (0, self.center_y), (self.ANIMATION_WIDTH, self.center_y), 2)
        
        # Draw grid (less frequently for performance)
        for i in range(-5, 6):
            y = self.center_y + i * self.scale * 2
            if 0 <= y <= self.HEIGHT:
                pygame.draw.line(self.screen, self.COLORS['grid'],
                               (0, y), (self.ANIMATION_WIDTH, y), 1)
        
        # Clear and redraw trail surface
        self.trail_surface.fill((0, 0, 0, 0))
        
        # Draw trails and masses
        for method in ['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']:
            if not self.visible_methods[method]:
                continue
            
            if method == 'Actual' and method not in self.df.columns:
                continue
            
            color = self.COLORS[method]
            
            # Draw trail - optimized with fewer segments
            trail = self.trails[method]
            if len(trail) > 1:
                # Draw trail in chunks to reduce draw calls
                step = max(1, len(trail) // 25)  # Sample trail points
                for i in range(0, len(trail) - step, step):
                    alpha = int(255 * (i / len(trail)))
                    trail_color = (*color[:3], alpha)
                    
                    start_pos = trail[i]
                    end_pos = trail[min(i + step, len(trail) - 1)]
                    
                    pygame.draw.line(self.trail_surface, trail_color, start_pos, end_pos, 2)
            
            # Draw mass
            pos = self._get_position(method, self.current_frame)
            pygame.draw.circle(self.screen, color, pos, 10)
            pygame.draw.circle(self.screen, (255, 255, 255), pos, 10, 2)
            
            # Draw label next to mass
            label = self.font_small.render(method, True, color)
            self.screen.blit(label, (pos[0] + 20, pos[1] - 10))
        
        # Blit trail surface once
        self.screen.blit(self.trail_surface, (0, 0))
    
    def _draw_graph_panel(self):
        """Draw the position vs time graph"""
        if self.show_phase_space:
            self._draw_phase_space()
            return
        
        # Draw panel background
        pygame.draw.rect(self.screen, (20, 20, 20), self.GRAPH_RECT)
        
        # Graph dimensions
        margin = 40
        graph_x = self.ANIMATION_WIDTH + margin
        graph_y = margin
        graph_width = self.GRAPH_WIDTH - 2 * margin
        graph_height = self.HEIGHT - 2 * margin
        
        # Draw axes
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (graph_x, graph_y + graph_height), 
                        (graph_x + graph_width, graph_y + graph_height), 2)
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (graph_x, graph_y), 
                        (graph_x, graph_y + graph_height), 2)
        
        # Labels
        title = self.font_small.render("Position vs Time", True, self.COLORS['ui_text'])
        self.screen.blit(title, (graph_x + graph_width // 2 - 80, graph_y - 30))
        
        if self.total_frames == 0:
            return
        
        # Find min/max for scaling
        all_values = []
        for method in ['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']:
            if self.visible_methods[method] and method in self.df.columns:
                all_values.extend(self.df[method].tolist()[:self.current_frame + 1])
        
        if not all_values:
            return
        
        y_min = min(all_values)
        y_max = max(all_values)
        y_range = y_max - y_min if y_max != y_min else 1
        
        x_max = self.time_values[self.current_frame]
        x_range = x_max - self.time_values[0] if x_max != self.time_values[0] else 1
        
        # Draw graphs
        for method in ['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']:
            if not self.visible_methods[method]:
                continue
            if method not in self.df.columns:
                continue
            
            color = self.COLORS[method]
            points = []
            
            for i in range(min(self.current_frame + 1, self.total_frames)):
                x_val = self.time_values[i]
                y_val = self.df[method].iloc[i]
                
                x_pixel = graph_x + int((x_val - self.time_values[0]) / x_range * graph_width)
                y_pixel = graph_y + graph_height - int((y_val - y_min) / y_range * graph_height)
                
                points.append((x_pixel, y_pixel))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 2)
    
    def _draw_phase_space(self):
        """Draw phase space (position vs velocity)"""
        pygame.draw.rect(self.screen, (20, 20, 20), self.GRAPH_RECT)
        
        margin = 40
        graph_x = self.ANIMATION_WIDTH + margin
        graph_y = margin
        graph_width = self.GRAPH_WIDTH - 2 * margin
        graph_height = self.HEIGHT - 2 * margin
        
        # Draw axes
        center_x_graph = graph_x + graph_width // 2
        center_y_graph = graph_y + graph_height // 2
        
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (graph_x, center_y_graph), 
                        (graph_x + graph_width, center_y_graph), 2)
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (center_x_graph, graph_y), 
                        (center_x_graph, graph_y + graph_height), 2)
        
        # Labels
        title = self.font_small.render("Phase Space (Position vs Velocity)", True, self.COLORS['ui_text'])
        self.screen.blit(title, (graph_x + graph_width // 2 - 150, graph_y - 30))
        
        if self.total_frames == 0:
            return
        
        # Find min/max for scaling
        all_pos = []
        all_vel = []
        for method in ['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']:
            if self.visible_methods[method] and method in self.df.columns:
                all_pos.extend(self.df[method].tolist()[:self.current_frame + 1])
                vel_col = f'Vel_{method}'
                if vel_col in self.df.columns:
                    all_vel.extend(self.df[vel_col].tolist()[:self.current_frame + 1])
        
        if not all_pos or not all_vel:
            return
        
        pos_min, pos_max = min(all_pos), max(all_pos)
        vel_min, vel_max = min(all_vel), max(all_vel)
        pos_range = pos_max - pos_min if pos_max != pos_min else 1
        vel_range = vel_max - vel_min if vel_max != vel_min else 1
        
        # Draw phase trajectories
        for method in ['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']:
            if not self.visible_methods[method]:
                continue
            if method not in self.df.columns:
                continue
            
            vel_col = f'Vel_{method}'
            if vel_col not in self.df.columns:
                continue
            
            color = self.COLORS[method]
            points = []
            
            for i in range(min(self.current_frame + 1, self.total_frames)):
                pos_val = self.df[method].iloc[i]
                vel_val = self.df[vel_col].iloc[i]
                
                x_pixel = center_x_graph + int((pos_val - (pos_min + pos_max) / 2) / pos_range * graph_width * 0.8)
                y_pixel = center_y_graph - int((vel_val - (vel_min + vel_max) / 2) / vel_range * graph_height * 0.8)
                
                points.append((x_pixel, y_pixel))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 2)
            
            # Draw current point
            if points:
                pygame.draw.circle(self.screen, color, points[-1], 6)
    
    def _draw_ui(self):
        """Draw UI elements (buttons, checkboxes, slider, time)"""
        # Draw time counter
        if self.total_frames > 0:
            current_time = self.time_values[self.current_frame]
            time_text = self.font_large.render(f"t = {current_time:.3f}", True, self.COLORS['ui_text'])
            self.screen.blit(time_text, (self.WIDTH // 2 - 100, 20))
        
        # Draw buttons
        for button in self.buttons:
            color = button['color']
            if button['action'] == 'toggle_pause':
                button['text'] = 'Pause' if not self.paused else 'Play'
                color = self.COLORS['ui_active'] if not self.paused else self.COLORS['ui_bg']
            elif button['action'] == 'toggle_phase':
                color = self.COLORS['ui_active'] if self.show_phase_space else self.COLORS['ui_bg']
            
            pygame.draw.rect(self.screen, color, button['rect'], border_radius=5)
            pygame.draw.rect(self.screen, self.COLORS['ui_text'], button['rect'], 2, border_radius=5)
            
            text = self.font_small.render(button['text'], True, self.COLORS['ui_text'])
            text_rect = text.get_rect(center=button['rect'].center)
            self.screen.blit(text, text_rect)
        
        # Draw checkboxes
        for checkbox in self.checkboxes:
            method = checkbox['method']
            
            # Skip if method doesn't exist in data
            if method == 'Actual' and (self.df is None or method not in self.df.columns):
                continue
            
            pygame.draw.rect(self.screen, checkbox['color'], checkbox['rect'], 
                           0 if self.visible_methods[method] else 2, border_radius=3)
            
            label = self.font_small.render(method, True, checkbox['color'])
            self.screen.blit(label, (checkbox['rect'].x + 35, checkbox['rect'].y))
        
        # Draw speed slider
        slider = self.slider
        pygame.draw.rect(self.screen, self.COLORS['ui_bg'], slider['rect'], border_radius=5)
        pygame.draw.rect(self.screen, self.COLORS['ui_text'], slider['rect'], 2, border_radius=5)
        
        handle_rect = pygame.Rect(slider['handle_x'] - 5, slider['rect'].y - 5, 10, 30)
        pygame.draw.rect(self.screen, self.COLORS['ui_active'], handle_rect, border_radius=5)
        
        speed_text = self.font_small.render(f"Speed: {self.speed:.1f}x", True, self.COLORS['ui_text'])
        self.screen.blit(speed_text, (slider['rect'].x, slider['rect'].y - 30))
    
    def _handle_events(self):
        """Handle pygame events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = event.pos
                
                # Check buttons
                for button in self.buttons:
                    if button['rect'].collidepoint(mouse_pos):
                        if button['action'] == 'toggle_pause':
                            self.paused = not self.paused
                        elif button['action'] == 'reset':
                            self.current_frame = 0
                            for method in self.trails.keys():
                                self.trails[method] = []
                        elif button['action'] == 'toggle_phase':
                            self.show_phase_space = not self.show_phase_space
                
                # Check checkboxes
                for checkbox in self.checkboxes:
                    if checkbox['rect'].collidepoint(mouse_pos):
                        method = checkbox['method']
                        if method == 'Actual' and (self.df is None or method not in self.df.columns):
                            continue
                        self.visible_methods[method] = not self.visible_methods[method]
                
                # Check slider
                if self.slider['rect'].collidepoint(mouse_pos):
                    self.slider['dragging'] = True
            
            elif event.type == pygame.MOUSEBUTTONUP:
                self.slider['dragging'] = False
            
            elif event.type == pygame.MOUSEMOTION:
                if self.slider['dragging']:
                    mouse_x = event.pos[0]
                    slider_left = self.slider['rect'].x
                    slider_right = self.slider['rect'].x + self.slider['rect'].width
                    
                    self.slider['handle_x'] = max(slider_left, min(mouse_x, slider_right))
                    
                    # Update speed
                    ratio = (self.slider['handle_x'] - slider_left) / self.slider['rect'].width
                    self.speed = self.slider['min_speed'] + ratio * (self.slider['max_speed'] - self.slider['min_speed'])
    
    def _update(self):
        """Update simulation state"""
        if not self.paused and self.total_frames > 0:
            # Advance frame based on speed
            self.current_frame += int(self.speed)
            
            if self.current_frame >= self.total_frames:
                self.current_frame = 0
                for method in self.trails.keys():
                    self.trails[method] = []
            
            # Update trails
            for method in ['Actual', 'Euler', 'Heun', 'Midpoint', 'RK4']:
                if not self.visible_methods[method]:
                    continue
                if method not in self.df.columns:
                    continue
                
                pos = self._get_position(method, self.current_frame)
                self.trails[method].append(pos)
                
                if len(self.trails[method]) > self.max_trail_length:
                    self.trails[method].pop(0)
    
    def run(self):
        """Main visualization loop"""
        while self.running:
            self._handle_events()
            self._update()
            
            # Draw everything
            self.screen.fill(self.COLORS['background'])
            self._draw_animation_panel()
            self._draw_graph_panel()
            self._draw_ui()
            
            pygame.display.flip()
            self.clock.tick(self.FPS)
        
        pygame.quit()


# Example usage
if __name__ == "__main__":
    # Spring-mass system: y'' = -k*y (Simple Harmonic Motion)
    # y'' + y = 0, so y'' = -y
    def spring_derivative(x, y, ydash):
        return -y  # Spring constant k=1
    
    # Analytical solution: y(t) = A*cos(t) + B*sin(t)
    # With y(0)=1, y'(0)=0: y(t) = cos(t)
    def actual_solution(t):
        return np.cos(t)
    
    # Create visualizer
    viz = NumericalVisualizer(width=1200, height=700)
    
    # Setup simulation
    viz.setup_simulation(
        step_size=0.1,
        start_x=0.0,
        start_y=1.0,
        start_ydash=0.0,
        derivative_func=spring_derivative,
        n_terms=500,
        actual_func=actual_solution,
        scale=200  # Adjust for better visualization
    )
    
    # Run visualization
    viz.run()