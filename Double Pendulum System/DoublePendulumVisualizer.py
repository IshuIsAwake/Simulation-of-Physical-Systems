import pygame
import numpy as np
from typing import List, Dict, Tuple, Optional
import pandas as pd
from doublePendulum import DoublePendulum
from vecotrizedHelper import GeneralSolver
import config

class DoublePendulumVisualizer:
    def __init__(self, width: int = 1400, height: int = 800):
        pygame.init()
        
        # Display settings
        self.WIDTH = width
        self.HEIGHT = height
        self.screen = pygame.display.set_mode((self.WIDTH, self.HEIGHT))
        pygame.display.set_caption("Double Pendulum Chaos Visualizer")
        
        # Layout
        self.ANIMATION_WIDTH = int(self.WIDTH * 0.65)
        self.GRAPH_WIDTH = self.WIDTH - self.ANIMATION_WIDTH
        self.ANIMATION_RECT = pygame.Rect(0, 0, self.ANIMATION_WIDTH, self.HEIGHT)
        self.GRAPH_RECT = pygame.Rect(self.ANIMATION_WIDTH, 0, self.GRAPH_WIDTH, self.HEIGHT)
        
        # Colors - 5 pendulums max
        self.PENDULUM_COLORS = config.PENDULUM_COLORS
        
        self.COLORS = {
            'background': config.BACKGROUND_COLOR,
            'ui_bg': config.UI_BACKGROUND,
            'ui_text': config.UI_TEXT,
            'ui_active': config.UI_ACTIVE,
            'grid': config.GRID_COLOR,
            'axis': config.AXIS_COLOR,
            'trace': config.TRACE_ALPHA
        }
        
        # Fonts
        self.font_large = pygame.font.Font(None, 42)
        self.font_medium = pygame.font.Font(None, 28)
        self.font_small = pygame.font.Font(None, 22)
        self.font_tiny = pygame.font.Font(None, 18)
        
        # Simulation state
        self.clock = pygame.time.Clock()
        self.FPS = config.DEFAULT_FPS
        self.running = True
        self.paused = False
        self.current_frame = 0
        self.speed = config.DEFAULT_SPEED
        
        # Pendulum data
        self.pendulums: List[Dict] = []  
        self.solvers: List[GeneralSolver] = []
        self.dataframes: List[pd.DataFrame] = []
        self.total_frames = 0
        
        # Display settings
        self.overlap_mode = True
        self.visible_pendulums = [True] * 5
        self.show_details = False
        self.show_legend = False  # For graph legend
        
        # Graph mode: 'theta', 'pos_upper', 'pos_lower', 'phase_1', 'phase_2', 'trajectory'
        self.graph_mode = 'theta'
        
        # Traces
        self.traces = [[] for _ in range(5)]  
        
        # Animation scaling
        self.scale = config.SCALE  
        
        # UI Elements
        self.buttons = self._create_buttons()
        self.checkboxes = self._create_checkboxes()
        self.slider = self._create_slider()
        self.graph_buttons = self._create_graph_buttons()
        
    def _create_buttons(self) -> List[Dict]:
        button_y = 20
        button_width = 90
        button_height = 35
        start_x = self.WIDTH - 550
        
        return [
            {
                'rect': pygame.Rect(start_x, button_y, button_width, button_height),
                'text': 'Play',
                'action': 'toggle_pause'
            },
            {
                'rect': pygame.Rect(start_x + 100, button_y, button_width, button_height),
                'text': 'Reset',
                'action': 'reset'
            },
            {
                'rect': pygame.Rect(start_x + 200, button_y, button_width, button_height),
                'text': 'Overlap',
                'action': 'toggle_overlap'
            },
            {
                'rect': pygame.Rect(start_x + 300, button_y, button_width, button_height),
                'text': 'Details',
                'action': 'toggle_details'
            }
        ]
    
    def _create_checkboxes(self) -> List[Dict]:
        checkbox_x = 20
        checkbox_y = 20
        checkbox_size = 25
        spacing = 35
        
        checkboxes = []
        for i in range(5):
            checkboxes.append({
                'rect': pygame.Rect(checkbox_x, checkbox_y + i * spacing, checkbox_size, checkbox_size),
                'index': i,
                'color': self.PENDULUM_COLORS[i]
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
    
    def _create_graph_buttons(self) -> List[Dict]:
        button_width = 80
        button_height = 30
        start_y = self.HEIGHT - 150
        start_x = self.ANIMATION_WIDTH + 10
        spacing = 85
        
        modes = [
            ('Theta', 'theta'),
            ('Upper', 'pos_upper'),
            ('Lower', 'pos_lower'),
            ('Phase1', 'phase_1'),
            ('Phase2', 'phase_2'),
            ('XY Path', 'trajectory')
        ]
        
        buttons = []
        for i, (label, mode) in enumerate(modes):
            buttons.append({
                'rect': pygame.Rect(start_x + (i % 2) * spacing, start_y + (i // 2) * 35, button_width, button_height),
                'text': label,
                'mode': mode
            })
        
        
        buttons.append({
            'rect': pygame.Rect(start_x + 170, start_y + 70, 30, 30),
            'text': 'i',
            'mode': 'legend'
        })
        
        return buttons
    
    def add_pendulum(self, G: float, L: List[float], M: List[float], 
                     initial_state: List[float], t_end: float, step_size: float = 0.01):
        
        if len(self.pendulums) >= 5:
            print("Maximum 5 pendulums allowed!")
            return
        
        
        pendulum = DoublePendulum(G, L, M, initial_state)
        solver = GeneralSolver(pendulum.derivative, start_t=0.0, 
                              start_state=initial_state, step_size=step_size, model=pendulum)
        
        print(f"Solving pendulum {len(self.pendulums) + 1}...")
        df = solver.solve(t_end=t_end, method="RK4")
        
        
        self.pendulums.append({
            'G': G,
            'L': L,
            'M': M,
            'initial_state': initial_state,
            'model': pendulum
        })
        self.solvers.append(solver)
        self.dataframes.append(df)
        
        
        if len(df) > self.total_frames:
            self.total_frames = len(df)
        
        print(f"Pendulum {len(self.pendulums)} added successfully!")
    
    def _get_pendulum_position(self, pendulum_idx: int, frame: int) -> Tuple[float, float, float, float]:
        
        if frame >= len(self.dataframes[pendulum_idx]):
            frame = len(self.dataframes[pendulum_idx]) - 1
        
        df = self.dataframes[pendulum_idx]
        x1 = df['x1'].iloc[frame]
        y1 = df['y1'].iloc[frame]
        x2 = df['x2'].iloc[frame]
        y2 = df['y2'].iloc[frame]
        
        return x1, y1, x2, y2
    
    def _world_to_screen(self, x: float, y: float, center_x: int, center_y: int) -> Tuple[int, int]:
        
        screen_x = int(center_x + x * self.scale)
        screen_y = int(center_y - y * self.scale)  
        return screen_x, screen_y
    
    def _draw_pendulum(self, pendulum_idx: int, frame: int, center_x: int, center_y: int):
        
        color = self.PENDULUM_COLORS[pendulum_idx]
        x1, y1, x2, y2 = self._get_pendulum_position(pendulum_idx, frame)
        
        
        pivot = (center_x, center_y)
        pos1 = self._world_to_screen(x1, y1, center_x, center_y)
        pos2 = self._world_to_screen(x2, y2, center_x, center_y)
        
        
        rod_color = tuple(int(c * 0.7) for c in color)
        pygame.draw.line(self.screen, rod_color, pivot, pos1, config.ROD_THICKNESS)
        pygame.draw.line(self.screen, rod_color, pos1, pos2, config.ROD_THICKNESS)
        
        
        M1 = self.pendulums[pendulum_idx]['M'][0]
        M2 = self.pendulums[pendulum_idx]['M'][1]
        
        radius1 = int(config.BOB_BASE_RADIUS + M1 * config.BOB_MASS_SCALE)
        radius2 = int(config.BOB_BASE_RADIUS + M2 * config.BOB_MASS_SCALE)
        
        pygame.draw.circle(self.screen, color, pos1, radius1)
        pygame.draw.circle(self.screen, (255, 255, 255), pos1, radius1, 2)
        
        pygame.draw.circle(self.screen, color, pos2, radius2)
        pygame.draw.circle(self.screen, (255, 255, 255), pos2, radius2, 2)
        
        return pos2  
    
    def _draw_trace(self, pendulum_idx: int, center_x: int, center_y: int):
        
        if len(self.traces[pendulum_idx]) < 2:
            return
        
        color = self.PENDULUM_COLORS[pendulum_idx]
        trace_surface = pygame.Surface((self.ANIMATION_WIDTH, self.HEIGHT), pygame.SRCALPHA)
        
        
        step = max(1, len(self.traces[pendulum_idx]) // config.TRAIL_DRAW_STEP)
        for i in range(0, len(self.traces[pendulum_idx]) - step, step):
            start_pos = self.traces[pendulum_idx][i]
            end_pos = self.traces[pendulum_idx][min(i + step, len(self.traces[pendulum_idx]) - 1)]
            
            alpha = self.COLORS['trace']
            trace_color = (*color, alpha)
            pygame.draw.line(trace_surface, trace_color, start_pos, end_pos, 2)
        
        self.screen.blit(trace_surface, (0, 0))
    
    def _draw_animation_panel(self):
        
        pygame.draw.rect(self.screen, self.COLORS['background'], self.ANIMATION_RECT)
        
        if self.overlap_mode:
            
            center_x = self.ANIMATION_WIDTH // 2
            center_y = self.HEIGHT // 2
            
            
            pygame.draw.line(self.screen, self.COLORS['axis'], 
                           (center_x, 0), (center_x, self.HEIGHT), 2)
            pygame.draw.line(self.screen, self.COLORS['axis'],
                           (0, center_y), (self.ANIMATION_WIDTH, center_y), 2)
            
            
            for r in range(config.GRID_SPACING, 300, config.GRID_SPACING):
                pygame.draw.circle(self.screen, self.COLORS['grid'], (center_x, center_y), r, config.GRID_ALPHA)
            
            
            pygame.draw.circle(self.screen, (255, 255, 255), (center_x, center_y), 5)
            
            
            for i in range(len(self.pendulums)):
                if self.visible_pendulums[i]:
                    self._draw_trace(i, center_x, center_y)
            
            
            for i in range(len(self.pendulums)):
                if self.visible_pendulums[i]:
                    end_pos = self._draw_pendulum(i, self.current_frame, center_x, center_y)
                    
        else:
            
            num_visible = sum(self.visible_pendulums[:len(self.pendulums)])
            if num_visible == 0:
                return
            
            spacing = self.ANIMATION_WIDTH // num_visible
            current_x = spacing // 2
            
            visible_idx = 0
            for i in range(len(self.pendulums)):
                if not self.visible_pendulums[i]:
                    continue
                
                center_x = current_x
                center_y = self.HEIGHT // 2
                
                
                pygame.draw.line(self.screen, self.COLORS['grid'], (center_x, 0), (center_x, self.HEIGHT), 1)
                pygame.draw.line(self.screen, self.COLORS['grid'],(center_x - spacing//2, center_y), (center_x + spacing//2, center_y), 1)
                
                
                pygame.draw.circle(self.screen, self.COLORS['axis'], (center_x, center_y), 4)
                
                
                self._draw_trace(i, center_x, center_y)
                
                
                end_pos = self._draw_pendulum(i, self.current_frame, center_x, center_y)
                
                
                label = self.font_small.render(f"P{i+1}", True, self.PENDULUM_COLORS[i])
                self.screen.blit(label, (center_x - 15, 10))
                
                current_x += spacing
                visible_idx += 1
    
    def _draw_graph_panel(self):
        
        pygame.draw.rect(self.screen, (20, 20, 20), self.GRAPH_RECT)
        
        margin = 30
        graph_x = self.ANIMATION_WIDTH + margin
        graph_y = margin + 40
        graph_width = self.GRAPH_WIDTH - 2 * margin
        graph_height = self.HEIGHT - 2 * margin - 180
        
        
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (graph_x, graph_y + graph_height), 
                        (graph_x + graph_width, graph_y + graph_height), 2)
        pygame.draw.line(self.screen, self.COLORS['axis'],
                        (graph_x, graph_y), 
                        (graph_x, graph_y + graph_height), 2)
        
        
        titles = {
            'theta': 'Angles vs Time',
            'pos_upper': 'Upper Mass Position',
            'pos_lower': 'Lower Mass Position',
            'phase_1': 'Phase: θ1 vs w1',
            'phase_2': 'Phase: θ1 vs w2',
            'trajectory': 'Lower Mass Trajectory (x2 vs y2)'
        }
        
        title = self.font_small.render(titles[self.graph_mode], True, self.COLORS['ui_text'])
        self.screen.blit(title, (graph_x + graph_width // 2 - 80, graph_y - 30))
        
        if len(self.pendulums) == 0 or self.total_frames == 0:
            return
        
        
        if self.graph_mode in ['theta', 'pos_upper', 'pos_lower']:
            self._draw_time_series(graph_x, graph_y, graph_width, graph_height)
        elif self.graph_mode == 'trajectory':
            self._draw_trajectory(graph_x, graph_y, graph_width, graph_height)
        else:
            self._draw_phase_space(graph_x, graph_y, graph_width, graph_height)
        
        
        if self.show_legend:
            self._draw_graph_legend(graph_x, graph_y, graph_width, graph_height)
    
    def _draw_time_series(self, graph_x, graph_y, graph_width, graph_height):

        all_data = []
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            df = self.dataframes[i]
            frame_end = min(self.current_frame + 1, len(df))
            
            if self.graph_mode == 'theta':
                all_data.extend(df['State_0'].iloc[:frame_end].tolist())
                all_data.extend(df['State_2'].iloc[:frame_end].tolist())
            elif self.graph_mode == 'pos_upper':
                all_data.extend(df['x1'].iloc[:frame_end].tolist())
                all_data.extend(df['y1'].iloc[:frame_end].tolist())
            elif self.graph_mode == 'pos_lower':
                all_data.extend(df['x2'].iloc[:frame_end].tolist())
                all_data.extend(df['y2'].iloc[:frame_end].tolist())
        
        if not all_data:
            return
        
        y_min = min(all_data)
        y_max = max(all_data)
        y_range = y_max - y_min if y_max != y_min else 1
        
        time_values = self.dataframes[0]['Time'].iloc[:self.current_frame + 1].tolist()
        x_range = time_values[-1] - time_values[0] if len(time_values) > 1 else 1
        
        
        line_styles = ['-', '--']  # Solid for first variable, dashed for second
        
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            color = self.PENDULUM_COLORS[i]
            df = self.dataframes[i]
            frame_end = min(self.current_frame + 1, len(df))
                 
            if self.graph_mode == 'theta':
                state_cols = ['State_0', 'State_2']  # theta1, theta2
            elif self.graph_mode == 'pos_upper':
                state_cols = ['x1', 'y1']
            else:  
                state_cols = ['x2', 'y2']
            
            for series_idx, col in enumerate(state_cols):
                points = []
                for j in range(frame_end):
                    y_val = df[col].iloc[j]
                    x_val = time_values[j]
                    
                    x_pixel = graph_x + int((x_val - time_values[0]) / x_range * graph_width)
                    y_pixel = graph_y + graph_height - int((y_val - y_min) / y_range * graph_height)
                    
                    points.append((x_pixel, y_pixel))
                
                if len(points) > 1:
                    
                    if series_idx == 0:
                        plot_color = color
                    else:
                        plot_color = tuple(int(c * 0.6) for c in color)
                    
                    
                    if line_styles[series_idx] == '-':
                        pygame.draw.lines(self.screen, plot_color, False, points, 2)
                    else:
                        
                        for k in range(0, len(points) - 1, 4):
                            if k + 1 < len(points):
                                pygame.draw.line(self.screen, plot_color, points[k], points[min(k+2, len(points)-1)], 2)
    
    def _draw_phase_space(self, graph_x, graph_y, graph_width, graph_height):

        state_theta = 0 if self.graph_mode == 'phase_1' else 2
        state_omega = 1 if self.graph_mode == 'phase_1' else 3
        
        all_theta = []
        all_omega = []
        
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            df = self.dataframes[i]
            frame_end = min(self.current_frame + 1, len(df))
            all_theta.extend(df[f'State_{state_theta}'].iloc[:frame_end].tolist())
            all_omega.extend(df[f'State_{state_omega}'].iloc[:frame_end].tolist())
        
        if not all_theta or not all_omega:
            return
        
        theta_min, theta_max = min(all_theta), max(all_theta)
        omega_min, omega_max = min(all_omega), max(all_omega)
        theta_range = theta_max - theta_min if theta_max != theta_min else 1
        omega_range = omega_max - omega_min if omega_max != omega_min else 1
        
        center_x = graph_x + graph_width // 2
        center_y = graph_y + graph_height // 2
        
        pygame.draw.line(self.screen, self.COLORS['grid'],
                        (graph_x, center_y), (graph_x + graph_width, center_y), 1)
        pygame.draw.line(self.screen, self.COLORS['grid'],
                        (center_x, graph_y), (center_x, graph_y + graph_height), 1)
        
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            color = self.PENDULUM_COLORS[i]
            df = self.dataframes[i]
            frame_end = min(self.current_frame + 1, len(df))
            
            points = []
            for j in range(frame_end):
                theta_val = df[f'State_{state_theta}'].iloc[j]
                omega_val = df[f'State_{state_omega}'].iloc[j]
                
                x_pixel = graph_x + int((theta_val - theta_min) / theta_range * graph_width)
                y_pixel = graph_y + graph_height - int((omega_val - omega_min) / omega_range * graph_height)
                
                points.append((x_pixel, y_pixel))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 2)
            
            if points:
                pygame.draw.circle(self.screen, color, points[-1], 5)
    
    def _draw_trajectory(self, graph_x, graph_y, graph_width, graph_height):

        all_x = []
        all_y = []
        
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            df = self.dataframes[i]
            frame_end = min(self.current_frame + 1, len(df))
            all_x.extend(df['x2'].iloc[:frame_end].tolist())
            all_y.extend(df['y2'].iloc[:frame_end].tolist())
        
        if not all_x or not all_y:
            return
        
        x_min, x_max = min(all_x), max(all_x)
        y_min, y_max = min(all_y), max(all_y)
        x_range = x_max - x_min if x_max != x_min else 1
        y_range = y_max - y_min if y_max != y_min else 1
        
        max_range = max(x_range, y_range)
        x_center = (x_min + x_max) / 2
        y_center = (y_min + y_max) / 2
        
        center_x = graph_x + graph_width // 2
        center_y = graph_y + graph_height // 2
        
        pygame.draw.line(self.screen, self.COLORS['grid'],
                        (graph_x, center_y), (graph_x + graph_width, center_y), 1)
        pygame.draw.line(self.screen, self.COLORS['grid'],
                        (center_x, graph_y), (center_x, graph_y + graph_height), 1)
        
        # circles
        for r in [0.25, 0.5, 0.75, 1.0]:
            radius = int(r * min(graph_width, graph_height) * 0.4)
            pygame.draw.circle(self.screen, self.COLORS['grid'], (center_x, center_y), radius, 1)
        
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            color = self.PENDULUM_COLORS[i]
            df = self.dataframes[i]
            frame_end = min(self.current_frame + 1, len(df))
            
            points = []
            for j in range(frame_end):
                x_val = df['x2'].iloc[j]
                y_val = df['y2'].iloc[j]
                
                x_pixel = center_x + int((x_val - x_center) / max_range * min(graph_width, graph_height) * 0.8)
                y_pixel = center_y - int((y_val - y_center) / max_range * min(graph_width, graph_height) * 0.8)
                
                points.append((x_pixel, y_pixel))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, color, False, points, 2)
            
            # current position will be a larger dot
            if points:
                pygame.draw.circle(self.screen, color, points[-1], 6)
                pygame.draw.circle(self.screen, (255, 255, 255), points[-1], 6, 1)
    
    def _draw_graph_legend(self, graph_x, graph_y, graph_width, graph_height):

        legend_width = 220
        legend_x = graph_x + graph_width - legend_width - 10
        legend_y = graph_y + 10
        
        legend_surface = pygame.Surface((legend_width, 200), pygame.SRCALPHA)
        legend_surface.fill((40, 40, 40, 230))
        
        title = self.font_small.render("Legend", True, (255, 255, 255))
        legend_surface.blit(title, (10, 5))
        
        y_offset = 35
        line_height = 25
        
        if self.graph_mode == 'theta':
            var_labels = ['θ1 (solid)', 'θ2 (dashed)']
        elif self.graph_mode == 'pos_upper':
            var_labels = ['x1 (solid)', 'y1 (dashed)']
        elif self.graph_mode == 'pos_lower':
            var_labels = ['x2 (solid)', 'y2 (dashed)']
        elif self.graph_mode == 'phase_1':
            var_labels = ['θ1 vs w1']
        elif self.graph_mode == 'phase_2':
            var_labels = ['θ2 vs w2']
        else:  
            var_labels = ['x2 vs y2 path']
        
        if self.graph_mode in ['theta', 'pos_upper', 'pos_lower', 'phase_1', 'phase_2', 'trajectory']:
            for label in var_labels:
                text = self.font_tiny.render(label, True, (200, 200, 200))
                legend_surface.blit(text, (10, y_offset))
                y_offset += line_height - 5
            
            y_offset += 10

        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            color = self.PENDULUM_COLORS[i]
            
            pygame.draw.rect(legend_surface, color, pygame.Rect(10, y_offset, 20, 15))
            
            label = self.font_tiny.render(f"Pendulum {i+1}", True, color)
            legend_surface.blit(label, (35, y_offset))
            
            y_offset += line_height - 5
        
        self.screen.blit(legend_surface, (legend_x, legend_y))
    
    def _draw_details_panel(self):
        panel_width = 300
        panel_x = self.ANIMATION_WIDTH - panel_width - 10
        panel_y = 80
        panel_height = self.HEIGHT - 100
        
        detail_surface = pygame.Surface((panel_width, panel_height), pygame.SRCALPHA)
        detail_surface.fill((40, 40, 40, 220))
        
        title = self.font_medium.render("Pendulum Details", True, (255, 255, 255))
        detail_surface.blit(title, (10, 10))
        
        y_offset = 50
        line_height = 25
        
        for i in range(len(self.pendulums)):
            if not self.visible_pendulums[i]:
                continue
            
            color = self.PENDULUM_COLORS[i]
            config = self.pendulums[i]
            
            header = self.font_small.render(f"Pendulum {i+1}", True, color)
            detail_surface.blit(header, (10, y_offset))
            y_offset += line_height
            
            details = [
                f"  L1: {config['L'][0]:.2f}m  L2: {config['L'][1]:.2f}m",
                f"  M1: {config['M'][0]:.2f}kg M2: {config['M'][1]:.2f}kg",
                f"  θ1: {config['initial_state'][0]:.2f}rad",
                f"  θ2: {config['initial_state'][2]:.2f}rad",
                f"  ω1: {config['initial_state'][1]:.2f}rad/s",
                f"  ω2: {config['initial_state'][3]:.2f}rad/s"
            ]
            
            for detail in details:
                text = self.font_tiny.render(detail, True, (200, 200, 200))
                detail_surface.blit(text, (10, y_offset))
                y_offset += line_height - 5
            
            y_offset += 10
        
        self.screen.blit(detail_surface, (panel_x, panel_y))
    
    def _draw_ui(self):

        if self.total_frames > 0 and len(self.dataframes) > 0:
            current_time = self.dataframes[0]['Time'].iloc[min(self.current_frame, len(self.dataframes[0])-1)]
            time_text = self.font_large.render(f"t = {current_time:.2f}s", True, self.COLORS['ui_text'])
            self.screen.blit(time_text, (self.WIDTH // 2 - 100, 20))
        
        # Main buttons
        for button in self.buttons:
            if button['action'] == 'toggle_pause':
                button['text'] = 'Pause' if not self.paused else 'Play'
                color = self.COLORS['ui_active'] if not self.paused else self.COLORS['ui_bg']
            elif button['action'] == 'toggle_overlap':
                button['text'] = 'Overlap' if not self.overlap_mode else 'Side-by-Side'
                color = self.COLORS['ui_active'] if self.overlap_mode else self.COLORS['ui_bg']
            elif button['action'] == 'toggle_details':
                color = self.COLORS['ui_active'] if self.show_details else self.COLORS['ui_bg']
            else:
                color = self.COLORS['ui_bg']
            
            pygame.draw.rect(self.screen, color, button['rect'], border_radius=5)
            pygame.draw.rect(self.screen, self.COLORS['ui_text'], button['rect'], 2, border_radius=5)
            
            text = self.font_small.render(button['text'], True, self.COLORS['ui_text'])
            text_rect = text.get_rect(center=button['rect'].center)
            self.screen.blit(text, text_rect)
        
        # Checkboxes
        for checkbox in self.checkboxes:
            idx = checkbox['index']
            if idx >= len(self.pendulums):
                continue
            
            pygame.draw.rect(self.screen, checkbox['color'], checkbox['rect'], 
                           0 if self.visible_pendulums[idx] else 2, border_radius=3)
            
            label = self.font_small.render(f"P{idx+1}", True, checkbox['color'])
            self.screen.blit(label, (checkbox['rect'].x + 35, checkbox['rect'].y))
        
        # Graph mode buttons
        for button in self.graph_buttons:
            if button['mode'] == 'legend':
                # Special styling for legend button
                color = self.COLORS['ui_active'] if self.show_legend else self.COLORS['ui_bg']
                pygame.draw.circle(self.screen, color, button['rect'].center, 15)
                pygame.draw.circle(self.screen, self.COLORS['ui_text'], button['rect'].center, 15, 2)
                
                text = self.font_medium.render(button['text'], True, self.COLORS['ui_text'])
                text_rect = text.get_rect(center=button['rect'].center)
                self.screen.blit(text, text_rect)
            else:
                color = self.COLORS['ui_active'] if button['mode'] == self.graph_mode else self.COLORS['ui_bg']
                pygame.draw.rect(self.screen, color, button['rect'], border_radius=3)
                pygame.draw.rect(self.screen, self.COLORS['ui_text'], button['rect'], 1, border_radius=3)
                
                text = self.font_tiny.render(button['text'], True, self.COLORS['ui_text'])
                text_rect = text.get_rect(center=button['rect'].center)
                self.screen.blit(text, text_rect)
        
        # Speed slider
        slider = self.slider
        pygame.draw.rect(self.screen, self.COLORS['ui_bg'], slider['rect'], border_radius=5)
        pygame.draw.rect(self.screen, self.COLORS['ui_text'], slider['rect'], 2, border_radius=5)
        
        handle_rect = pygame.Rect(slider['handle_x'] - 5, slider['rect'].y - 5, 10, 30)
        pygame.draw.rect(self.screen, self.COLORS['ui_active'], handle_rect, border_radius=5)
        
        speed_text = self.font_small.render(f"Speed: {self.speed:.1f}x", True, self.COLORS['ui_text'])
        self.screen.blit(speed_text, (slider['rect'].x, slider['rect'].y - 30))
        
        # Details panel 
        if self.show_details:
            self._draw_details_panel()
    
    def _handle_events(self):

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouse_pos = event.pos
                
                # Check main buttons
                for button in self.buttons:
                    if button['rect'].collidepoint(mouse_pos):
                        if button['action'] == 'toggle_pause':
                            self.paused = not self.paused
                        elif button['action'] == 'reset':
                            self.current_frame = 0
                            for i in range(5):
                                self.traces[i] = []
                        elif button['action'] == 'toggle_overlap':
                            self.overlap_mode = not self.overlap_mode
                        elif button['action'] == 'toggle_details':
                            self.show_details = not self.show_details
                
                # Check checkboxes
                for checkbox in self.checkboxes:
                    if checkbox['rect'].collidepoint(mouse_pos):
                        idx = checkbox['index']
                        if idx < len(self.pendulums):
                            self.visible_pendulums[idx] = not self.visible_pendulums[idx]
                
                # Check graph buttons
                for button in self.graph_buttons:
                    if button['rect'].collidepoint(mouse_pos):
                        if button['mode'] == 'legend':
                            self.show_legend = not self.show_legend
                        else:
                            self.graph_mode = button['mode']
                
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

        if not self.paused and self.total_frames > 0:

            frame_skip = max(1, int(self.speed))
            self.current_frame += frame_skip
            
            if self.current_frame >= self.total_frames:
                self.current_frame = 0
                for i in range(5):
                    self.traces[i] = []
            
            # Update traces (sample every few frames for performance)
            if self.current_frame % max(1, frame_skip) == 0:
                for i in range(len(self.pendulums)):
                    if not self.visible_pendulums[i]:
                        continue
                    
                    x2, y2, _, _ = self._get_pendulum_position(i, self.current_frame)

                    if self.overlap_mode:
                        center_x = self.ANIMATION_WIDTH // 2
                        center_y = self.HEIGHT // 2
                    else:
                        num_visible = sum(self.visible_pendulums[:len(self.pendulums)])
                        if num_visible == 0:
                            continue
                        spacing = self.ANIMATION_WIDTH // num_visible

                        visible_count = 0
                        for j in range(i + 1):
                            if self.visible_pendulums[j]:
                                visible_count += 1
                        
                        center_x = spacing // 2 + (visible_count - 1) * spacing
                        center_y = self.HEIGHT // 2
                    
                    _, _, pos_x, pos_y = self._get_pendulum_position(i, self.current_frame)
                    screen_pos = self._world_to_screen(pos_x, pos_y, center_x, center_y)
                    self.traces[i].append(screen_pos)
                    
                    # Limit trace length
                    if len(self.traces[i]) > config.MAX_TRACE_LENGTH:
                        self.traces[i].pop(0)
    
    def run(self):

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


if __name__ == "__main__":
    import numpy as np
    
    viz = DoublePendulumVisualizer(width=1500, height=800)
    
    base_angle = np.pi / 2
    chaos = [0.0, 0.1, 0.2]  # CHAOS!!!!!!
    
    for i, j in enumerate(chaos):
        viz.add_pendulum(
            G=9.81,
            L=[1.0, 1.0],
            M=[1.0, 1.0],
            initial_state=[base_angle + j, 0.0, base_angle, 0.0],
            t_end=300.0,
            step_size=0.01
        )
    
    viz.run()