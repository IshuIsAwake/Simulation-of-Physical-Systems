# Configuration file for Double Pendulum Visualizer

MAX_TRACE_LENGTH = 500  # Maximum number of points in trace trail
TRACE_ALPHA = 30  # Transparency of traces 
TRACE_SAMPLE_RATE = 1  # Add trace point every N frames 

SCALE = 150  # Pixels per meter 
DEFAULT_FPS = 60  # Target frames per second
DEFAULT_SPEED = 1.0  # Default animation speed multiplier

ROD_THICKNESS = 3  # Thickness of pendulum rods in pixels
BOB_BASE_RADIUS = 8  # Base radius of bobs in pixels
BOB_MASS_SCALE = 2  # Additional radius per unit mass

GRID_SPACING = 50  # Spacing between grid circles (pixels) in overlap mode
GRID_ALPHA = 1  # Grid line thickness

BUTTON_WIDTH = 90
BUTTON_HEIGHT = 35
CHECKBOX_SIZE = 25

PENDULUM_COLORS = [
    (255, 0, 0),      # Red
    (0, 100, 255),    # Blue
    (0, 255, 0),      # Green
    (255, 255, 0),    # Yellow
    (255, 255, 255)   # White
]

BACKGROUND_COLOR = (0, 0, 0)  # Black
UI_BACKGROUND = (40, 40, 40)
UI_TEXT = (200, 200, 200)
UI_ACTIVE = (100, 200, 100)
GRID_COLOR = (50, 50, 50)
AXIS_COLOR = (100, 100, 100)

DEFAULT_STEP_SIZE = 0.01  # Time step for RK4 solver
DEFAULT_T_END = 30.0  # Default simulation duration in seconds

TRAIL_DRAW_STEP = 100  # Draw every Nth point in trail 
GRAPH_UPDATE_INTERVAL = 1  # Update graphs every N frames 