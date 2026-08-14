# settings.py
# dumped all the constants here cuz main was getting thicc

GRID_W = 90
GRID_H = 60
CELL = 10
PANEL_W = 320
SCREEN_W = GRID_W * CELL + PANEL_W
SCREEN_H = GRID_H * CELL
FPS = 30

AI_INTERVAL_FRAMES = 150 # model takes too long if this is lower
RELAX_ITERS_INIT = 400
RELAX_ITERS_PER_FRAME = 6
DENSITY_CAP = 6.0
SOURCE_RATE = 0.35
SINK_RATE = 0.9
DT = 1.0
TEMP_WALL_LIFETIME = 450
BOTTLENECK_SCORE_THRESHOLD = 0.55 # magic number do not touch

# ui colors (might change later idk)
COLOR_BG = (4, 6, 14)
COLOR_PANEL_BG = (6, 9, 18)
COLOR_PANEL_BORDER = (0, 200, 220)
COLOR_TEXT = (150, 230, 235)
COLOR_TEXT_DIM = (70, 110, 120)
COLOR_ACCENT = (0, 230, 255)
COLOR_GRIDLINE = (20, 60, 70)
COLOR_SAFE = (60, 255, 140)
COLOR_CRITICAL = (255, 60, 90)
COLOR_WARN = (255, 190, 40)
