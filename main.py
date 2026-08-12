import sys
import math
import threading
import queue
from collections import deque

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
import pygame
import pygame.surfarray
from PIL import Image

GRID_W = 90
GRID_H = 60
CELL = 10
PANEL_W = 320
SCREEN_W = GRID_W * CELL + PANEL_W
SCREEN_H = GRID_H * CELL
FPS = 30

AI_INTERVAL_FRAMES = 150
RELAX_ITERS_INIT = 400
RELAX_ITERS_PER_FRAME = 6
DENSITY_CAP = 6.0
SOURCE_RATE = 0.35
SINK_RATE = 0.9
DT = 1.0
TEMP_WALL_LIFETIME = 450
BOTTLENECK_SCORE_THRESHOLD = 0.55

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


def colormap(norm_array):
    stops = np.array([0.0, 0.35, 0.7, 1.0])
    colors = np.array(
        [[6, 8, 45], [0, 190, 225], [210, 0, 190], [255, 40, 40]],
        dtype=np.float64,
    )
    r = np.interp(norm_array, stops, colors[:, 0])
    g = np.interp(norm_array, stops, colors[:, 1])
    b = np.interp(norm_array, stops, colors[:, 2])
    return np.stack([r, g, b], axis=-1)


class FluidField:
    def __init__(self, grid_w, grid_h):
        self.w = grid_w
        self.h = grid_h
        self.wall = np.zeros((grid_h, grid_w), dtype=bool)
        self.gate = np.zeros((grid_h, grid_w), dtype=bool)
        self.exit = np.zeros((grid_h, grid_w), dtype=bool)
        self.phi = np.zeros((grid_h, grid_w), dtype=np.float64)
        self.vx = np.zeros((grid_h, grid_w), dtype=np.float64)
        self.vy = np.zeros((grid_h, grid_w), dtype=np.float64)
        self.density = np.zeros((grid_h, grid_w), dtype=np.float64)
        self._build_border()
        self._configure_gates_exits()
        self._build_structural_walls()
        self.relax(RELAX_ITERS_INIT)
        self.update_velocity()

    def _build_border(self):
        self.wall[0, :] = True
        self.wall[-1, :] = True
        self.wall[:, 0] = True
        self.wall[:, -1] = True

    def _configure_gates_exits(self):
        h, w = self.h, self.w
        for r in range(6, 16):
            self.gate[r, 1] = True
        for r in range(h - 16, h - 6):
            self.gate[r, 1] = True
        for r in range(6, 16):
            self.exit[r, w - 2] = True
        for r in range(h - 16, h - 6):
            self.exit[r, w - 2] = True

    def _build_structural_walls(self):
        h, w = self.h, self.w
        col1 = w // 3
        col2 = (2 * w) // 3
        gap1_start, gap1_end = 8, 20
        gap2_start, gap2_end = h - 20, h - 8
        for r in range(1, h - 1):
            if not (gap1_start <= r <= gap1_end):
                self.wall[r, col1] = True
            if not (gap2_start <= r <= gap2_end):
                self.wall[r, col2] = True

    def set_wall(self, r, c, value):
        if r <= 0 or r >= self.h - 1 or c <= 0 or c >= self.w - 1:
            return False
        if self.gate[r, c] or self.exit[r, c]:
            return False
        if self.wall[r, c] == value:
            return False
        self.wall[r, c] = value
        return True

    def _relax_step(self):
        phi = self.phi
        wall = self.wall
        north = np.where(np.roll(wall, 1, axis=0), phi, np.roll(phi, 1, axis=0))
        south = np.where(np.roll(wall, -1, axis=0), phi, np.roll(phi, -1, axis=0))
        east = np.where(np.roll(wall, -1, axis=1), phi, np.roll(phi, -1, axis=1))
        west = np.where(np.roll(wall, 1, axis=1), phi, np.roll(phi, 1, axis=1))
        new_phi = (north + south + east + west) * 0.25
        new_phi[self.gate] = 1.0
        new_phi[self.exit] = 0.0
        self.phi = new_phi

    def relax(self, iterations):
        for _ in range(iterations):
            self._relax_step()

    def update_velocity(self):
        gy, gx = np.gradient(self.phi)
        vx = -gx
        vy = -gy
        vx[self.wall] = 0.0
        vy[self.wall] = 0.0
        speed = np.sqrt(vx * vx + vy * vy)
        peak = np.max(speed)
        if peak < 1e-6:
            peak = 1.0
        scale = 1.4 / peak
        self.vx = vx * scale
        self.vy = vy * scale

    def _advect(self):
        h, w = self.h, self.w
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)
        back_x = np.clip(xs - self.vx * DT, 0.0, w - 1.001)
        back_y = np.clip(ys - self.vy * DT, 0.0, h - 1.001)
        self.density = map_coordinates(
            self.density, [back_y, back_x], order=1, mode="nearest"
        )

    def _apply_sources_sinks(self):
        self.density[self.gate] += SOURCE_RATE
        self.density[self.exit] *= (1.0 - SINK_RATE)

    def step(self):
        self.relax(RELAX_ITERS_PER_FRAME)
        self.update_velocity()
        self._advect()
        self._apply_sources_sinks()
        self.density = gaussian_filter(self.density, sigma=0.5)
        self.density[self.wall] = 0.0
        np.clip(self.density, 0.0, DENSITY_CAP, out=self.density)

    def metrics(self):
        total = float(np.sum(self.density))
        fluid_mask = ~self.wall
        speed = np.sqrt(self.vx * self.vx + self.vy * self.vy)
        if np.any(fluid_mask):
            avg_flow = float(np.mean(speed[fluid_mask]))
        else:
            avg_flow = 0.0
        return total, avg_flow

    def hottest_cell(self):
        blocked = self.wall | self.gate | self.exit
        masked = np.where(blocked, -1.0, self.density)
        idx = int(np.argmax(masked))
        r, c = np.unravel_index(idx, masked.shape)
        return int(r), int(c), float(masked[r, c])


class AIManager:
    def __init__(self):
        self.status = "INITIALIZING"
        self.score = 0.0
        self.ready = False
        self.busy = False
        self.lock = threading.Lock()
        self.action_queue = queue.Queue()
        self.classifier = None
        self.candidate_labels = [
            "an aerial heatmap showing safe, evenly distributed crowd flow",
            "an aerial heatmap showing a dangerous, critical crowd bottleneck",
        ]
        self.label_map = {
            self.candidate_labels[0]: "Safe Flow",
            self.candidate_labels[1]: "Critical Bottleneck",
        }
        threading.Thread(target=self._load_model, daemon=True).start()

    def _load_model(self):
        try:
            from transformers import pipeline
            clf = pipeline(
                "zero-shot-image-classification",
                model="openai/clip-vit-base-patch32",
                device=-1,
            )
            self.classifier = clf
            with self.lock:
                self.ready = True
                self.status = "Safe Flow"
        except Exception:
            with self.lock:
                self.ready = False
                self.status = "AI OFFLINE"

    def get_status(self):
        with self.lock:
            return self.status, self.score, self.ready, self.busy

    def submit(self, density_snapshot, frame_index):
        with self.lock:
            if not self.ready or self.busy:
                return
            self.busy = True
        threading.Thread(
            target=self._run_inference,
            args=(density_snapshot, frame_index),
            daemon=True,
        ).start()

    def _build_image(self, density_snapshot):
        normalized = np.clip(density_snapshot / DENSITY_CAP, 0.0, 1.0)
        rgb = colormap(normalized).astype(np.uint8)
        image = Image.fromarray(rgb, "RGB")
        return image.resize((160, 120), Image.NEAREST)

    def _run_inference(self, density_snapshot, frame_index):
        try:
            image = self._build_image(density_snapshot)
            result = self.classifier(image, candidate_labels=self.candidate_labels)
            top = result[0]
            label = self.label_map.get(top["label"], top["label"])
            score = float(top["score"])
            with self.lock:
                self.status = label
                self.score = score
            if label == "Critical Bottleneck" and score > BOTTLENECK_SCORE_THRESHOLD:
                self.action_queue.put(("bottleneck_alert", frame_index))
        except Exception:
            with self.lock:
                self.status = "AI ERROR"
        finally:
            with self.lock:
                self.busy = False


class CrowdFlowApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("CROWD FLOW OPTIMISER // TELEMETRY")
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.SysFont("consolas", 14)
        self.font_med = pygame.font.SysFont("consolas", 18, bold=True)
        self.font_tiny = pygame.font.SysFont("consolas", 12)
        self.field = FluidField(GRID_W, GRID_H)
        self.ai = AIManager()
        self.frame = 0
        self.running = True
        self.mouse_mode = None
        self.history = deque(maxlen=160)
        self.temp_walls = []
        self.surface_small = pygame.Surface((GRID_W, GRID_H))

    def run(self):
        try:
            while self.running:
                self.handle_events()
                self.update()
                self.render()
                pygame.display.flip()
                self.clock.tick(FPS)
        finally:
            pygame.quit()

    def screen_to_cell(self, pos):
        x, y = pos
        if x < 0 or x >= GRID_W * CELL or y < 0 or y >= GRID_H * CELL:
            return None
        c = x // CELL
        r = y // CELL
        return int(r), int(c)

    def apply_wall_at(self, pos, value):
        cell = self.screen_to_cell(pos)
        if cell is None:
            return
        r, c = cell
        self.field.set_wall(r, c, value)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.running = False
                elif event.key == pygame.K_SPACE:
                    self.reset()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if event.button == 1:
                    self.mouse_mode = "add"
                    self.apply_wall_at(event.pos, True)
                elif event.button == 3:
                    self.mouse_mode = "remove"
                    self.apply_wall_at(event.pos, False)
            elif event.type == pygame.MOUSEBUTTONUP:
                if event.button in (1, 3):
                    self.mouse_mode = None
            elif event.type == pygame.MOUSEMOTION:
                if self.mouse_mode == "add":
                    self.apply_wall_at(event.pos, True)
                elif self.mouse_mode == "remove":
                    self.apply_wall_at(event.pos, False)

    def reset(self):
        self.field = FluidField(GRID_W, GRID_H)
        self.temp_walls = []
        self.history.clear()
        self.frame = 0

    def _process_ai_actions(self):
        while True:
            try:
                action, payload = self.ai.action_queue.get_nowait()
            except queue.Empty:
                break
            if action == "bottleneck_alert":
                self._place_reroute_barrier()

    def _place_reroute_barrier(self):
        r, c, value = self.field.hottest_cell()
        if value <= 0:
            return
        vx = self.field.vx[r, c]
        vy = self.field.vy[r, c]
        norm = math.hypot(vx, vy)
        if norm < 1e-4:
            px, py = 1.0, 0.0
        else:
            px, py = -vy / norm, vx / norm
        placed = []
        for step in (-2, -1, 1, 2):
            nr = int(round(r + px * step))
            nc = int(round(c + py * step))
            if self.field.set_wall(nr, nc, True):
                placed.append((nr, nc))
        expiry = self.frame + TEMP_WALL_LIFETIME
        for cell in placed:
            self.temp_walls.append((cell[0], cell[1], expiry))

    def _expire_temp_walls(self):
        remaining = []
        for r, c, expiry in self.temp_walls:
            if self.frame >= expiry:
                self.field.set_wall(r, c, False)
            else:
                remaining.append((r, c, expiry))
        self.temp_walls = remaining

    def update(self):
        self.frame += 1
        self.field.step()
        total, avg_flow = self.field.metrics()
        self.history.append(total)
        self._process_ai_actions()
        self._expire_temp_walls()
        if self.frame % AI_INTERVAL_FRAMES == 0:
            snapshot = self.field.density.copy()
            self.ai.submit(snapshot, self.frame)
        self.last_total = total
        self.last_avg_flow = avg_flow

    def render_field(self):
        norm = np.clip(self.field.density / DENSITY_CAP, 0.0, 1.0)
        rgb = colormap(norm)
        rgb[self.field.wall] = (70, 75, 92)
        rgb[self.field.gate] = (40, 255, 140)
        rgb[self.field.exit] = (255, 195, 40)
        for r, c, _ in self.temp_walls:
            rgb[r, c] = (255, 130, 20)
        rgb = rgb.astype(np.uint8)
        pygame.surfarray.blit_array(self.surface_small, rgb.swapaxes(0, 1))
        scaled = pygame.transform.scale(
            self.surface_small, (GRID_W * CELL, GRID_H * CELL)
        )
        self.screen.blit(scaled, (0, 0))

    def render_grid_overlay(self):
        step = CELL * 10
        for x in range(0, GRID_W * CELL + 1, step):
            pygame.draw.line(self.screen, COLOR_GRIDLINE, (x, 0), (x, GRID_H * CELL), 1)
        for y in range(0, GRID_H * CELL + 1, step):
            pygame.draw.line(self.screen, COLOR_GRIDLINE, (0, y), (GRID_W * CELL, y), 1)
        pygame.draw.rect(
            self.screen, COLOR_PANEL_BORDER, (0, 0, GRID_W * CELL, GRID_H * CELL), 1
        )

    def status_color(self, status):
        if status == "Safe Flow":
            return COLOR_SAFE
        if status == "Critical Bottleneck":
            return COLOR_CRITICAL
        if status in ("AI OFFLINE", "AI ERROR"):
            return COLOR_WARN
        return COLOR_WARN

    def draw_text(self, text, pos, font, color):
        img = font.render(text, True, color)
        self.screen.blit(img, pos)

    def render_sparkline(self, rect):
        x, y, w, h = rect
        pygame.draw.rect(self.screen, (10, 16, 26), rect)
        pygame.draw.rect(self.screen, COLOR_TEXT_DIM, rect, 1)
        values = list(self.history)
        if len(values) < 2:
            return
        peak = max(values)
        if peak < 1e-6:
            peak = 1.0
        points = []
        n = len(values)
        for i, v in enumerate(values):
            px = x + int(i * (w / (n - 1)))
            py = y + h - int((v / peak) * (h - 4)) - 2
            points.append((px, py))
        pygame.draw.lines(self.screen, COLOR_ACCENT, False, points, 2)

    def render_panel(self):
        panel_rect = (GRID_W * CELL, 0, PANEL_W, SCREEN_H)
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, panel_rect)
        pygame.draw.line(
            self.screen,
            COLOR_PANEL_BORDER,
            (GRID_W * CELL, 0),
            (GRID_W * CELL, SCREEN_H),
            2,
        )
        px = GRID_W * CELL + 18
        y = 18
        self.draw_text("CROWD FLOW OPTIMISER", (px, y), self.font_med, COLOR_ACCENT)
        y += 24
        self.draw_text("TELEMETRY // FLUID GRID SIM", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 28
        pygame.draw.line(self.screen, COLOR_GRIDLINE, (px, y), (px + PANEL_W - 36, y), 1)
        y += 16

        total = getattr(self, "last_total", 0.0)
        avg_flow = getattr(self, "last_avg_flow", 0.0)
        self.draw_text(f"TOTAL DENSITY   : {total:9.2f}", (px, y), self.font_small, COLOR_TEXT)
        y += 20
        self.draw_text(f"AVG FLOW RATE   : {avg_flow:9.3f}", (px, y), self.font_small, COLOR_TEXT)
        y += 20
        wall_count = int(np.sum(self.field.wall))
        self.draw_text(f"ACTIVE WALLS    : {wall_count:9d}", (px, y), self.font_small, COLOR_TEXT)
        y += 20
        self.draw_text(f"FRAME           : {self.frame:9d}", (px, y), self.font_small, COLOR_TEXT)
        y += 28

        pygame.draw.line(self.screen, COLOR_GRIDLINE, (px, y), (px + PANEL_W - 36, y), 1)
        y += 16

        status, score, ready, busy = self.ai.get_status()
        color = self.status_color(status)
        pygame.draw.rect(self.screen, color, (px, y + 4, 10, 10))
        busy_marker = " ..." if busy else ""
        self.draw_text(
            f"AI STATUS: {status}{busy_marker}", (px + 18, y), self.font_small, color
        )
        y += 20
        if ready:
            self.draw_text(f"CONFIDENCE      : {score * 100:6.1f}%", (px, y), self.font_small, COLOR_TEXT)
        else:
            self.draw_text("MODEL           : LOADING", (px, y), self.font_small, COLOR_TEXT_DIM)
        y += 20
        next_scan = AI_INTERVAL_FRAMES - (self.frame % AI_INTERVAL_FRAMES)
        self.draw_text(f"NEXT AI SCAN    : {next_scan:9d}", (px, y), self.font_small, COLOR_TEXT_DIM)
        y += 30

        pygame.draw.line(self.screen, COLOR_GRIDLINE, (px, y), (px + PANEL_W - 36, y), 1)
        y += 12
        self.draw_text("DENSITY HISTORY", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 16
        self.render_sparkline((px, y, PANEL_W - 36, 70))
        y += 90

        pygame.draw.line(self.screen, COLOR_GRIDLINE, (px, y), (px + PANEL_W - 36, y), 1)
        y += 16
        self.draw_text("LMB DRAG   ADD WALL", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 16
        self.draw_text("RMB DRAG   REMOVE WALL", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 16
        self.draw_text("SPACE      RESET SIM", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 16
        self.draw_text("ESC        QUIT", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 24
        self.draw_text("GREEN = GATE   AMBER = EXIT", (px, y), self.font_tiny, COLOR_TEXT_DIM)
        y += 16
        self.draw_text("ORANGE = AI REROUTE BARRIER", (px, y), self.font_tiny, COLOR_TEXT_DIM)

    def render(self):
        self.screen.fill(COLOR_BG)
        self.render_field()
        self.render_grid_overlay()
        self.render_panel()


if __name__ == "__main__":
    app = CrowdFlowApp()
    app.run()
    sys.exit(0)
