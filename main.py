
import sys
import math
import queue
from collections import deque
import numpy as np
import pygame
import pygame.surfarray

from settings import *
from physics_stuff import FluidField, colormap
from ai_brain import AIManager

class CrowdFlowApp:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((SCREEN_W, SCREEN_H))
        pygame.display.set_caption("CROWD FLOW OPTIMISER // pls work")
        self.clock = pygame.time.Clock()
        
        # fonts (consolas is best fight me)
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
                if event.button == 1: # left click
                    self.mouse_mode = "add"
                    self.apply_wall_at(event.pos, True)
                elif event.button == 3: # right click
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
        # nuke everything
        self.field = FluidField(GRID_W, GRID_H)
        self.temp_walls = []
        self.history.clear()
        self.frame = 0

    def _process_ai_actions(self):
        # check AI 
        while True:
            try:
                action, payload = self.ai.action_queue.get_nowait()
            except queue.Empty:
                break
            if action == "bottleneck_alert":
                self._place_reroute_barrier()

    def _place_reroute_barrier(self):
        # get highest density spot and drop walls to split the crowd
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
        # block perpendicular to flow
        for step in (-2, -1, 1, 2):
            nr = int(round(r + px * step))
            nc = int(round(c + py * step))
            if self.field.set_wall(nr, nc, True):
                placed.append((nr, nc))
        

        expiry = self.frame + TEMP_WALL_LIFETIME
        for cell in placed:
            self.temp_walls.append((cell[0], cell[1], expiry))



    def _expire_temp_walls(self):
        # cleanup old barriers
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
        # send to AI periodically
        if self.frame % AI_INTERVAL_FRAMES == 0:
            snapshot = self.field.density.copy()
            self.ai.submit(snapshot, self.frame)
        self.last_total = total
        self.last_avg_flow = avg_flow


    def render_field(self):
        norm = np.clip(self.field.density / DENSITY_CAP, 0.0, 1.0)
        rgb = colormap(norm)
        # paint obstacles over the fluid
        rgb[self.field.wall] = (70, 75, 92)
        rgb[self.field.gate] = (40, 255, 140)
        rgb[self.field.exit] = (255, 195, 40)
        for r, c, _ in self.temp_walls:
            rgb[r, c] = (255, 130, 20)
        rgb = rgb.astype(np.uint8)
        pygame.surfarray.blit_array(self.surface_small, rgb.swapaxes(0, 1))
        scaled = pygame.transform.scale(self.surface_small, (GRID_W * CELL, GRID_H * CELL))
        self.screen.blit(scaled, (0, 0))

    def render_grid_overlay(self):
        step = CELL * 10
        for x in range(0, GRID_W * CELL + 1, step):
            pygame.draw.line(self.screen, COLOR_GRIDLINE, (x, 0), (x, GRID_H * CELL), 1)
        for y in range(0, GRID_H * CELL + 1, step):
            pygame.draw.line(self.screen, COLOR_GRIDLINE, (0, y), (GRID_W * CELL, y), 1)
        pygame.draw.rect(self.screen, COLOR_PANEL_BORDER, (0, 0, GRID_W * CELL, GRID_H * CELL), 1 )

    def status_color(self, status):
        if status == "Safe Flow": return COLOR_SAFE
        if status == "Critical Bottleneck": return COLOR_CRITICAL
        if status in ("AI OFFLINE", "AI ERROR"): return COLOR_WARN
        return COLOR_WARN

    def draw_text(self, text, pos, font, color):
        img = font.render(text, True, color)
        self.screen.blit(img, pos)


    def render_sparkline(self, rect):
        # the little graph on the side
        x, y, w, h = rect
        pygame.draw.rect(self.screen, (10, 16, 26), rect)
        pygame.draw.rect(self.screen, COLOR_TEXT_DIM, rect, 1)
        values = list(self.history)
        if len(values) < 2: return
        peak = max(values)
        if peak < 1e-6: peak = 1.0
        points = []
        n = len(values)
        for i, v in enumerate(values):
            px = x + int(i * (w / (n - 1)))
            py = y + h - int((v / peak) * (h - 4)) - 2
            points.append((px, py))
        pygame.draw.lines(self.screen, COLOR_ACCENT, False, points, 2)



    def render_panel(self):
        # huge ugly block of text rendering UI code
        panel_rect = (GRID_W * CELL, 0, PANEL_W, SCREEN_H)
        pygame.draw.rect(self.screen, COLOR_PANEL_BG, panel_rect)
        pygame.draw.line(
            self.screen, COLOR_PANEL_BORDER,
            (GRID_W * CELL, 0), (GRID_W * CELL, SCREEN_H), 2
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
        self.draw_text(f"AI STATUS: {status}{busy_marker}", (px + 18, y), self.font_small, color)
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
