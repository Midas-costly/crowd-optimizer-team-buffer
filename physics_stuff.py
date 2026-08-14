# physics_stuff.py
# all the weird fluid dynamics math goes here. kinda glued together with hope.

import numpy as np
from scipy.ndimage import map_coordinates, gaussian_filter
from settings import * # lazy import all

def colormap(norm_array):
    # coloring the heatmap. stole the rgb values from some dashboard i saw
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
        # arrays for everything. memory goes brrrr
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
        # walls around the edge so people dont fall into the void
        self.wall[0, :] = True
        self.wall[-1, :] = True
        self.wall[:, 0] = True
        self.wall[:, -1] = True

    def _configure_gates_exits(self):
        h, w = self.h, self.w
        # hardcoding these bc im too lazy to make a level editor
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
        # laplace equation something something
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
        # tbh still barely understand how map_coordinates works but it pushes the fluid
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
        # finds the worst bottleneck
        blocked = self.wall | self.gate | self.exit
        masked = np.where(blocked, -1.0, self.density)
        idx = int(np.argmax(masked))
        r, c = np.unravel_index(idx, masked.shape)
        return int(r), int(c), float(masked[r, c])
