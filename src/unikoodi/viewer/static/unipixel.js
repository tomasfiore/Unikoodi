// Unipixels for the viewer's pages: a screen of square cells, each a colour and an opacity, drawn
// like an LED panel (the arcade's unipixel screen, examples/unitpixel.py, with the same palette:
// a 6-level colour cube and 24 greys, each at 8 opacities).
//
// A page draws through a pen. The plain pen draws on the canvas as before; the unipixel pen draws
// the same shapes straight onto a grid about 200 cells across (edges rounded to whole cells, so
// they stay crisp), and `end` paints that grid: every cell's colour snapped to the palette, laid
// over the last frame at its opacity (what moves leaves a short glow), with a dark grille between
// the cells. Coordinates stay the canvas's own, so picking a cell under the mouse is unchanged.
'use strict';
const Unipixel = (() => {
  const LEVEL = 51, OPACITIES = 8, GREYS = 24, ACROSS = 200, GLOW = 0.3;
  const BACKGROUND = [9, 12, 22];
  const PALETTE = [];
  for (let r = 0; r < 6; r++) for (let g = 0; g < 6; g++) for (let b = 0; b < 6; b++) PALETTE.push([r * LEVEL, g * LEVEL, b * LEVEL]);
  for (let k = 0; k < GREYS; k++) PALETTE.push([8 + 10 * k, 8 + 10 * k, 8 + 10 * k]);
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5].map(v => ((v + 0.5) / 16 - 0.5) * 0.9);
  const KEY = 'unipixels';

  // A colour as its palette entry: the cube, or the grey ramp for colours with little colour in
  // them; ordered-dithered if `d` (the Bayer offset) is given.
  function quantise(r, g, b, d = 0) {
    const max = Math.max(r, g, b), min = Math.min(r, g, b);
    if (max - min < 22) {
      const k = Math.round(((r + g + b) / 3 - 8) * 0.1 + d);
      return 216 + Math.max(0, Math.min(GREYS - 1, k));
    }
    const q = v => Math.max(0, Math.min(5, Math.round(v / LEVEL + d)));
    return q(r) * 36 + q(g) * 6 + q(b);
  }

  // The plain pen: the canvas as it always was.
  function plain(ctx) {
    return {
      dark: false, ctx,
      rect(x, y, w, h, fill) { ctx.fillStyle = fill; ctx.fillRect(x, y, w, h); },
      frame(x, y, w, h, stroke, width) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.strokeRect(x, y, w, h); },
      lines(segments, stroke, width) {
        ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.beginPath();
        for (const [x0, y0, x1, y1] of segments) { ctx.moveTo(x0, y0); ctx.lineTo(x1, y1); }
        ctx.stroke();
      },
      end() {},
    };
  }

  class Screen {
    constructor(canvas) {
      this.canvas = canvas;
      this.grid = document.createElement('canvas');
      this.prev = null;
    }

    // A pen onto the grid for one frame of `canvas` (already sized to its pixels).
    begin() {
      const cv = this.canvas, W = cv.width, H = cv.height;
      const p = Math.max(3, Math.floor(W / ACROSS));
      const cols = Math.max(1, Math.floor(W / p)), rows = Math.max(1, Math.floor(H / p));
      const ox = Math.floor((W - cols * p) / 2), oy = Math.floor((H - rows * p) / 2);
      if (this.grid.width !== cols || this.grid.height !== rows) {
        this.grid.width = cols; this.grid.height = rows; this.prev = null;
      }
      const g = this.grid.getContext('2d', { willReadFrequently: true });
      g.setTransform(1, 0, 0, 1, 0, 0);
      g.clearRect(0, 0, cols, rows);
      g.imageSmoothingEnabled = false;
      const at = (x, y) => [(x - ox) / p, (y - oy) / p];
      const screen = this;
      return {
        dark: true, p, cols, rows,
        rect(x, y, w, h, fill) {                    // whole cells, at least one
          const [x0, y0] = at(x, y), [x1, y1] = at(x + w, y + h);
          let a = Math.round(x0), b = Math.round(x1), c = Math.round(y0), d = Math.round(y1);
          if (b <= a) { a = Math.floor((x0 + x1) / 2); b = a + 1; }
          if (d <= c) { c = Math.floor((y0 + y1) / 2); d = c + 1; }
          g.fillStyle = fill; g.fillRect(a, c, b - a, d - c);
        },
        frame(x, y, w, h, stroke) {
          const [x0, y0] = at(x, y), [x1, y1] = at(x + w, y + h);
          const a = Math.round(x0), b = Math.max(a + 1, Math.round(x1)), c = Math.round(y0), d = Math.max(c + 1, Math.round(y1));
          g.fillStyle = stroke;
          g.fillRect(a - 1, c - 1, b - a + 2, 1); g.fillRect(a - 1, d, b - a + 2, 1);
          g.fillRect(a - 1, c, 1, d - c); g.fillRect(b, c, 1, d - c);
        },
        lines(segments, stroke) {
          g.strokeStyle = stroke; g.lineWidth = 1; g.beginPath();
          for (const [x0, y0, x1, y1] of segments) {
            const [a, b] = at(x0, y0), [c, d] = at(x1, y1);
            g.moveTo(Math.floor(a) + 0.5, Math.floor(b) + 0.5); g.lineTo(Math.floor(c) + 0.5, Math.floor(d) + 0.5);
          }
          g.stroke();
        },
        end() { screen.paint(cols, rows, p, ox, oy); },
      };
    }

    // The grid onto the canvas: palette colours and opacities, over the last frame, as LED cells.
    paint(cols, rows, p, ox, oy) {
      const src = this.grid.getContext('2d', { willReadFrequently: true }).getImageData(0, 0, cols, rows).data;
      const n = cols * rows;
      if (!this.prev || this.prev.length !== n * 3) {
        this.prev = new Float32Array(n * 3);
        for (let i = 0; i < n; i++) this.prev.set(BACKGROUND, i * 3);
      }
      const prev = this.prev, out = new ImageData(cols, rows), px = out.data;
      for (let y = 0, i = 0; y < rows; y++) {
        for (let x = 0; x < cols; x++, i++) {
          const a = src[i * 4 + 3] / 255;
          let colour, opacity;
          if (a === 0) { colour = BACKGROUND; opacity = GLOW; }
          else {
            // A see-through shape is seen over the dark panel; solid ones stay crisp, the rest dithered.
            const r = src[i * 4] * a + BACKGROUND[0] * (1 - a), gg = src[i * 4 + 1] * a + BACKGROUND[1] * (1 - a),
                  b = src[i * 4 + 2] * a + BACKGROUND[2] * (1 - a);
            colour = PALETTE[quantise(r, gg, b, a < 1 ? BAYER[(y % 4) * 4 + (x % 4)] : 0)];
            opacity = Math.max(GLOW, a);
          }
          const level = Math.max(1, Math.min(OPACITIES, Math.round(opacity * OPACITIES))) / OPACITIES;
          for (let c = 0; c < 3; c++) {
            prev[i * 3 + c] += level * (colour[c] - prev[i * 3 + c]);
            px[i * 4 + c] = prev[i * 3 + c];
          }
          px[i * 4 + 3] = 255;
        }
      }
      const g = this.grid.getContext('2d');
      g.putImageData(out, 0, 0);
      const ctx = this.canvas.getContext('2d');
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.fillStyle = '#000';
      ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(this.grid, ox, oy, cols * p, rows * p);
      if (p >= 4) {                                 // the grille between the cells
        ctx.fillStyle = '#000';
        for (let x = 0; x <= cols; x++) ctx.fillRect(ox + x * p, oy, 1, rows * p);
        for (let y = 0; y <= rows; y++) ctx.fillRect(ox, oy + y * p, cols * p, 1);
      }
    }

    reset() { this.prev = null; }
  }

  // The switch: one for the page, kept between visits, F2 as in the arcade.
  const listeners = [];
  const asked = new URLSearchParams(location.search).get(KEY);      // ?unipixels=1 (or 0) in the address
  if (asked !== null) localStorage.setItem(KEY, asked === '0' ? '0' : '1');
  const state = { on: localStorage.getItem(KEY) === '1' };
  function set(on) {
    state.on = on;
    localStorage.setItem(KEY, on ? '1' : '0');
    for (const fn of listeners) fn(on);
  }
  function bind(checkbox, onChange) {
    checkbox.checked = state.on;
    checkbox.addEventListener('change', () => set(checkbox.checked));
    listeners.push(on => { checkbox.checked = on; onChange(on); });
  }
  document.addEventListener('keydown', ev => { if (ev.key === 'F2') { ev.preventDefault(); set(!state.on); } });

  // The pen for a canvas this frame: a Screen's, or the plain one.
  function pen(canvas, screen) { return state.on ? screen.begin() : plain(canvas.getContext('2d')); }

  return { Screen, pen, bind, quantise, PALETTE, get on() { return state.on; } };
})();
