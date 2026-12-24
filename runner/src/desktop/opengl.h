#pragma once
#include <stdint.h>
#include "display_aspect.h"

/* The shared desktop OpenGL presenter (desktop/opengl.c). util.h declares
 * OpenGLRenderer_Create itself; this header carries only the presentation
 * policy a host may need to override. */

#ifdef __cplusplus
extern "C" {
#endif

/* Force the swap interval instead of deriving it from config.
 *
 * Call BEFORE the renderer is created. A host that paces presentation on its
 * own clock (an FPS cap, or a split simulation/presentation rate) passes 0,
 * so SDL_GL_SwapWindow does not block on the display as well and fight that
 * pacing. Left unset, the presenter vsyncs unless config's DisableFrameDelay
 * is on. */
/* Swap interval for the GL presenter: 0 immediate, 1 wait for the panel,
 * -1 late-swap-tearing ("Adaptive"). Call before OpenGLRenderer_Create. */
void snesrecomp_opengl_set_vsync(int interval);
void snesrecomp_opengl_capture_frame(uint32_t frame);
void snesrecomp_opengl_set_viewport(void (*compute)(int, int, int, int,
                                                   SnesDisplayViewport *));
/* Physical hi-res dots are half a logical column wide. This affects display
 * geometry only, including custom viewport callbacks, never texture data. */
void snesrecomp_opengl_set_horizontal_scale(int scale);
struct SnesHdGpu;
struct SnesHdGpuImage;
struct SnesHdGpuStats;
void snesrecomp_opengl_video_info(const char **gpu, const char **vendor,
    const char **driver, int *vsync);
int snesrecomp_opengl_hd_stats(struct SnesHdGpuStats *stats);
int snesrecomp_opengl_shader_loaded(void);
void snesrecomp_opengl_set_hd_surface(int (*compose)(struct SnesHdGpu *,
    unsigned, unsigned, unsigned, int, struct SnesHdGpuImage *));
void snesrecomp_opengl_set_hd_observer(void (*observe)(unsigned, unsigned));

/* Capture the next fully composited OpenGL frame to screenshots/*.bmp. */
void OpenGLRenderer_RequestScreenshot(void);

#ifdef __cplusplus
}
#endif

/* ── gabbycat4: GPU layers (smooth motion) ─────────────────────────────────
 * A port that knows its picture as a few native-size layers hands them to the
 * presenter instead of one finished picture; the graphics card places each
 * layer at its own sub-pixel position (output units = 1/scale native pixel)
 * and composes them by depth. The CPU builds the layers once per game field;
 * every in-between picture is then only positions. Only the OpenGL presenter
 * offers this; everything else keeps the ordinary picture path.
 *
 * Texels of SPRITE and SCENE layers are pairs of uint16:
 *   [0] SNES colour (bit 0-14, looked up in the frame's lut) | 0x8000 when
 *       the texel is drawn (0x8000 clear = transparent);
 *   [1] SCENE: depth, larger wins (ties keep the first drawn);
 *       SPRITE: bit 12-15 depth against the scene, bit 0-11 rank among the
 *       sprite layers (smaller wins, like the SNES sprite order).
 * The sprite layers are first resolved among themselves (rank), then the
 * winner competes with the scene at depth (bits 12-15 << 12 | 0xffe), so a
 * scene texel of the same depth (low bits 0xfff) stays in front.
 * OVERLAY layers are ARGB (alpha < 128 = transparent) and go on top.
 *
 * MODE7 layers (Dec 15): a Mode 7 plane with one zoom per line and no rotation
 * (A = D, B = C = 0), drawn per OUTPUT pixel with area sampling, so it moves
 * by fractions of a native pixel. texels = 128 x 131 pairs = these uint16 words:
 *   0x0000..0x7fff VRAM, 0x8000..0x80ff CGRAM,
 *   0x8100 + y  zoom of native line y, matrix A x 16 (4096 = 1:1; 0 = not drawn),
 *   0x8200 + y  the same for the previous field (0 = none: use this field's).
 * Upload once per field; the view (mode7) may change every picture. Colour 0
 * shows CGRAM 0. Only when snesrecomp_gpu_layers_mode7() is nonzero. */
enum { kSnesGpuLayerScene = 0, kSnesGpuLayerSprite = 1, kSnesGpuLayerOverlay = 2,
       kSnesGpuLayerMode7 = 3 };
typedef struct SnesGpuMode7View {
  int center_x, center_y;      /* clipped HOFS - M7X, VOFS - M7Y */
  float org_x, org_y;          /* M7X, M7Y + the view's shift, map px (keep within +-2048) */
  float t;                     /* zoom: 0 = previous field's, 1 = this field's */
  int lines;                   /* native lines */
  unsigned depth;              /* like a SCENE texel's depth */
  /* Wide views need more than the 1024 px plane holds: with land_on, map px (org's terms, not wrapped) below land_left / from
   * land_right on take their tiles from 96 more columns of tile numbers (bytes, 128 rows, from word 0x8300 on; the texture is
   * then 155 high): 0-47 end at land_left, 48-95 start at land_right. Both multiples of 8. 0 = off. */
  int land_on, land_left, land_right;
} SnesGpuMode7View;
typedef struct SnesGpuLayer {
  const void *texels;          /* uint16 pairs, or uint32 ARGB for OVERLAY */
  int width, height, stride;   /* stride in texels */
  unsigned slot;               /* texture cache slot, 0..63 */
  unsigned long long version;  /* same slot + version: no upload */
  int kind;
  int x, y;                    /* top-left in output units */
  int clip_x0, clip_y0, clip_x1, clip_y1; /* output units; x1 <= x0: no clip */
  const SnesGpuMode7View *mode7;          /* MODE7 only */
  float zoom;                  /* SPRITE only: drawn this much bigger or smaller (0 = 1:1) */
} SnesGpuLayer;
typedef struct SnesGpuLayerFrame {
  int native_w, native_h, scale;  /* output = native * scale units */
  const uint32_t *lut;            /* 32768 ARGB colours for SNES colours */
  unsigned long long lut_version;
  unsigned count;
  const SnesGpuLayer *layers;
  /* gabbycat4 Dec 10: soften the composed picture by this much (0 = off, 1 = full
   * 3x3 tent blur at output resolution; samples radius output units apart, 1 or 2).
   * FFMQ uses it to make a still picture look like a moving one. */
  float soften;
  int soften_radius;
  /* Show only this part of the picture (native pixels, y down), stretched over the
   * whole place the picture has on the screen. view_w = 0: all of it. */
  int view_x, view_y, view_w, view_h;
  /* With a view: only the native lines from split_y on are shown that way, the lines above it
   * as they are (Final Fantasy II battles: the scenery is wide, the boxes below are
   * stretched). 0: the whole picture. Use it with view_y = 0 and view_h = native_h. */
  int split_y;
} SnesGpuLayerFrame;
/* Units per native pixel the presenter can draw for a native_w x native_h
 * picture now (floor of the on-screen scale, at most 8), or 0 when layers are
 * not available (not OpenGL, scale < 2, SNESRECOMP_GPU_LAYERS=0). A nonzero
 * answer also makes ordinary pictures of that native size (or an exact
 * multiple) use the same on-screen placement, so the two paths line up. */
int snesrecomp_gpu_layers_scale(int native_w, int native_h);
/* Nonzero when MODE7 layers can be drawn (after a nonzero ..._scale()). */
int snesrecomp_gpu_layers_mode7(void);
/* Layers are not wanted any more (ordinary placement again). */
void snesrecomp_gpu_layers_off(void);
/* Use these layers instead of the pixels for the picture being drawn now
 * (between BeginDraw and EndDraw; read during EndDraw only). */
void snesrecomp_gpu_layers_submit(const SnesGpuLayerFrame *frame);
/* Frozen game with a panel over it (host_main.c PresentFrozenWithOverlay). When the picture
 * now on the screen is a layer picture wider than field_w, the host's copy of the field is
 * only its middle. kept(): is that so? keep(): call between BeginDraw and EndDraw; the last
 * layer picture is shown again, and the drawn pixels go over it (premultiplied alpha), placed
 * as an ordinary picture of that size. */
int snesrecomp_gpu_layers_kept(int field_w);
void snesrecomp_gpu_layers_keep(void);
/* Totals since start: layer pictures, texture uploads, bytes uploaded. */
/* gabbycat4 TV mode (host_main.c snesrecomp_tv_mode_set): whole-number scaling, nearest. */
void snesrecomp_opengl_set_tv(int on);
/* TV mode filling the screen: no whole-number scaling (bigger; pixels of
 * slightly uneven size). Call with snesrecomp_tv_mode_set. */
void snesrecomp_opengl_set_tv_fill(int on);
/* Smooth (linear) last step to the screen for this session, without touching the
 * saved LinearFiltering setting. No effect with whole-number scaling (set_tv). */
void snesrecomp_opengl_set_smooth(int on);
void snesrecomp_gpu_layers_stats(unsigned long long *pictures, unsigned long long *uploads,
                                 unsigned long long *bytes);
