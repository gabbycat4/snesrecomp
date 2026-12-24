/*
 * opengl.c — the shared desktop OpenGL presenter.
 *
 * util.h has declared `OpenGLRenderer_Create(struct RendererFuncs *)` for a
 * long time, and mmx23_host_main.inc calls it, but the framework shipped no
 * implementation: every port carried its own copy. Seven of them did, at
 * ~225 lines each, differing only in the name of a per-game viewport helper.
 *
 * That is the shape a shared fix cannot reach, and the cost was already on
 * the board: one port's copy computed
 *
 *     int viewport_y = (viewport_height - viewport_height) >> 1;
 *
 * which is zero for every window size, so its picture never centred
 * vertically. Six other copies had the line right. Nothing could tell them
 * apart because nothing compared them.
 *
 * Presentation policy comes from the framework's own config (`display_aspect`,
 * `ignore_aspect_ratio`, `linear_filtering`, `shader`) via
 * SnesDisplayAspect_ComputeViewport, which already handles all three pixel
 * aspects, integer scaling and seam suppression — the per-game helpers this
 * replaces mostly hardcoded 7:6.
 *
 * Vendored originally from snesrev/smw's src/opengl.c (MIT, (c) 2023 snesrev,
 * (c) 2021 elzo_d); see THIRD_PARTY_ATTRIBUTION.md.
 */

#include "gl_core_3_1.h"
#include "sdl_compat.h"

#include <stdio.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "types.h"
#include "util.h"
#include "glsl_shader.h"
#include "config.h"
#include "display_aspect.h"
#include "hd_gpu.h"
#include "opengl.h"
#include "headless_capture.h"
#include "host_report.h"
#include "present_shader.h"
#if SNESRECOMP_SDL3
#define DeleteGlContext SDL_GL_DestroyContext
#else
#define DeleteGlContext SDL_GL_DeleteContext
#endif

#define CODE(...) #__VA_ARGS__

static SDL_Window *g_window;
static uint8 *g_screen_buffer;
static size_t g_screen_buffer_size;
static uint8 *g_capture_pixels;
static size_t g_capture_pixels_size;
static uint32_t g_capture_frame;
static int g_draw_width, g_draw_height;
static int g_horizontal_scale = 1;
void snesrecomp_opengl_set_horizontal_scale(int scale) {
  g_horizontal_scale = scale == 2 ? 2 : 1;
}
static unsigned int g_program, g_flash_program, g_VAO;
static GlTextureWithSize g_texture;
static GlslShader *g_glsl_shader;
int snesrecomp_opengl_shader_loaded(void) {return g_glsl_shader!=NULL;}
static SnesHdGpu *g_hd_gpu;
static bool g_hd_tried;
static uint g_hd_surface_osd;
static int (*g_hd_surface)(SnesHdGpu *, unsigned, unsigned, unsigned, int, SnesHdGpuImage *);
static void (*g_hd_observer)(unsigned, unsigned);
void snesrecomp_opengl_set_hd_observer(void (*observe)(unsigned,unsigned)) {g_hd_observer=observe;}
void snesrecomp_opengl_video_info(const char **gpu,const char **vendor,
    const char **driver,int *vsync) {
  *gpu=(const char *)glGetString(GL_RENDERER);
  *vendor=(const char *)glGetString(GL_VENDOR);
  *driver=(const char *)glGetString(GL_VERSION);
#if SNESRECOMP_SDL3
  SDL_GL_GetSwapInterval(vsync);
#else
  *vsync=SDL_GL_GetSwapInterval();
#endif
}
int snesrecomp_opengl_hd_stats(SnesHdGpuStats *stats) {
  return g_hd_gpu && SnesHdGpuReadStats(g_hd_gpu,false,stats);
}
void snesrecomp_opengl_set_hd_surface(int (*compose)(SnesHdGpu *,
    unsigned, unsigned, unsigned, int, SnesHdGpuImage *)) { g_hd_surface = compose; }
static const SnesHdFrame *g_hd_frame;
static const uint32_t *g_hd_overlay;
static size_t g_hd_overlay_pitch;
void snesrecomp_opengl_set_hd(const SnesHdFrame *frame,
                            const uint32_t *overlay, size_t pitch) {
  g_hd_frame = frame; g_hd_overlay = overlay; g_hd_overlay_pitch = pitch;
}
static bool g_want_screenshot;
static double g_screenshot_flash_start_time = -1.0;
static const double kScreenshotFlashSeconds = 0.15;

void snesrecomp_opengl_capture_frame(uint32_t frame) {
  g_capture_frame = frame;
}

extern void MkDir(const char *s);

/* -1 = decide from config at init. A host that paces presentation itself
 * (an FPS cap, a simulation/presentation split) sets 0 so the swap does not
 * also block; one that wants the driver to pace it sets 1. */
/* -1 is a legal interval (adaptive), so "did the host say anything?" needs
 * its own flag rather than a sentinel value. */
static int g_vsync_override;
static bool g_vsync_set;
static void (*g_compute_viewport)(int, int, int, int, SnesDisplayViewport *);

void snesrecomp_opengl_set_viewport(void (*compute)(int, int, int, int,
                                                   SnesDisplayViewport *)) {
  g_compute_viewport = compute;
}

/* interval: 0 immediate, 1 wait for the panel, -1 late-swap-tearing
 * ("Adaptive"). Stored as-is; OpenGLRenderer_Init applies it. */
void snesrecomp_opengl_set_vsync(int interval) {
  g_vsync_override = interval;
  g_vsync_set = true;
}

static void GL_APIENTRY MessageCallback(GLenum source,
                GLenum type,
                GLuint id,
                GLenum severity,
                GLsizei length,
                const GLchar *message,
                const void *userParam) {
  (void)source; (void)id; (void)length; (void)userParam;
  if (type == GL_DEBUG_TYPE_OTHER)
    return;

  fprintf(stderr, "GL CALLBACK: %s type = 0x%x, severity = 0x%x, message = %s\n",
          (type == GL_DEBUG_TYPE_ERROR ? "** GL ERROR **" : ""),
          type, severity, message);
  if (type == GL_DEBUG_TYPE_ERROR)
    Die("OpenGL error!\n");
}

static SDL_GLContext g_context;
/* The shader path that is loaded (or that failed to load), so Reconfigure
 * reloads only when the setting actually changed. */
static char g_shader_path[1024];
static bool g_shader_resolved;

static void ApplySwapInterval(void) {
  int interval = g_vsync_set ? g_vsync_override
                             : (g_config.disable_frame_delay ? 0 : 1);
  /* Not every driver has EXT_swap_control_tear; fall back to an ordinary
   * wait rather than to immediate, which is what the player did not ask
   * for. SDL2 returns 0 on success, SDL3 returns true. */
#if SNESRECOMP_SDL3
  bool ok = SDL_GL_SetSwapInterval(interval);
#else
  bool ok = SDL_GL_SetSwapInterval(interval) == 0;
#endif
  if (!ok && interval < 0) SDL_GL_SetSwapInterval(1);
}

static void LogGlContext(SDL_Window *window) {
  const char *vendor = (const char *)glGetString(GL_VENDOR);
  const char *renderer = (const char *)glGetString(GL_RENDERER);
  const char *version = (const char *)glGetString(GL_VERSION);
  int interval = 0;
#if SNESRECOMP_SDL3
  const char *query = SDL_GL_GetSwapInterval(&interval) ? "ok" : "failed";
#else
  interval = SDL_GL_GetSwapInterval();
  const char *query = "sdl2-value";
#endif
#if SNESRECOMP_SDL3
  SDL_DisplayID display = SDL_GetDisplayForWindow(window);
  const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(display);
#else
  int display = SDL_GetWindowDisplayIndex(window);
  SDL_DisplayMode current_mode;
  const SDL_DisplayMode *mode = SDL_GetCurrentDisplayMode(display, &current_mode) == 0
      ? &current_mode : NULL;
#endif
  const char *display_name = SDL_GetDisplayName(display);
  host_report_breadcrumb("video GL display: %s width=%d height=%d refresh_hz=%.3f",
      display_name ? display_name : "<unavailable>", mode ? mode->w : 0,
      mode ? mode->h : 0, mode ? (double)mode->refresh_rate : 0.0);
  unsigned long long flags = (unsigned long long)SDL_GetWindowFlags(window);
  host_report_breadcrumb("video GL vendor: %s", vendor ? vendor : "<unavailable>");
  host_report_breadcrumb("video GL renderer: %s", renderer ? renderer : "<unavailable>");
  host_report_breadcrumb("video GL version: %s", version ? version : "<unavailable>");
  host_report_breadcrumb("video GL window: swap_interval=%d swap_query=%s "
      "window_flags=0x%llx visible=%u minimized=%u focused=%u",
      interval, query, flags,
      (flags & SDL_WINDOW_HIDDEN) ? 0u : 1u,
      (flags & SDL_WINDOW_MINIMIZED) ? 1u : 0u,
      (flags & SDL_WINDOW_INPUT_FOCUS) ? 1u : 0u);
}

static void LoadShaderFromConfig(void) {
  const char *want = g_config.shader ? g_config.shader : "";
  if (g_shader_resolved && strcmp(want, g_shader_path) == 0)
    return;
  if (g_glsl_shader) {
    GlslShader_Destroy(g_glsl_shader);
    g_glsl_shader = NULL;
  }
  snprintf(g_shader_path, sizeof(g_shader_path), "%s", want);
  g_shader_resolved = true;
  if (want[0])
    g_glsl_shader = GlslShader_CreateFromFile(want);
}

static bool OpenGLRenderer_Init(SDL_Window *window) {
  g_window = window;
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 0);
  g_context = SDL_GL_CreateContext(window);
  if (!g_context) {
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
    SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
    g_context = SDL_GL_CreateContext(window);
  }
  if (!g_context) return false;

  ApplySwapInterval();
  ogl_LoadFunctions();

  if (!ogl_IsVersionGEQ(3, 3)) {
    DeleteGlContext(g_context); g_context = NULL;
    return false;
  }
  LogGlContext(window);

  if (kDebugFlag) {
    glEnable(GL_DEBUG_OUTPUT);
    glEnable(GL_DEBUG_OUTPUT_SYNCHRONOUS);
    glDebugMessageCallback(MessageCallback, 0);
  }

  glGenTextures(1, &g_texture.gl_texture);

  static const float kVertices[] = {
    // positions          // texture coords
    -1.0f,  1.0f, 0.0f,   0.0f, 0.0f, // top left
    -1.0f, -1.0f, 0.0f,   0.0f, 1.0f, // bottom left
     1.0f,  1.0f, 0.0f,   1.0f, 0.0f, // top right
     1.0f, -1.0f, 0.0f,   1.0f, 1.0f, // bottom right
  };

  // create a vertex buffer object
  unsigned int vbo;
  glGenBuffers(1, &vbo);

  // vertex array object
  glGenVertexArrays(1, &g_VAO);
  // 1. bind Vertex Array Object
  glBindVertexArray(g_VAO);
  // 2. copy our vertices array in a buffer for OpenGL to use
  glBindBuffer(GL_ARRAY_BUFFER, vbo);
  glBufferData(GL_ARRAY_BUFFER, sizeof(kVertices), kVertices, GL_STATIC_DRAW);
  // position attribute
  glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void *)0);
  glEnableVertexAttribArray(0);
  // texture coord attribute
  glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * sizeof(float), (void *)(3 * sizeof(float)));
  glEnableVertexAttribArray(1);

  // vertex shader
  const GLchar *vs_code = "#version 330 core\n" CODE(
  layout(location = 0) in vec3 aPos;
  layout(location = 1) in vec2 aTexCoord;
  out vec2 TexCoord;
  void main(void) {
    gl_Position = vec4(aPos, 1.0);
    TexCoord = vec2(aTexCoord.x, aTexCoord.y);
  }
);

  unsigned int vs = glCreateShader(GL_VERTEX_SHADER);
  glShaderSource(vs, 1, &vs_code, NULL);
  glCompileShader(vs);

  int success;
  char infolog[512];
  glGetShaderiv(vs, GL_COMPILE_STATUS, &success);
  if (!success) {
    glGetShaderInfoLog(vs, 512, NULL, infolog);
    printf("%s\n", infolog);
  }

  // fragment shader
  const GLchar *fs_code = SnesGlPresentFragmentShader();

  unsigned int fs = glCreateShader(GL_FRAGMENT_SHADER);
  glShaderSource(fs, 1, &fs_code, NULL);
  glCompileShader(fs);

  glGetShaderiv(fs, GL_COMPILE_STATUS, &success);
  if (!success) {
    glGetShaderInfoLog(fs, 512, NULL, infolog);
    printf("%s\n", infolog);
  }

  // create program
  int program = g_program = glCreateProgram();
  glAttachShader(program, vs);
  glAttachShader(program, fs);
  glLinkProgram(program);
  glGetProgramiv(program, GL_LINK_STATUS, &success);

  if (!success) {
    glGetProgramInfoLog(program, 512, NULL, infolog);
    printf("%s\n", infolog);
  }

  const GLchar *flash_fs_code = "#version 330 core\n" CODE(
  out vec4 FragColor;
  uniform vec4 color;
  void main(void) {
    FragColor = color;
  }
);
  unsigned int flash_fs = glCreateShader(GL_FRAGMENT_SHADER);
  glShaderSource(flash_fs, 1, &flash_fs_code, NULL);
  glCompileShader(flash_fs);
  glGetShaderiv(flash_fs, GL_COMPILE_STATUS, &success);
  if (!success) {
    glGetShaderInfoLog(flash_fs, 512, NULL, infolog);
    printf("%s\n", infolog);
  }
  g_flash_program = glCreateProgram();
  glAttachShader(g_flash_program, vs);
  glAttachShader(g_flash_program, flash_fs);
  glLinkProgram(g_flash_program);
  glGetProgramiv(g_flash_program, GL_LINK_STATUS, &success);
  if (!success) {
    glGetProgramInfoLog(g_flash_program, 512, NULL, infolog);
    printf("%s\n", infolog);
  }

  LoadShaderFromConfig();

  return true;
}

/* After another GL context was current (the in-game launcher's), or a
 * presentation setting changed under the live window. Filtering and aspect
 * are read every frame and need nothing here. */
static void OpenGLRenderer_Reconfigure(void) {
  if (g_context) SDL_GL_MakeCurrent(g_window, g_context);
  ApplySwapInterval();
  LoadShaderFromConfig();
}

static void LayersDestroy(void);
static void OpenGLRenderer_Destroy(void) {
  LayersDestroy();
  SnesHdGpuDestroy(g_hd_gpu); g_hd_gpu = NULL; g_hd_tried = false;
  if (g_hd_surface_osd) glDeleteTextures(1, &g_hd_surface_osd);
  g_hd_surface_osd = 0;
  if (g_glsl_shader) GlslShader_Destroy(g_glsl_shader);
  g_glsl_shader = NULL; g_shader_resolved = false;
  glDeleteTextures(1, &g_texture.gl_texture); memset(&g_texture, 0, sizeof(g_texture));
  glDeleteProgram(g_program); glDeleteProgram(g_flash_program);
  glDeleteVertexArrays(1, &g_VAO);
  free(g_screen_buffer); g_screen_buffer = NULL; g_screen_buffer_size = 0;
  free(g_capture_pixels); g_capture_pixels = NULL; g_capture_pixels_size = 0;
  DeleteGlContext(g_context); g_context = NULL;
}

static void OpenGLRenderer_GetOutputSize(int *width, int *height) {
  snesrecomp_sdl_get_drawable_size(g_window, width, height);
}

void OpenGLRenderer_RequestScreenshot(void) {
  g_want_screenshot = true;
}

static double MonotonicSeconds(void) {
  return (double)SDL_GetPerformanceCounter() / SDL_GetPerformanceFrequency();
}

static void SaveScreenshotBmp(int width, int height) {
  size_t pixel_size = (size_t)width * (size_t)height * 4;
  uint8 *pixels = (uint8 *)malloc(pixel_size);
  if (!pixels)
    return;

  glReadPixels(0, 0, width, height, GL_BGRA, GL_UNSIGNED_BYTE, pixels);

  MkDir("screenshots");

  time_t t = time(NULL);
  struct tm tm_snapshot;
  struct tm *local = localtime(&t);
  if (local)
    tm_snapshot = *local;
  else
    memset(&tm_snapshot, 0, sizeof(tm_snapshot));

  char path[256];
  snprintf(path, sizeof(path),
           "screenshots/screenshot_%04d%02d%02d_%02d%02d%02d.bmp",
           tm_snapshot.tm_year + 1900, tm_snapshot.tm_mon + 1,
           tm_snapshot.tm_mday, tm_snapshot.tm_hour, tm_snapshot.tm_min,
           tm_snapshot.tm_sec);

  FILE *f = fopen(path, "wb");
  if (f) {
    uint32 pixel_data_size = (uint32)pixel_size;
    uint32 file_size = 14 + 40 + pixel_data_size;
    uint32 pixel_offset = 14 + 40;
    uint32 dib_size = 40;
    int32 w = width;
    int32 h = height;
    uint16 planes = 1;
    uint16 bits = 32;
    uint32 zero = 0;

    fwrite("BM", 1, 2, f);
    fwrite(&file_size, 4, 1, f);
    fwrite(&zero, 4, 1, f);
    fwrite(&pixel_offset, 4, 1, f);
    fwrite(&dib_size, 4, 1, f);
    fwrite(&w, 4, 1, f);
    fwrite(&h, 4, 1, f);
    fwrite(&planes, 2, 1, f);
    fwrite(&bits, 2, 1, f);
    fwrite(&zero, 4, 1, f);
    fwrite(&pixel_data_size, 4, 1, f);
    fwrite(&zero, 4, 1, f);
    fwrite(&zero, 4, 1, f);
    fwrite(&zero, 4, 1, f);
    fwrite(&zero, 4, 1, f);
    fwrite(pixels, 1, pixel_size, f);
    fclose(f);
    printf("Screenshot saved: %s\n", path);
    g_screenshot_flash_start_time = MonotonicSeconds();
  } else {
    fprintf(stderr, "Screenshot: couldn't open '%s' for writing\n", path);
  }

  free(pixels);
}

static bool DrawScreenshotFlash(double elapsed_seconds) {
  if (elapsed_seconds >= kScreenshotFlashSeconds)
    return false;

  float alpha = 0.5f * (float)(1.0 - elapsed_seconds / kScreenshotFlashSeconds);
  glEnable(GL_BLEND);
  glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
  glUseProgram(g_flash_program);
  glUniform4f(glGetUniformLocation(g_flash_program, "color"), 1.0f, 1.0f, 1.0f, alpha);
  glBindVertexArray(g_VAO);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  glDisable(GL_BLEND);
  return true;
}

/* ── gabbycat4: GPU layers (see opengl.h) ─────────────────────────────── */
enum { kLayerSlots = 64, kLayerMaxScale = 8 };
static struct {
  GLuint tex; int w, h, cap_w, cap_h, kind; unsigned long long version; bool used;
} g_lt[kLayerSlots];
static unsigned long long g_l_reallocs, g_l_slow;   /* texture (re)allocations; composes > 2 ms */
static double g_l_compose_ms, g_l_compose_max_ms;
static GLuint g_l_m7_prog;   /* Dec 15 MODE7 layers (0: not available) */
static GLuint g_l_prog[3], g_l_vao, g_l_lut, g_l_scene_fbo, g_l_scene_tex,
              g_l_sprite_fbo, g_l_sprite_tex, g_l_depth;
static int g_l_fbo_w, g_l_fbo_h;
static GLuint g_l_soft_prog, g_l_soft_fbo, g_l_soft_tex, g_l_out_tex;   /* Dec 10 soften pass */
static int g_l_soft_w, g_l_soft_h;
static unsigned long long g_l_lut_version = ~0ull;
static bool g_l_tried, g_l_ok, g_l_env_read, g_l_env_off;
static bool g_tv;   /* gabbycat4 TV mode: whole-number scaling, no linear filter */
static bool g_tv_fill;   /* TV mode, but fill the screen (no whole-number scaling) */
void snesrecomp_opengl_set_tv(int on) { g_tv = on != 0; }
void snesrecomp_opengl_set_tv_fill(int on) { g_tv_fill = on != 0; }
static bool g_smooth;   /* smooth last step to the screen, whatever [Graphics] LinearFiltering says (not saved) */
void snesrecomp_opengl_set_smooth(int on) { g_smooth = on != 0; }
static const SnesGpuLayerFrame *g_l_frame;
static int g_l_native_w, g_l_native_h;     /* sticky while a port uses layers */
static SnesGpuLayerFrame g_l_last;         /* the layer picture on the screen now (place and view only) */
static bool g_l_last_ok, g_l_keep;
static GLuint g_l_panel_tex;
static unsigned long long g_l_pictures, g_l_uploads, g_l_bytes;

static GLuint LayerProgram(const char *fs_code) {
  static const char *vs_code = "#version 330 core\n" CODE(
    uniform vec4 rect; uniform vec2 target;
    void main(void) {
      vec2 c = vec2((gl_VertexID & 1) != 0 ? rect.z : rect.x,
                    (gl_VertexID & 2) != 0 ? rect.w : rect.y);
      gl_Position = vec4(c / target * 2.0 - 1.0, 0.0, 1.0);
    }
  );
  GLuint vs = glCreateShader(GL_VERTEX_SHADER), fs = glCreateShader(GL_FRAGMENT_SHADER);
  glShaderSource(vs, 1, &vs_code, NULL); glCompileShader(vs);
  glShaderSource(fs, 1, &fs_code, NULL); glCompileShader(fs);
  GLint ok = 0; char log[512];
  glGetShaderiv(fs, GL_COMPILE_STATUS, &ok);
  if (!ok) { glGetShaderInfoLog(fs, sizeof log, NULL, log); fprintf(stderr, "[gpu-layers] shader: %s\n", log); }
  GLuint p = glCreateProgram();
  glAttachShader(p, vs); glAttachShader(p, fs); glLinkProgram(p);
  glDeleteShader(vs); glDeleteShader(fs);
  glGetProgramiv(p, GL_LINK_STATUS, &ok);
  if (!ok) { glGetProgramInfoLog(p, sizeof log, NULL, log); fprintf(stderr, "[gpu-layers] link: %s\n", log); glDeleteProgram(p); return 0; }
  return p;
}

static bool LayersInit(void) {
  if (g_l_tried) return g_l_ok;
  g_l_tried = true;
  /* Texel of this layer under the fragment: (fragment - origin) / scale. */
  #define LAYER_TEXEL "ivec2 t = (ivec2(gl_FragCoord.xy) - origin) / scale;" \
    "if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, size))) discard;"
  static const char *sprite_fs = "#version 330 core\n"
    "uniform usampler2D tex; uniform ivec2 origin, size; uniform int scale; uniform float zoom;\n"
    "out uvec2 result;\n"
    "void main(void) {"
    "  ivec2 t = zoom > 0.0 ? ivec2(floor((gl_FragCoord.xy - vec2(origin)) / (float(scale) * zoom)))"
    "                       : (ivec2(gl_FragCoord.xy) - origin) / scale;"
    "  if (any(lessThan(t, ivec2(0))) || any(greaterThanEqual(t, size))) discard;"
    "  uvec2 v = texelFetch(tex, t, 0).rg;"
    "  if ((v.r & 0x8000u) == 0u) discard;"
    "  result = v;"
    "  gl_FragDepth = (float(v.g & 0xfffu) + 0.5) / 4096.0;"
    "}\n";
  static const char *scene_fs = "#version 330 core\n"
    "uniform usampler2D tex; uniform sampler2D lut; uniform ivec2 origin, size;\n"
    "uniform int scale, composite;\n"
    "out vec4 result;\n"
    "void main(void) {" LAYER_TEXEL
    "  uvec2 v = texelFetch(tex, t, 0).rg;"
    "  if ((v.r & 0x8000u) == 0u) discard;"
    "  uint z = composite != 0 ? ((v.g & 0xf000u) | 0xffeu) : v.g;"
    "  uint c = v.r & 0x7fffu;"
    "  result = vec4(texelFetch(lut, ivec2(int(c & 255u), int(c >> 8u)), 0).rgb, 1.0);"
    "  gl_FragDepth = (float(z) + 1.0) / 65537.0;"
    "}\n";
  static const char *overlay_fs = "#version 330 core\n"
    "uniform sampler2D tex; uniform ivec2 origin, size; uniform int scale;\n"
    "out vec4 result;\n"
    "void main(void) {" LAYER_TEXEL
    "  vec4 c = texelFetch(tex, t, 0);"
    "  if (c.a < 0.5) discard;"
    "  result = vec4(c.rgb, 1.0);"
    "  gl_FragDepth = 1.0;"
    "}\n";
  #undef LAYER_TEXEL
  g_l_prog[kSnesGpuLayerScene] = LayerProgram(scene_fs);
  g_l_prog[kSnesGpuLayerSprite] = LayerProgram(sprite_fs);
  g_l_prog[kSnesGpuLayerOverlay] = LayerProgram(overlay_fs);
  if (!g_l_prog[0] || !g_l_prog[1] || !g_l_prog[2]) return false;
  /* MODE7 (opengl.h): map position of this output pixel from the per-line zoom
   * (map rows interpolated between lines), then the average of the map pixels
   * under it (box as big as the output pixel on the map, at most 2 map px). */
  static const char *mode7_fs = "#version 330 core\n"
    "uniform usampler2D tex; uniform sampler2D lut; uniform int scale, lines;\n"
    "uniform ivec2 center; uniform vec2 org; uniform float t, depth; uniform ivec3 land;\n"
    "out vec4 result;\n"
    "uint word(int i) {"
    "  uvec2 v = texelFetch(tex, ivec2((i >> 1) & 127, i >> 8), 0).rg;"
    "  return (i & 1) != 0 ? v.g : v.r;"
    "}\n"
    "float zoom(int y) {"
    "  uint a = word(0x8100 + y), b = word(0x8200 + y);"
    "  if (a == 0u) return 0.0;"
    "  return (b == 0u ? float(a) : mix(float(b), float(a), t)) / 4096.0;"
    "}\n"
    "void main(void) {"
    "  vec2 c = gl_FragCoord.xy / float(scale), p = c - 0.5;"
    "  if (int(c.y) >= lines || zoom(int(c.y)) == 0.0) discard;"
    "  int y0 = clamp(int(floor(p.y)), 0, lines - 2);"
    "  float f = p.y - float(y0), a0 = zoom(y0), a1 = zoom(y0 + 1);"
    "  if (a0 == 0.0) a0 = a1;"
    "  if (a1 == 0.0) a1 = a0;"
    "  float m0 = a0 * float(y0 + 1 + center.y), m1 = a1 * float(y0 + 2 + center.y);"
    "  float a = mix(a0, a1, f);"
    "  vec2 m = vec2(a * (p.x + float(center.x)), m0 + (m1 - m0) * f) + 0.5 + org;"
    "  vec2 w = clamp(vec2(a, abs(m1 - m0)) / float(scale), 0.001, 2.0);"
    "  vec2 lo = m - 0.5 * w, hi = lo + w, i0 = floor(lo);"
    "  vec3 sum = vec3(0.0); bool any_drawn = false;"
    "  for (int j = 0; j < 3; ++j) {"
    "    float wy = min(hi.y, i0.y + float(j + 1)) - max(lo.y, i0.y + float(j));"
    "    if (wy <= 0.0) continue;"
    "    for (int i = 0; i < 3; ++i) {"
    "      float wx = min(hi.x, i0.x + float(i + 1)) - max(lo.x, i0.x + float(i));"
    "      if (wx <= 0.0) continue;"
    "      ivec2 q = (ivec2(i0) + ivec2(i, j)) & 1023;"
    "      int tile = int(word((q.y >> 3) * 128 + (q.x >> 3)) & 255u);"
    "      if (land.x != 0) {"
    "        int ux = int(i0.x) + i, col = -1;"
    "        if (ux < land.y) col = (ux - land.y + 384) >> 3;"
    "        else if (ux >= land.z && ux < land.z + 384) col = 48 + ((ux - land.z) >> 3);"
    "        if (col >= 0) {"
    "          int e = (q.y >> 3) * 96 + col; uint two = word(0x8300 + (e >> 1));"
    "          tile = int((e & 1) != 0 ? two >> 8u : two & 255u);"
    "        }"
    "      }"
    "      int pix = int(word(tile * 64 + (q.y & 7) * 8 + (q.x & 7)) >> 8u);"
    "      any_drawn = any_drawn || pix != 0;"
    "      uint k = word(0x8000 + pix) & 0x7fffu;"
    "      sum += wx * wy * texelFetch(lut, ivec2(int(k & 255u), int(k >> 8u)), 0).rgb;"
    "    }"
    "  }"
    "  if (!any_drawn) discard;"
    "  result = vec4(sum / (w.x * w.y), 1.0);"
    "  gl_FragDepth = (depth + 1.0) / 65537.0;"
    "}\n";
  g_l_m7_prog = LayerProgram(mode7_fs);   /* 0: the port draws Mode 7 itself */
  glGenVertexArrays(1, &g_l_vao);
  glGenTextures(1, &g_l_lut);
  glBindTexture(GL_TEXTURE_2D, g_l_lut);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 256, 128, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, NULL);
  g_l_ok = true;
  fprintf(stderr, "[gpu-layers] ready%s\n", g_l_m7_prog ? " (mode 7 at output resolution)" : "");
  return true;
}

static void LayersDestroy(void) {
  for (int i = 0; i < kLayerSlots; ++i) if (g_lt[i].used) glDeleteTextures(1, &g_lt[i].tex);
  memset(g_lt, 0, sizeof g_lt);
  for (int i = 0; i < 3; ++i) if (g_l_prog[i]) glDeleteProgram(g_l_prog[i]);
  memset(g_l_prog, 0, sizeof g_l_prog);
  if (g_l_m7_prog) glDeleteProgram(g_l_m7_prog);
  g_l_m7_prog = 0;
  if (g_l_vao) glDeleteVertexArrays(1, &g_l_vao);
  if (g_l_lut) glDeleteTextures(1, &g_l_lut);
  if (g_l_scene_fbo) glDeleteFramebuffers(1, &g_l_scene_fbo);
  if (g_l_sprite_fbo) glDeleteFramebuffers(1, &g_l_sprite_fbo);
  if (g_l_scene_tex) glDeleteTextures(1, &g_l_scene_tex);
  if (g_l_sprite_tex) glDeleteTextures(1, &g_l_sprite_tex);
  if (g_l_depth) glDeleteRenderbuffers(1, &g_l_depth);
  if (g_l_soft_prog) glDeleteProgram(g_l_soft_prog);
  if (g_l_soft_fbo) glDeleteFramebuffers(1, &g_l_soft_fbo);
  if (g_l_soft_tex) glDeleteTextures(1, &g_l_soft_tex);
  g_l_panel_tex = 0; g_l_last_ok = g_l_keep = false;
  g_l_soft_prog = g_l_soft_fbo = g_l_soft_tex = g_l_out_tex = 0; g_l_soft_w = g_l_soft_h = 0;
  g_l_vao = g_l_lut = g_l_scene_fbo = g_l_sprite_fbo = g_l_scene_tex = g_l_sprite_tex = g_l_depth = 0;
  g_l_fbo_w = g_l_fbo_h = 0; g_l_lut_version = ~0ull; g_l_tried = g_l_ok = false;
}

static bool LayersTargets(int w, int h) {
  if (w == g_l_fbo_w && h == g_l_fbo_h) return true;
  if (!g_l_scene_fbo) {
    glGenFramebuffers(1, &g_l_scene_fbo); glGenFramebuffers(1, &g_l_sprite_fbo);
    glGenTextures(1, &g_l_scene_tex); glGenTextures(1, &g_l_sprite_tex);
    glGenRenderbuffers(1, &g_l_depth);
  }
  glBindTexture(GL_TEXTURE_2D, g_l_scene_tex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
  glBindTexture(GL_TEXTURE_2D, g_l_sprite_tex);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RG16UI, w, h, 0, GL_RG_INTEGER, GL_UNSIGNED_SHORT, NULL);
  glBindRenderbuffer(GL_RENDERBUFFER, g_l_depth);
  glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, w, h);
  glBindFramebuffer(GL_FRAMEBUFFER, g_l_scene_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_l_scene_tex, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_l_depth);
  bool ok = glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
  glBindFramebuffer(GL_FRAMEBUFFER, g_l_sprite_fbo);
  glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_l_sprite_tex, 0);
  glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, g_l_depth);
  ok = ok && glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  if (!ok) { fprintf(stderr, "[gpu-layers] framebuffer %dx%d incomplete; layers off\n", w, h); g_l_ok = false; return false; }
  g_l_fbo_w = w; g_l_fbo_h = h;
  return true;
}

/* Bind the texture of layer L (upload when its slot holds something else). */
static bool LayerTexture(const SnesGpuLayer *L) {
  if (L->slot >= kLayerSlots || L->width <= 0 || L->height <= 0 || !L->texels) return false;
  typeof(g_lt[0]) *t = &g_lt[L->slot];
  if (!t->used) { glGenTextures(1, &t->tex); t->used = true; t->w = t->h = t->cap_w = t->cap_h = 0; t->version = ~0ull; t->kind = -1; }
  glBindTexture(GL_TEXTURE_2D, t->tex);
  if (t->version == L->version && t->w == L->width && t->h == L->height && t->kind == L->kind)
    return true;
  const bool argb = L->kind == kSnesGpuLayerOverlay;
  /* Storage only grows (rounded up), so a layer whose size changes every
   * field (sprite groups) does not make the driver reallocate and wait.
   * The shader reads only width x height (the "size" uniform). */
  if (L->width > t->cap_w || L->height > t->cap_h || (t->kind == kSnesGpuLayerOverlay) != argb || t->kind < 0) {
    int cw = (L->width > t->cap_w ? L->width : t->cap_w + 0), ch = (L->height > t->cap_h ? L->height : t->cap_h);
    if ((t->kind == kSnesGpuLayerOverlay) != argb || t->kind < 0) { cw = L->width; ch = L->height; }
    cw = (cw + 63) & ~63; ch = (ch + 63) & ~63;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    if (argb) glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, cw, ch, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, NULL);
    else glTexImage2D(GL_TEXTURE_2D, 0, GL_RG16UI, cw, ch, 0, GL_RG_INTEGER, GL_UNSIGNED_SHORT, NULL);
    t->cap_w = cw; t->cap_h = ch; ++g_l_reallocs;
  }
  glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
  glPixelStorei(GL_UNPACK_ROW_LENGTH, L->stride);
  if (argb) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, L->width, L->height, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, L->texels);
  else glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, L->width, L->height, GL_RG_INTEGER, GL_UNSIGNED_SHORT, L->texels);
  glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
  t->w = L->width; t->h = L->height; t->kind = L->kind; t->version = L->version;
  ++g_l_uploads; g_l_bytes += (unsigned long long)L->width * L->height * 4;
  return true;
}

static void LayerDraw(GLuint prog, const SnesGpuLayer *L, int scale, int w, int h, int composite) {
  static GLuint cached[3];
  static GLint loc[3][9];   /* tex origin size scale composite lut target rect zoom */
  int k = prog == g_l_prog[0] ? 0 : prog == g_l_prog[1] ? 1 : 2;
  if (cached[k] != prog) {
    static const char *names[9] = {"tex", "origin", "size", "scale", "composite", "lut", "target", "rect", "zoom"};
    for (int i = 0; i < 9; ++i) loc[k][i] = glGetUniformLocation(prog, names[i]);
    cached[k] = prog;
  }
  glUseProgram(prog);
  glUniform1i(loc[k][0], 0);
  glUniform2i(loc[k][1], L->x, L->y);
  glUniform2i(loc[k][2], L->width, L->height);
  glUniform1i(loc[k][3], scale);
  if (loc[k][4] >= 0) glUniform1i(loc[k][4], composite);
  if (loc[k][5] >= 0) glUniform1i(loc[k][5], 1);
  glUniform2f(loc[k][6], (float)w, (float)h);
  const float zoom = k == 1 && L->zoom > 0.0f ? L->zoom : 1.0f;
  if (loc[k][8] >= 0) glUniform1f(loc[k][8], zoom == 1.0f ? 0.0f : zoom);
  glUniform4f(loc[k][7], (float)L->x, (float)L->y,
              (float)L->x + (float)L->width * scale * zoom, (float)L->y + (float)L->height * scale * zoom);
  if (L->clip_x1 > L->clip_x0 && L->clip_y1 > L->clip_y0) {
    glEnable(GL_SCISSOR_TEST);
    glScissor(L->clip_x0, L->clip_y0, L->clip_x1 - L->clip_x0, L->clip_y1 - L->clip_y0);
  } else glDisable(GL_SCISSOR_TEST);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

static void LayerDrawMode7(const SnesGpuLayer *L, int scale, int w, int h) {
  static GLuint cached;
  static GLint loc[11];
  if (!g_l_m7_prog || !L->mode7) return;
  if (cached != g_l_m7_prog) {
    static const char *names[11] = {"tex", "lut", "scale", "lines", "center", "org", "t", "depth", "target", "rect", "land"};
    for (int i = 0; i < 11; ++i) loc[i] = glGetUniformLocation(g_l_m7_prog, names[i]);
    cached = g_l_m7_prog;
  }
  const SnesGpuMode7View *v = L->mode7;
  glUseProgram(g_l_m7_prog);
  glUniform1i(loc[0], 0);
  glUniform1i(loc[1], 1);
  glUniform1i(loc[2], scale);
  glUniform1i(loc[3], v->lines);
  glUniform2i(loc[4], v->center_x, v->center_y);
  glUniform2f(loc[5], v->org_x, v->org_y);
  glUniform1f(loc[6], v->t);
  glUniform1f(loc[7], (float)v->depth);
  glUniform3i(loc[10], v->land_on, v->land_left, v->land_right);
  glUniform2f(loc[8], (float)w, (float)h);
  glUniform4f(loc[9], 0.0f, 0.0f, (float)w, (float)h);
  glDisable(GL_SCISSOR_TEST);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

/* Dec 10: soften pass (scene texture -> soft texture), amount 0..1. */
static bool LayersSoften(int w, int h, float amount, int radius) {
  if (!g_l_soft_prog) {
    static const char *soft_fs = "#version 330 core\n"
      "uniform sampler2D tex; uniform float amount; uniform int radius; uniform ivec2 tsize;\n"
      "out vec4 result;\n"
      "void main(void) {"
      "  ivec2 p = ivec2(gl_FragCoord.xy);"
      "  vec3 c = texelFetch(tex, p, 0).rgb, s = vec3(0.0);"
      "  for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {"
      "    float w = float((2 - abs(dx)) * (2 - abs(dy)));"
      "    ivec2 q = clamp(p + ivec2(dx, dy) * radius, ivec2(0), tsize - 1);"
      "    s += w * texelFetch(tex, q, 0).rgb;"
      "  }"
      "  result = vec4(mix(c, s / 16.0, amount), 1.0);"
      "}\n";
    g_l_soft_prog = LayerProgram(soft_fs);
    if (!g_l_soft_prog) return false;
  }
  if (w != g_l_soft_w || h != g_l_soft_h) {
    if (!g_l_soft_fbo) { glGenFramebuffers(1, &g_l_soft_fbo); glGenTextures(1, &g_l_soft_tex); }
    glBindTexture(GL_TEXTURE_2D, g_l_soft_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_BGRA, GL_UNSIGNED_BYTE, NULL);
    glBindFramebuffer(GL_FRAMEBUFFER, g_l_soft_fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, g_l_soft_tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
      glBindFramebuffer(GL_FRAMEBUFFER, 0);
      return false;
    }
    g_l_soft_w = w; g_l_soft_h = h;
  }
  glBindFramebuffer(GL_FRAMEBUFFER, g_l_soft_fbo);
  glDisable(GL_DEPTH_TEST); glDisable(GL_SCISSOR_TEST); glDisable(GL_BLEND);
  glViewport(0, 0, w, h);
  glUseProgram(g_l_soft_prog);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, g_l_scene_tex);
  glUniform1i(glGetUniformLocation(g_l_soft_prog, "tex"), 0);
  glUniform1f(glGetUniformLocation(g_l_soft_prog, "amount"), amount);
  glUniform1i(glGetUniformLocation(g_l_soft_prog, "radius"), radius < 1 ? 1 : radius > 4 ? 4 : radius);
  glUniform2i(glGetUniformLocation(g_l_soft_prog, "tsize"), w, h);
  glUniform2f(glGetUniformLocation(g_l_soft_prog, "target"), (float)w, (float)h);
  glUniform4f(glGetUniformLocation(g_l_soft_prog, "rect"), 0.0f, 0.0f, (float)w, (float)h);
  glBindVertexArray(g_l_vao);
  glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
  return true;
}

/* Compose the submitted layers into the scene texture. */
static bool LayersComposeInner(const SnesGpuLayerFrame *f);
static bool LayersCompose(const SnesGpuLayerFrame *f) {
  double t0 = MonotonicSeconds();
  bool ok = LayersComposeInner(f);
  double ms = 1000.0 * (MonotonicSeconds() - t0);
  g_l_compose_ms += ms;
  if (ms > g_l_compose_max_ms) g_l_compose_max_ms = ms;
  if (ms > 2.0) ++g_l_slow;
  return ok;
}
static bool LayersComposeInner(const SnesGpuLayerFrame *f) {
  const int scale = f->scale, w = f->native_w * scale, h = f->native_h * scale;
  if (!LayersInit() || scale < 1 || scale > kLayerMaxScale || w <= 0 || h <= 0 || !f->lut ||
      !LayersTargets(w, h))
    return false;
  glActiveTexture(GL_TEXTURE1);
  glBindTexture(GL_TEXTURE_2D, g_l_lut);
  if (f->lut_version != g_l_lut_version) {
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 128, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, f->lut);
    g_l_lut_version = f->lut_version;
    ++g_l_uploads; g_l_bytes += 256 * 128 * 4;
  }
  glActiveTexture(GL_TEXTURE0);
  glBindVertexArray(g_l_vao);
  glDisable(GL_BLEND);
  glDisable(GL_SCISSOR_TEST);
  glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
  glEnable(GL_DEPTH_TEST);
  glDepthMask(GL_TRUE);
  glViewport(0, 0, w, h);
  bool sprites = false;
  for (unsigned i = 0; i < f->count; ++i) sprites |= f->layers[i].kind == kSnesGpuLayerSprite;
  if (sprites) {
    /* Pass 1: the sprites among themselves (smaller rank wins). */
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_FRAMEBUFFER, g_l_sprite_fbo);
    static const GLuint zero[4] = {0, 0, 0, 0};
    glClearBufferuiv(GL_COLOR, 0, zero);
    glClearDepth(1.0); glClear(GL_DEPTH_BUFFER_BIT);
    glDepthFunc(GL_LESS);
    for (unsigned i = 0; i < f->count; ++i) {
      const SnesGpuLayer *L = &f->layers[i];
      if (L->kind == kSnesGpuLayerSprite && LayerTexture(L))
        LayerDraw(g_l_prog[kSnesGpuLayerSprite], L, scale, w, h, 0);
    }
  }
  /* Pass 2: the scene by depth, the resolved sprites, the overlays.
   * The scissor of the last clipped layer must not limit the clear (Dec 4:
   * left of the clip line the old picture stayed, a frozen strip). */
  glDisable(GL_SCISSOR_TEST);
  glBindFramebuffer(GL_FRAMEBUFFER, g_l_scene_fbo);
  glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
  glClearDepth(0.0); glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
  glDepthFunc(GL_GREATER);
  for (unsigned i = 0; i < f->count; ++i) {
    const SnesGpuLayer *L = &f->layers[i];
    if (L->kind == kSnesGpuLayerScene && LayerTexture(L))
      LayerDraw(g_l_prog[kSnesGpuLayerScene], L, scale, w, h, 0);
    else if (L->kind == kSnesGpuLayerMode7 && LayerTexture(L))
      LayerDrawMode7(L, scale, w, h);
  }
  if (sprites) {
    SnesGpuLayer all = {0};
    all.width = w; all.height = h;
    glBindTexture(GL_TEXTURE_2D, g_l_sprite_tex);
    LayerDraw(g_l_prog[kSnesGpuLayerScene], &all, 1, w, h, 1);
  }
  for (unsigned i = 0; i < f->count; ++i) {
    const SnesGpuLayer *L = &f->layers[i];
    if (L->kind == kSnesGpuLayerOverlay && LayerTexture(L))
      LayerDraw(g_l_prog[kSnesGpuLayerOverlay], L, scale, w, h, 0);
  }
  glDisable(GL_SCISSOR_TEST);
  glDisable(GL_DEPTH_TEST);
  glDepthFunc(GL_LESS); glClearDepth(1.0);
  g_l_out_tex = g_l_scene_tex;
  if (f->soften > 0.004f && LayersSoften(w, h, f->soften > 1.0f ? 1.0f : f->soften, f->soften_radius))
    g_l_out_tex = g_l_soft_tex;
  glBindFramebuffer(GL_FRAMEBUFFER, 0);
  glBindVertexArray(g_VAO);
  ++g_l_pictures;
  return true;
}

static bool LayersEnvOff(void) {
  if (!g_l_env_read) {
    const char *v = getenv("SNESRECOMP_GPU_LAYERS");
    g_l_env_off = v && *v && v[0] == '0';
    g_l_env_read = true;
  }
  return g_l_env_off;
}

int snesrecomp_gpu_layers_scale(int native_w, int native_h) {
  if (!g_window || !g_context || native_w <= 0 || native_h <= 0 || LayersEnvOff() ||
      (g_l_tried && !g_l_ok)) {
    g_l_native_w = g_l_native_h = 0;
    return 0;
  }
  int dw, dh;
  snesrecomp_sdl_get_drawable_size(g_window, &dw, &dh);
  SnesDisplayViewport vp;
  SnesDisplayAspect_ComputeViewport(native_w, native_h, dw, dh,
      SnesDisplayAspect_Clamp(g_config.display_aspect), g_config.ignore_aspect_ratio, g_tv && !g_tv_fill, &vp);
  if (g_compute_viewport) g_compute_viewport(native_w, native_h, dw, dh, &vp);
  int sx = vp.width / native_w, sy = vp.height / native_h, s = sx < sy ? sx : sy;
  if (s > kLayerMaxScale) s = kLayerMaxScale;
  if (s < 2) { g_l_native_w = g_l_native_h = 0; return 0; }
  /* Shaders and targets now, so a layer picture can no longer fail later
   * (the port has not drawn its pixels for it). */
  if (!LayersInit() || !LayersTargets(native_w * s, native_h * s)) {
    g_l_native_w = g_l_native_h = 0;
    return 0;
  }
  glBindTexture(GL_TEXTURE_2D, g_texture.gl_texture);
  g_l_native_w = native_w; g_l_native_h = native_h;
  return s;
}
int snesrecomp_gpu_layers_mode7(void) { return g_l_ok && g_l_m7_prog != 0; }
void snesrecomp_gpu_layers_off(void) { g_l_native_w = g_l_native_h = 0; }
void snesrecomp_gpu_layers_submit(const SnesGpuLayerFrame *frame) { g_l_frame = frame; }
int snesrecomp_gpu_layers_kept(int field_w) {
  return g_l_last_ok && g_l_ok && !g_glsl_shader && g_l_last.native_w > field_w;
}
void snesrecomp_gpu_layers_keep(void) { g_l_keep = g_l_last_ok; }
void snesrecomp_gpu_layers_stats(unsigned long long *pictures, unsigned long long *uploads,
                                 unsigned long long *bytes) {
  if (pictures) *pictures = g_l_pictures;
  if (uploads) *uploads = g_l_uploads;
  if (bytes) *bytes = g_l_bytes;
  static bool once;
  if (!once && g_l_pictures) {
    once = true;
    fprintf(stderr, "[gpu-layers] compose avg %.3f ms max %.2f ms, composes over 2 ms %llu, texture allocations %llu\n",
            g_l_compose_ms / (double)g_l_pictures, g_l_compose_max_ms, g_l_slow, g_l_reallocs);
  }
}

static void OpenGLRenderer_BeginDraw(int width, int height, uint8 **pixels, int *pitch) {
  g_hd_frame = NULL; g_hd_overlay = NULL; g_hd_overlay_pitch = 0;
  g_l_frame = NULL;
  g_l_keep = false;
  size_t size = (size_t)width * (size_t)height;

  if (size > g_screen_buffer_size) {
    g_screen_buffer_size = size;
    free(g_screen_buffer);
    g_screen_buffer = (uint8 *)malloc(size * 4);
  }

  g_draw_width = width;
  g_draw_height = height;
  *pixels = g_screen_buffer;
  *pitch = width * 4;
}

static void CaptureBackBuffer(int width, int height, uint32_t frame) {
  int wanted_width, wanted_height;
  HeadlessCapture_OutputSize(&wanted_width, &wanted_height);
  if (width == wanted_width && height == wanted_height) {
    const size_t bytes = (size_t)width * (size_t)height * 4;
    if (bytes > g_capture_pixels_size) {
      uint8 *grown = realloc(g_capture_pixels, bytes);
      if (grown) {
        g_capture_pixels = grown;
        g_capture_pixels_size = bytes;
      }
    }
    if (g_capture_pixels_size >= bytes) {
      glReadPixels(0, 0, width, height, GL_BGRA, GL_UNSIGNED_BYTE, g_capture_pixels);
      if (glGetError() == GL_NO_ERROR) {
        const int pitch = width * 4;
        HeadlessCapture_Present(g_capture_pixels + bytes - pitch, -pitch,
                               width, height, 0, 0, width, height, frame);
        return;
      }
    }
  }
  HeadlessCapture_Present(NULL, 0, 0, 0, 0, 0, 0, 0, frame);
}

static void OpenGLRenderer_EndDraw(void) {
  int drawable_width, drawable_height;

  snesrecomp_sdl_get_drawable_size(g_window, &drawable_width, &drawable_height);

  /* The framework's own aspect maths, rather than a per-game copy: it knows
   * all three pixel aspects the config offers, and centres on both axes. */
  /* gabbycat4 GPU layers: while a port uses them, every picture of that
   * native size (or an exact multiple) is placed from the native size, so
   * layer pictures and ordinary pictures land on the same screen pixels. */
  const bool keep = g_l_keep;                /* the last layer picture again, the drawn pixels over it */
  g_l_keep = false;
  const SnesGpuLayerFrame *layers = keep ? &g_l_last : g_l_frame;
  g_l_frame = NULL;
  int place_w = g_draw_width / g_horizontal_scale, place_h = g_draw_height;
  if (g_l_native_w > 0 && g_draw_width % g_l_native_w == 0 &&
      g_draw_height % g_l_native_h == 0 &&
      g_draw_width / g_l_native_w == g_draw_height / g_l_native_h) {
    place_w = g_l_native_w; place_h = g_l_native_h;
  }
  /* A layer picture is placed from its own size: a port may show layers wider
   * than the pixels it handed over (widescreen: 342 layers over a 256 field). */
  if (layers && layers->native_w > 0 && layers->native_h > 0) {
    place_w = layers->native_w; place_h = layers->native_h;
  }
  SnesDisplayViewport viewport;
  SnesDisplayAspect_ComputeViewport(
      place_w, place_h, drawable_width, drawable_height,
      SnesDisplayAspect_Clamp(g_config.display_aspect),
      g_config.ignore_aspect_ratio, g_tv && !g_tv_fill, &viewport);
  if (g_compute_viewport)
    g_compute_viewport(place_w, place_h,
                       drawable_width, drawable_height, &viewport);

  GlTextureWithSize image = g_texture;
  SnesHdGpuImage hd_image;
  bool enhanced = false;
  bool custom_hd = false;
  bool layered = false;
  if (layers && (keep || LayersCompose(layers))) {
    image = (GlTextureWithSize){g_l_out_tex ? g_l_out_tex : g_l_scene_tex, g_l_fbo_w, g_l_fbo_h};
    enhanced = layered = true;
    if (!keep) { g_l_last = *layers; g_l_last.layers = NULL; g_l_last.lut = NULL; g_l_last.count = 0; }
  }
  g_l_last_ok = layered;
  if (!enhanced && g_config.mode7.enabled && (g_hd_surface || g_hd_frame)) {
    if (!g_hd_tried) { g_hd_gpu = SnesHdGpuCreate(); g_hd_tried = true; }
    if (g_hd_gpu && g_hd_surface)
      custom_hd = enhanced = g_hd_surface(g_hd_gpu, g_config.mode7.scale,
          (unsigned)viewport.width, (unsigned)viewport.height,
          !g_config.linear_filtering && !g_glsl_shader, &hd_image) != 0;
    if (!enhanced && g_hd_frame) {
      enhanced = SnesHdGpuRender(g_hd_gpu, g_hd_frame, g_config.mode7.scale,
        (unsigned)viewport.width, (unsigned)viewport.height,
        !g_config.linear_filtering && !g_glsl_shader, 128u * 1024u * 1024u,
        (const uint32_t *)g_screen_buffer, g_draw_width * 4,
        g_hd_overlay, g_hd_overlay_pitch, &hd_image);
    }
    if (enhanced) image = (GlTextureWithSize){hd_image.texture, hd_image.width, hd_image.height};
  }
  if (g_hd_observer && !layered) g_hd_observer(g_config.mode7.scale,
      enhanced ? (hd_image.visible_samples ? g_config.mode7.scale : hd_image.width / (unsigned)g_draw_width) : 0);
  glActiveTexture(GL_TEXTURE0);
  glBindTexture(GL_TEXTURE_2D, enhanced ? image.gl_texture : g_texture.gl_texture);
  if (!enhanced) {
  if (g_draw_width == g_texture.width && g_draw_height == g_texture.height) {
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, g_draw_width, g_draw_height, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, g_screen_buffer);
  } else {
    g_texture.width = g_draw_width;
    g_texture.height = g_draw_height;
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, g_draw_width, g_draw_height, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, g_screen_buffer);
  }
    image = g_texture;
  }

  glClearColor(0.0f, 0.0f, 0.0f, 1.0f);
  glClear(GL_COLOR_BUFFER_BIT);

  if (g_glsl_shader == NULL) {
    int split = 0, view_vp[4] = {0, 0, 0, 0};       /* output lines below the split; the view's viewport */
    if (layered && layers->view_w > 0 && layers->view_h > 0) {
      /* part of the picture over the whole place: a bigger viewport, cut at the place */
      const double w = (double)viewport.width * layers->native_w / layers->view_w,
                   h = (double)viewport.height * layers->native_h / layers->view_h;
      const int below = layers->native_h - layers->view_y - layers->view_h;
      glEnable(GL_SCISSOR_TEST);
      glScissor(viewport.x, viewport.y, viewport.width, viewport.height);
      view_vp[0] = (int)(viewport.x - w * layers->view_x / layers->native_w + (viewport.x ? 0.5 : -0.5));
      view_vp[1] = (int)(viewport.y - h * below / layers->native_h + (viewport.y ? 0.5 : -0.5));
      view_vp[2] = (int)(w + 0.5); view_vp[3] = (int)(h + 0.5);
      glViewport(view_vp[0], view_vp[1], view_vp[2], view_vp[3]);
      if (layers->split_y > 0 && layers->split_y < layers->native_h)
        split = (int)((double)viewport.height * (layers->native_h - layers->split_y) / layers->native_h + 0.5);
    } else
      glViewport(viewport.x, viewport.y, viewport.width, viewport.height);
    glUseProgram(g_program);
    glUniform1i(glGetUniformLocation(g_program,"exactNearest"),enhanced && !g_config.linear_filtering && !g_smooth);
    glUniform4i(glGetUniformLocation(g_program,"nearestViewport"),viewport.x,viewport.y,viewport.width,viewport.height);
    int filter = (g_config.linear_filtering || g_smooth) && !g_tv ? GL_LINEAR : GL_NEAREST;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, filter);
    /* no colour of the opposite edge in the outermost pixels (linear filter, GL_REPEAT is the default) */
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glBindVertexArray(g_VAO);
    if (split) {                                      /* the lines above: the whole picture's width */
      glViewport(viewport.x, viewport.y, viewport.width, viewport.height);
      glScissor(viewport.x, viewport.y + split, viewport.width, viewport.height - split);
      glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
      glViewport(view_vp[0], view_vp[1], view_vp[2], view_vp[3]);
      glScissor(viewport.x, viewport.y, viewport.width, split);
    }
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_SCISSOR_TEST);
  } else {
    GlslShader_Render(g_glsl_shader, &image, viewport.x, viewport.y,
                      viewport.width, viewport.height);
  }

  /* A custom camera atlas already contains its title foregrounds. Retain the
   * common OSD as a transparent layer over it, including with display filters. */
  if (custom_hd && g_hd_overlay) {
    if (!g_hd_surface_osd) glGenTextures(1, &g_hd_surface_osd);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, g_hd_surface_osd);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, (GLint)(g_hd_overlay_pitch / 4));
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, g_draw_width, g_draw_height,
        0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, g_hd_overlay);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glViewport(viewport.x, viewport.y, viewport.width, viewport.height);
    glUseProgram(g_program); glUniform1i(glGetUniformLocation(g_program,"exactNearest"),0);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glBindVertexArray(g_VAO); glDrawArrays(GL_TRIANGLE_STRIP,0,4); glDisable(GL_BLEND);
  }

  if (keep) {
    SnesDisplayViewport vp;
    SnesDisplayAspect_ComputeViewport(g_draw_width / g_horizontal_scale, g_draw_height, drawable_width, drawable_height,
        SnesDisplayAspect_Clamp(g_config.display_aspect), g_config.ignore_aspect_ratio, g_tv && !g_tv_fill, &vp);
    if (g_compute_viewport)
      g_compute_viewport(g_draw_width / g_horizontal_scale, g_draw_height, drawable_width, drawable_height, &vp);
    if (!g_l_panel_tex) glGenTextures(1, &g_l_panel_tex);
    glActiveTexture(GL_TEXTURE0); glBindTexture(GL_TEXTURE_2D, g_l_panel_tex);
    const int panel_filter = (g_config.linear_filtering || g_smooth) && !g_tv ? GL_LINEAR : GL_NEAREST;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, panel_filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, panel_filter);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, g_draw_width, g_draw_height, 0, GL_BGRA, GL_UNSIGNED_INT_8_8_8_8_REV, g_screen_buffer);
    glViewport(vp.x, vp.y, vp.width, vp.height);
    glUseProgram(g_program);
    glUniform1i(glGetUniformLocation(g_program, "exactNearest"), 0);
    glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    glBindVertexArray(g_VAO); glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDisable(GL_BLEND);
  }

  if (g_capture_frame) {
    const uint32_t frame = g_capture_frame;
    g_capture_frame = 0;
    if (HeadlessCapture_FrameWanted(frame))
      CaptureBackBuffer(drawable_width, drawable_height, frame);
  }

  if (g_want_screenshot) {
    g_want_screenshot = false;
    SaveScreenshotBmp(drawable_width, drawable_height);
  }
  if (g_screenshot_flash_start_time >= 0.0) {
    double now = MonotonicSeconds();
    glViewport(0, 0, drawable_width, drawable_height);
    if (!DrawScreenshotFlash(now - g_screenshot_flash_start_time))
      g_screenshot_flash_start_time = -1.0;
  }

  SDL_GL_SwapWindow(g_window);
}

static const struct RendererFuncs kOpenGLRendererFuncs = {
  &OpenGLRenderer_Init,
  &OpenGLRenderer_Destroy,
  &OpenGLRenderer_GetOutputSize,
  &OpenGLRenderer_BeginDraw,
  &OpenGLRenderer_EndDraw,
  &OpenGLRenderer_Reconfigure,
};

void OpenGLRenderer_Create(struct RendererFuncs *funcs) {
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 3);
  SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 3);
  *funcs = kOpenGLRendererFuncs;
}
