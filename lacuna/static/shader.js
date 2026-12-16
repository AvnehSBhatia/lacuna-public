/* ShaderBackground, vanilla port of the 21st.dev Shader Builder components.
   Combined recipe: "Silk" flow pattern and palette, "Plasma" finish
   (vignette, soft blur, grain, drift). window.initShader(canvas, overrides)
   returns a cleanup function. Zero dependencies. */
(function () {
  "use strict";

  var VERT = "attribute vec2 a_position;\nvoid main(){ gl_Position = vec4(a_position, 0.0, 1.0); }";

  var FRAG = [
    "#ifdef GL_FRAGMENT_PRECISION_HIGH", "precision highp float;", "#else", "precision mediump float;", "#endif",
    "uniform vec3 u_colors[8];",
    "uniform vec4 u_scene;", "uniform vec4 u_shape;", "uniform vec4 u_surface;", "uniform vec4 u_finish;",
    "uniform vec4 u_transform;", "uniform vec4 u_space;", "uniform vec4 u_cursor;",
    "#define u_resolution u_scene.xy", "#define u_time u_scene.z", "#define u_colorCount u_scene.w",
    "#define u_scale u_shape.x", "#define u_intensity u_shape.y", "#define u_warp u_shape.w",
    "#define u_detail u_surface.x", "#define u_contrast u_surface.y", "#define u_brightness u_surface.z", "#define u_saturation u_surface.w",
    "#define u_hue u_finish.x", "#define u_vignette u_finish.y", "#define u_blur u_finish.z", "#define u_grain u_finish.w",
    "#ifdef GL_FRAGMENT_PRECISION_HIGH", "#define u_seed u_transform.x", "#else", "#define u_seed mod(u_transform.x, 31.0)", "#endif",
    "#define u_rotate u_transform.y", "#define u_drift u_transform.z", "#define u_oklab u_transform.w",
    "#define u_offset u_space.xy", "#define u_mouse u_space.zw",
    "#define u_cursorPresence u_cursor.x", "#define u_cursorEffect u_cursor.y", "#define u_cursorStrength u_cursor.z", "#define u_cursorRadius u_cursor.w",
    "float hash21(vec2 p){",
    "#ifndef GL_FRAGMENT_PRECISION_HIGH", "  p = mod(p, 31.0);", "#endif",
    "  p = fract(p * vec2(234.34, 435.345)); p += dot(p, p + 34.23); return fract(p.x * p.y); }",
    "float grainHash(vec2 p){ vec3 p3 = fract(vec3(p.xyx) * 0.1031); p3 += dot(p3, p3.yzx + 33.33); return fract((p3.x + p3.y) * p3.z); }",
    "float noise(vec2 p){ vec2 i = floor(p); vec2 f = fract(p); vec2 u = f * f * (3.0 - 2.0 * f);",
    "  return mix(mix(hash21(i), hash21(i + vec2(1.0, 0.0)), u.x), mix(hash21(i + vec2(0.0, 1.0)), hash21(i + vec2(1.0, 1.0)), u.x), u.y); }",
    "float fbm(vec2 p){ float v = 0.0; float a = 0.5;",
    "  for (int i = 0; i < 5; i++){ v += a * noise(p); p = p * 2.03 + vec2(17.0, 9.2); a *= 0.5; } return v; }",
    "vec3 mixColour(vec3 a, vec3 b, float t){ return mix(a, b, t); }",
    "vec3 palette(float x){ float n = max(u_colorCount - 1.0, 1.0); float f = clamp(x, 0.0, 1.0) * n; vec3 col = u_colors[0];",
    "  for (int i = 0; i < 7; i++){ if (float(i) < n) col = mixColour(col, u_colors[i + 1], smoothstep(0.0, 1.0, clamp(f - float(i), 0.0, 1.0))); } return col; }",
    "vec3 hueRotate(vec3 col, float a){",
    "  const mat3 toYIQ = mat3(0.299, 0.596, 0.211, 0.587, -0.274, -0.523, 0.114, -0.322, 0.312);",
    "  const mat3 toRGB = mat3(1.0, 1.0, 1.0, 0.956, -0.272, -1.106, 0.621, -0.647, 1.703);",
    "  vec3 yiq = toYIQ * col; float ca = cos(a), sa = sin(a);",
    "  yiq = vec3(yiq.x, yiq.y * ca - yiq.z * sa, yiq.y * sa + yiq.z * ca); return toRGB * yiq; }",
    "vec3 shade(vec2 uv, vec2 p, float t){",  /* Silk flow */
    "  vec2 q = p * 1.6; float amp = 0.25 + u_intensity * 0.85;",
    "  for (float i = 1.0; i < 5.0; i += 1.0){",
    "    q.x += amp / i * cos(i * 2.4 * q.y + t * 0.8 + u_seed);",
    "    q.y += amp / i * cos(i * 1.7 * q.x + t * 0.6); }",
    "  return palette(0.5 + 0.5 * sin(q.x + q.y)); }",
    "void main(){",
    "  vec2 uv = gl_FragCoord.xy / u_resolution.xy; vec2 screenUv = uv;",
    "  vec2 p = (gl_FragCoord.xy - 0.5 * u_resolution.xy) / min(u_resolution.x, u_resolution.y);",
    "  float cursorMask = 0.0;",
    "  if (u_cursorPresence > 0.001){",
    "    vec2 cursor = (0.5 * u_mouse * u_resolution.xy) / min(u_resolution.x, u_resolution.y);",
    "    vec2 cursorDelta = p - cursor;",
    "    if (u_cursorEffect < 0.5){ p += cursor * u_cursorPresence * u_cursorStrength * 0.55; }",
    "    else {",
    "      float cursorDistance = length(cursorDelta);",
    "      vec2 cursorDirection = cursorDelta / max(cursorDistance, 0.0001);",
    "      cursorMask = u_cursorPresence * (1.0 - smoothstep(0.0, u_cursorRadius, cursorDistance));",
    "      if (u_cursorEffect < 1.5){ p -= cursorDirection * cursorMask * u_cursorStrength * 0.24; }",
    "      else if (u_cursorEffect < 2.5){ float a = cursorMask * u_cursorStrength * 2.2; float cc = cos(a), cs = sin(a);",
    "        p = cursor + mat2(cc, -cs, cs, cc) * cursorDelta; }",
    "      else if (u_cursorEffect < 3.5){ float ripple = sin(cursorDistance / max(u_cursorRadius, 0.001) * 18.0 - u_time * 5.0);",
    "        p -= cursorDirection * ripple * cursorMask * u_cursorStrength * 0.07; } } }",
    "  uv = p * min(u_resolution.x, u_resolution.y) / u_resolution.xy + 0.5;",
    "  p *= u_scale;",
    "  if (abs(u_rotate) > 0.0001){ float cr = cos(u_rotate), sr = sin(u_rotate); p = mat2(cr, -sr, sr, cr) * p; }",
    "  p += u_offset;",
    "  if (u_drift > 0.0001) p += u_drift * vec2(sin(u_time * 0.31), cos(u_time * 0.23));",
    "  if (u_warp > 0.0) p += u_warp * (vec2(fbm(p * u_detail + u_seed), fbm(p * u_detail + vec2(5.2, 1.3))) - 0.5);",
    "  vec3 col;",
    "  if (u_blur > 0.0){ float e = u_blur; float pe = e * u_scale;",
    "    vec2 uvE = vec2(e) * min(u_resolution.x, u_resolution.y) / u_resolution.xy;",
    "    col  = shade(uv, p, u_time) * 0.36;",
    "    col += shade(uv + vec2(uvE.x, 0.0), p + vec2(pe, 0.0), u_time) * 0.16;",
    "    col += shade(uv - vec2(uvE.x, 0.0), p - vec2(pe, 0.0), u_time) * 0.16;",
    "    col += shade(uv + vec2(0.0, uvE.y), p + vec2(0.0, pe), u_time) * 0.16;",
    "    col += shade(uv - vec2(0.0, uvE.y), p - vec2(0.0, pe), u_time) * 0.16; }",
    "  else { col = shade(uv, p, u_time); }",
    "  if (abs(u_contrast - 1.0) > 0.0001) col = (col - 0.5) * u_contrast + 0.5;",
    "  if (abs(u_saturation - 1.0) > 0.0001){ float luma = dot(col, vec3(0.299, 0.587, 0.114)); col = mix(vec3(luma), col, u_saturation); }",
    "  if (abs(u_hue) > 0.0001) col = hueRotate(col, u_hue);",
    "  if (abs(u_brightness) > 0.0001) col += u_brightness;",
    "  if (u_vignette > 0.0001){ float vd = length(screenUv - 0.5) * 1.41421356;",
    "    col *= 1.0 - u_vignette * smoothstep(0.35, 1.0, vd); }",
    "  if (u_cursorPresence > 0.001 && u_cursorEffect > 3.5) col += (vec3(0.18) + col * 0.12) * cursorMask * u_cursorStrength;",
    "  if (u_grain > 0.0001) col += (grainHash(gl_FragCoord.xy + vec2(u_seed * 17.0, u_seed * 31.0)) - 0.5) * u_grain;",
    "  gl_FragColor = vec4(clamp(col, 0.0, 1.0), 1.0);",
    "}"
  ].join("\n");

  /* Silk palette (near-black, deep reds, warm cream) + Plasma finish. */
  var DEFAULTS = {
    colors: [
      [0.090, 0.090, 0.090], [0.510, 0.071, 0.071], [0.600, 0.059, 0.059],
      [1.0, 0.969, 0.898], [1.0, 0.969, 0.898], [1.0, 0.969, 0.898],
      [1.0, 0.969, 0.898], [1.0, 0.969, 0.898]
    ],
    colorCount: 4,
    scale: 1.5, intensity: 0.55, paramA: 0.5, warp: 0.0,
    detail: 2.4, contrast: 1.005, brightness: -0.04, saturation: 1.0,
    hue: 0.0, vignette: 0.61, blur: 0.016, grain: 0.12,
    seed: 1.0, rotate: 0.0, offsetX: 0.0, offsetY: 0.0, drift: 0.316,
    cursorEnabled: true, cursorEffect: 2.0, cursorStrength: 1.0, cursorRadius: 0.202,
    oklab: 0.0, timeScale: 0.6
  };

  window.initShader = function (canvas, overrides) {
    var U = Object.assign({}, DEFAULTS, overrides || {});
    var gl = canvas.getContext("webgl", { antialias: false });
    if (!gl) return function () {};

    function compile(type, src) {
      var sh = gl.createShader(type);
      gl.shaderSource(sh, src); gl.compileShader(sh);
      return sh;
    }
    var program = gl.createProgram();
    var vs = compile(gl.VERTEX_SHADER, VERT);
    var fs = compile(gl.FRAGMENT_SHADER, FRAG);
    gl.attachShader(program, vs); gl.attachShader(program, fs);
    gl.linkProgram(program); gl.deleteShader(vs); gl.deleteShader(fs);
    gl.useProgram(program);

    var buf = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, buf);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
    var loc = gl.getAttribLocation(program, "a_position");
    gl.enableVertexAttribArray(loc);
    gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);

    var uni = {};
    ["colors", "scene", "shape", "surface", "finish", "transform", "space", "cursor"].forEach(function (n) {
      uni[n] = gl.getUniformLocation(program, "u_" + n);
    });
    var flat = [];
    for (var i = 0; i < 8; i++) flat.push.apply(flat, U.colors[i] || U.colors[U.colors.length - 1]);
    gl.uniform3fv(uni.colors, new Float32Array(flat));
    gl.uniform4f(uni.shape, U.scale, U.intensity, U.paramA, U.warp);
    gl.uniform4f(uni.surface, U.detail, U.contrast, U.brightness, U.saturation);
    gl.uniform4f(uni.finish, U.hue, U.vignette, U.blur, U.grain);
    gl.uniform4f(uni.transform, U.seed, U.rotate, U.drift, U.oklab);
    gl.uniform4f(uni.cursor, 0, U.cursorEffect, U.cursorStrength, U.cursorRadius);

    var targetX = 0, targetY = 0, targetPresence = 0;
    var mouseX = 0, mouseY = 0, cursorPresence = 0;
    var pointerKnown = false, pcx = 0, pcy = 0;
    var bounds = canvas.getBoundingClientRect();
    var raf = 0, lastNow = null;
    var visible = document.visibilityState === "visible";
    var inView = true, disposed = false;
    var start = performance.now();
    var timeAnimated = Math.abs(U.timeScale) > 0.0001;

    function resizeCanvas() {
      var dpr = Math.min(window.devicePixelRatio || 1, 2);
      var rw = Math.max(1, Math.round(bounds.width * dpr));
      var rh = Math.max(1, Math.round(bounds.height * dpr));
      var ps = Math.min(1, Math.sqrt(2000000 / Math.max(1, rw * rh)));
      var w = Math.max(1, Math.round(rw * ps)), h = Math.max(1, Math.round(rh * ps));
      if (canvas.width !== w || canvas.height !== h) {
        canvas.width = w; canvas.height = h;
        gl.viewport(0, 0, w, h);
      }
    }
    function requestRender() {
      if (!disposed && visible && inView && raf === 0) raf = requestAnimationFrame(render);
    }
    function updatePointerTarget() {
      if (!pointerKnown || bounds.width === 0 || bounds.height === 0) return;
      var inside = pcx >= bounds.left && pcx <= bounds.right && pcy >= bounds.top && pcy <= bounds.bottom;
      if (!inside) { targetPresence = 0; requestRender(); return; }
      var nx = ((pcx - bounds.left) / bounds.width) * 2 - 1;
      var ny = -(((pcy - bounds.top) / bounds.height) * 2 - 1);
      if (targetPresence === 0 && cursorPresence < 0.01) { mouseX = nx; mouseY = ny; }
      targetX = nx; targetY = ny; targetPresence = 1;
      requestRender();
    }
    function onPointerMove(e) {
      pointerKnown = true; pcx = e.clientX; pcy = e.clientY;
      bounds = canvas.getBoundingClientRect();
      updatePointerTarget();
    }
    function onPointerLeave() { pointerKnown = false; targetPresence = 0; requestRender(); }
    function updateLayout() {
      bounds = canvas.getBoundingClientRect();
      resizeCanvas(); updatePointerTarget(); requestRender();
    }
    window.addEventListener("resize", updateLayout);
    if (U.cursorEnabled) {
      window.addEventListener("pointermove", onPointerMove, { passive: true });
      window.addEventListener("pointercancel", onPointerLeave);
      window.addEventListener("scroll", updateLayout, true);
      window.addEventListener("blur", onPointerLeave);
      document.documentElement.addEventListener("pointerleave", onPointerLeave);
    }
    var ro = new ResizeObserver(updateLayout); ro.observe(canvas);
    var io = new IntersectionObserver(function (entries) {
      inView = entries[0] ? entries[0].isIntersecting : true;
      if (inView) requestRender();
      else if (raf !== 0) { cancelAnimationFrame(raf); raf = 0; lastNow = null; }
    });
    io.observe(canvas);
    function onVis() {
      visible = document.visibilityState === "visible";
      if (visible) requestRender();
      else if (raf !== 0) { cancelAnimationFrame(raf); raf = 0; lastNow = null; }
    }
    document.addEventListener("visibilitychange", onVis);

    function render(now) {
      raf = 0;
      if (disposed || !visible || !inView) return;
      var dt = lastNow === null ? 0 : Math.min((now - lastNow) / 1000, 0.1);
      lastNow = now;
      var follow = 1 - Math.exp(-12 * dt);
      mouseX += (targetX - mouseX) * follow;
      mouseY += (targetY - mouseY) * follow;
      cursorPresence += (targetPresence - cursorPresence) * follow;
      resizeCanvas();
      gl.uniform4f(uni.scene, canvas.width, canvas.height, ((now - start) / 1000) * U.timeScale, U.colorCount);
      gl.uniform4f(uni.space, U.offsetX, U.offsetY, mouseX, mouseY);
      gl.uniform4f(uni.cursor, U.cursorEnabled ? cursorPresence : 0, U.cursorEffect, U.cursorStrength, U.cursorRadius);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      var settling = Math.abs(targetX - mouseX) > 0.001 || Math.abs(targetY - mouseY) > 0.001
        || Math.abs(targetPresence - cursorPresence) > 0.001;
      if (timeAnimated || settling) requestRender();
      else lastNow = null;
    }
    requestRender();

    return function cleanup() {
      disposed = true;
      cancelAnimationFrame(raf);
      ro.disconnect(); io.disconnect();
      document.removeEventListener("visibilitychange", onVis);
      window.removeEventListener("resize", updateLayout);
      if (U.cursorEnabled) {
        window.removeEventListener("pointermove", onPointerMove);
        window.removeEventListener("pointercancel", onPointerLeave);
        window.removeEventListener("scroll", updateLayout, true);
        window.removeEventListener("blur", onPointerLeave);
        document.documentElement.removeEventListener("pointerleave", onPointerLeave);
      }
      gl.deleteBuffer(buf); gl.deleteProgram(program);
      var ext = gl.getExtension("WEBGL_lose_context");
      if (ext) ext.loseContext();
      canvas.width = 1; canvas.height = 1;
    };
  };
})();
