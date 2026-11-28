// SmartText AI visual effects ("Ink & Highlighter").
// Runs inside a zero-height Streamlit component iframe and draws into the
// parent page (same origin): ink-wash background with ruled notebook lines,
// a blinking text caret that follows the pointer, a soft highlighter glow on
// panels, and a trail of Latin and Urdu letters.
(function () {
  const P = window.parent, d = P.document;
  if (!d || P.__smarttextFx) return;
  P.__smarttextFx = true;

  // ---------- living background ----------
  const bg = d.createElement("div");
  bg.className = "st-bg"; bg.setAttribute("aria-hidden", "true");
  bg.innerHTML = '<div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div><div class="blob b4"></div>' +
    '<div class="ruled"></div>' +
    '<svg class="marks" viewBox="0 0 1200 800" preserveAspectRatio="xMidYMid slice">' +
    '<text x="70" y="250" font-size="300">“</text><text x="1010" y="760" font-size="300">”</text>' +
    '<text x="880" y="230" font-size="150">Aa</text><text x="210" y="700" font-size="150">ع</text></svg><div class="grain"></div>';
  d.body.prepend(bg);

  const reduce = P.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const fine = P.matchMedia("(pointer: fine)").matches;

  // parallax for the blobs
  let px = 0, py = 0;
  P.addEventListener("pointermove", (e) => {
    const nx = e.clientX / P.innerWidth - .5, ny = e.clientY / P.innerHeight - .5;
    if (Math.abs(nx - px) + Math.abs(ny - py) > .02) {
      px = nx; py = ny;
      bg.style.setProperty("--px", px.toFixed(3)); bg.style.setProperty("--py", py.toFixed(3));
    }
  }, { passive: true });

  // ---------- glass specular highlight ----------
  const GLASS = '[class*="st-key-glass"], .st-nav, .fact';
  let gx = -999, gy = -999, gRaf = 0;
  function glow() {
    gRaf = 0;
    d.querySelectorAll(GLASS).forEach((el) => {
      const r = el.getBoundingClientRect();
      const inside = gx > r.left - 80 && gx < r.right + 80 && gy > r.top - 80 && gy < r.bottom + 80;
      if (inside !== el._on) { el._on = inside; el.style.setProperty("--glow", inside ? 1 : 0); }
      if (inside) { el.style.setProperty("--mx", Math.round(gx - r.left) + "px"); el.style.setProperty("--my", Math.round(gy - r.top) + "px"); }
    });
  }
  P.addEventListener("pointermove", (e) => { gx = e.clientX; gy = e.clientY; if (!gRaf) gRaf = P.requestAnimationFrame(glow); }, { passive: true });

  if (reduce) return;

  // ---------- cursor ring + glyph trail ----------
  const cv = d.createElement("canvas"); cv.id = "st-flora"; cv.setAttribute("aria-hidden", "true");
  const ring = d.createElement("div"); ring.id = "st-ring"; ring.setAttribute("aria-hidden", "true");
  d.body.append(cv, ring);
  const ctx = cv.getContext("2d");
  let W = 0, H = 0, DPR = 1;
  function size() { DPR = Math.min(2, P.devicePixelRatio || 1); W = P.innerWidth; H = P.innerHeight; cv.width = W * DPR; cv.height = H * DPR; cv.style.width = W + "px"; cv.style.height = H + "px"; ctx.setTransform(DPR, 0, 0, DPR, 0, 0); }
  size(); P.addEventListener("resize", size);

  // Latin, Urdu and punctuation glyphs: the "leaves" of a text app
  const GLYPHS = ["a", "e", "s", "t", "A", "N", "#", "@", "&", "?", "“", "”", "¶", "ا", "ب", "ت", "س", "م", "ن", "ی", "✦"];
  const COLS = ["#facc15", "#fde68a", "#a5b4fc", "#818cf8", "#e0e7ff"];
  const bits = [];
  function bit(x, y, power = 1) {
    bits.push({ x, y, vx: (Math.random() - .5) * 1.2 * power, vy: (Math.random() - .8) * 1.4 * power,
      r: (Math.random() - .5) * .8, vr: (Math.random() - .5) * .06, s: 10 + Math.random() * 7 * power,
      life: 0, max: 60 + Math.random() * 45, g: GLYPHS[(Math.random() * GLYPHS.length) | 0],
      c: COLS[(Math.random() * COLS.length) | 0], sway: Math.random() * 6 });
    if (bits.length > 120) bits.shift();
    kick();
  }
  function draw(p, a) {
    ctx.save(); ctx.translate(p.x, p.y); ctx.rotate(p.r); ctx.globalAlpha = a;
    ctx.font = `600 ${p.s.toFixed(1)}px Fraunces, Georgia, "Noto Nastaliq Urdu", serif`;
    ctx.textAlign = "center"; ctx.textBaseline = "middle";
    ctx.shadowColor = p.c; ctx.shadowBlur = 6; ctx.fillStyle = p.c; ctx.fillText(p.g, 0, 0);
    ctx.restore();
  }

  let lx = -1, ly = -1, rx = -100, ry = -100, mx = -100, my = -100;
  let running = false, prev = 0, painted = false;
  function kick() { if (!running && !d.hidden) { running = true; prev = P.performance.now(); P.requestAnimationFrame(loop); } }
  function loop(now) {
    const dt = Math.min(3, (now - prev) / 16.667); prev = now;
    if (painted) { ctx.clearRect(0, 0, W, H); painted = false; }
    for (let i = bits.length - 1; i >= 0; i--) {
      const p = bits[i];
      p.life += dt; p.vy += .03 * dt; const damp = Math.pow(.985, dt); p.vx *= damp; p.vy *= damp;
      p.x += (p.vx + Math.sin((p.life + p.sway * 10) / 12) * .35) * dt; p.y += p.vy * dt; p.r += p.vr * dt;
      const a = p.life < 8 ? p.life / 8 : Math.max(0, 1 - (p.life - 8) / (p.max - 8));
      if (a <= 0) { bits.splice(i, 1); continue; }
      draw(p, a * .85); painted = true;
    }
    let ringMoving = false;
    if (fine) {
      const k = 1 - Math.pow(.8, dt);
      rx += (mx - rx) * k; ry += (my - ry) * k;
      ringMoving = Math.abs(mx - rx) > .3 || Math.abs(my - ry) > .3;
      ring.style.transform = `translate3d(${rx.toFixed(1)}px, ${ry.toFixed(1)}px, 0)`;
    }
    if (painted || ringMoving || bits.length) P.requestAnimationFrame(loop); else running = false;
  }

  P.addEventListener("pointermove", (e) => {
    mx = e.clientX; my = e.clientY;
    if (e.pointerType !== "mouse") return;
    ring.classList.add("on");
    if (lx < 0 || Math.hypot(mx - lx, my - ly) > 26) { bit(mx, my); lx = mx; ly = my; }
    kick();
  }, { passive: true });
  P.addEventListener("pointerdown", (e) => {
    ring.classList.add("press");
    for (let i = 0; i < 7; i++) bit(e.clientX + (Math.random() - .5) * 24, e.clientY + (Math.random() - .5) * 16, 2);
  });
  P.addEventListener("pointerup", () => ring.classList.remove("press"));
  d.addEventListener("mouseleave", () => ring.classList.remove("on"));
  d.addEventListener("pointerover", (e) => {
    ring.classList.toggle("hover", !!(e.target.closest && e.target.closest('button, a, label, [role="tab"], [role="option"], input, textarea, [data-baseweb="select"]')));
  });
  d.addEventListener("visibilitychange", () => { if (!d.hidden) kick(); });
})();
