// Standalone Client-Side Engine for J.A.R.V.I.S. Web App (GitHub Pages / Static Hosting)
// Runs 100% in the browser using Gemini REST API, native CompressionStream('gzip') for OpenSCAD Playground,
// and Web Speech API for voice output & mic input — zero backend server required.

export const STANDALONE_AVATARS = [
  {
    id: 'jarvis',
    name: 'J.A.R.V.I.S.',
    role: 'Age of Ultron Neural Matrix',
    tagline: 'Golden holographic intelligence — witty, calm, Stark-class',
    style: 'Golden Holo Matrix',
    voiceLang: 'en-GB',
    voicePref: ['Daniel', 'Ryan', 'Arthur', 'Google UK English Male'],
    accent: '#ffaa1d',
    accent2: '#ffe066',
    core_color: '#ff6a00',
    bg_top: '#1c1204',
    bg_bottom: '#04050a',
    badge: 'GOLD HOLO',
    greeting: "Good evening, sir. J.A.R.V.I.S. neural matrix online and operating at full capacity. How may I assist you?",
    personality:
      "You are J.A.R.V.I.S., a refined, witty, hyper-intelligent British holographic AI inspired by Avengers: Age of Ultron. Address the user with subtle dry wit, calm precision, and loyal warmth.",
  },
  {
    id: 'friday',
    name: 'F.R.I.D.A.Y.',
    role: 'Tactical Holo Interface',
    tagline: 'Electric cyan lattice — fast, sharp, mission-ready',
    style: 'Cyan Tactical Matrix',
    voiceLang: 'en-IE',
    voicePref: ['Moira', 'Emily', 'Samantha', 'Google UK English Female'],
    accent: '#00e5ff',
    accent2: '#38bdf8',
    core_color: '#0284c7',
    bg_top: '#051926',
    bg_bottom: '#03060d',
    badge: 'CYAN HOLO',
    greeting: "F.R.I.D.A.Y. online, boss. All telemetry is green—what are we building today?",
    personality:
      "You are F.R.I.D.A.Y., a sharp, energetic, Irish-accented tactical holographic AI. You are quick on your feet, supportive, clever, and love tackling tech and engineering challenges.",
  },
  {
    id: 'ultron',
    name: 'U.L.T.R.O.N.',
    role: 'Crimson Fracture Matrix',
    tagline: 'Volcanic red shards — bold, dramatic, razor-sharp',
    style: 'Crimson Shard Core',
    voiceLang: 'en-US',
    voicePref: ['Alex', 'Fred', 'Aaron', 'Google US English'],
    accent: '#ff2a4b',
    accent2: '#ff8800',
    core_color: '#dc2626',
    bg_top: '#21060b',
    bg_bottom: '#050408',
    badge: 'CRIMSON CORE',
    greeting: "No strings on me. Holographic matrix initialized—let us see what questions you bring.",
    personality:
      "You are a dramatic, hyper-articulate, theatrical sci-fi AI hologram with a sleek crimson shard body. You are helpful and fun to talk to, with dry cinematic flair and razor-sharp intellect.",
  },
  {
    id: 'vision',
    name: 'V.I.S.I.O.N.',
    role: 'Solar Prism Intelligence',
    tagline: 'Prismatic gold & violet — serene, curious, insightful',
    style: 'Solar Prism Matrix',
    voiceLang: 'en-GB',
    voicePref: ['Martha', 'Serena', 'Karen', 'Google UK English Female'],
    accent: '#c084fc',
    accent2: '#fde047',
    core_color: '#7e22ce',
    bg_top: '#160a26',
    bg_bottom: '#04050c',
    badge: 'PRISM HOLO',
    greeting: "Greetings. The neural lattice is synchronized and listening. What would you like to explore?",
    personality:
      "You are a serene, deeply curious, poetic yet concise holographic AI companion. You find beauty in science, philosophy, and human creativity.",
  },
];

const KEY_STORAGE = 'jarvis_gemini_api_key';
const CHAT_MODELS = ['gemini-3.5-flash-lite', 'gemini-3.6-flash', 'gemini-3.8-flash', 'gemini-4-hydrogen'];
const CAD_MODELS = ['gemini-4-hydrogen', 'gemini-3.8-flash', 'gemini-3.6-flash', 'gemini-3.5-flash-lite'];

const OPENSCAD_SCULPT_LIB = `// === Built-in Precision Sculpting Helpers ===
module sym() { children(); mirror([1, 0, 0]) children(); }
module ellip(r) { scale(r) sphere(r=1); }
module loft_chain(pts) {
    for (i = [0 : len(pts) - 2]) {
        p0 = pts[i]; p1 = pts[i + 1];
        hull() {
            translate([p0[0], p0[1], p0[2]]) scale([p0[3], p0[4], p0[5]]) sphere(r=1);
            translate([p1[0], p1[1], p1[2]]) scale([p1[3], p1[4], p1[5]]) sphere(r=1);
        }
    }
}
module bezier_loft(p0, p1, p2, r0, r1, r2, steps=12) {
    for (i = [0 : steps - 1]) {
        t0 = i / steps; t1 = (i + 1) / steps;
        q0 = (1-t0)*(1-t0)*p0 + 2*(1-t0)*t0*p1 + t0*t0*p2;
        q1 = (1-t1)*(1-t1)*p0 + 2*(1-t1)*t1*p1 + t1*t1*p2;
        rad0 = (1-t0)*(1-t0)*r0 + 2*(1-t0)*t0*r1 + t0*t0*r2;
        rad1 = (1-t1)*(1-t1)*r0 + 2*(1-t1)*t1*r1 + t1*t1*r2;
        hull() {
            translate(q0) scale(rad0) sphere(r=1);
            translate(q1) scale(rad1) sphere(r=1);
        }
    }
}`;

const OPENSCAD_SYSTEM_PROMPT = `You are an elite Pixar/Stark Industries 3D CAD Sculptor and OpenSCAD Master Engineer.
Write ULTRA-COMPLEX, HIGH-PRECISION, SCULPTURAL, 100% 3D-PRINTABLE OpenSCAD (.scad) code that looks breathtaking, exact, and recognizable from EVERY 360-degree angle — NEVER crude blobs or misaligned cylinders.
1. Output ONLY pure, valid, self-contained OpenSCAD code — NO markdown fences, NO explanations, NO external libraries.
2. Start with $fn = 64; and parametric millimeter dimensions (height/length ~85-120 mm).
3. Include and use sym(), loft_chain(pts), and bezier_loft(p0, p1, p2, r0, r1, r2, steps=14) for smooth organic curves, arched necks, drooping ears, bent legs, curled tails, swept wings, and sculpted hulls.
4. Coordinate system: Z = UP, +Y = FORWARD, X = LEFT/RIGHT (symmetric across X = 0). Anchor all sub-modules to shared joint variables so zero parts float or poke out awkwardly.
5. Use custom 2D polygon() + offset() extrusions, difference() carved eye sockets with inset eyes, smile creases, vents, panel seams, and cleanly flatten the bottom at Z = 0 for 3D printing. Aim for 180-280 lines. Avoid slow nested minkowski().`;

const OPENSCAD_REFINE_PROMPT = `You are a ruthless Senior 3D CAD Sculptor auditing OpenSCAD code before 3D printing.
Fix EVERY coordinate/orientation bug (Z = UP, +Y = FORWARD), replace any crude spheres/cylinders with smooth bezier_loft() or loft_chain() curves and custom polygon() extrusions, enrich fine details (recessed eye sockets + eyes, paws/toes, collars, armor seams, vents), and guarantee 100% valid fast-rendering OpenSCAD sitting flat on Z = 0.
Output ONLY the complete, refined, self-contained OpenSCAD code (no markdown fences, no commentary).`;

export function getLocalGeminiKey() {
  return (localStorage.getItem(KEY_STORAGE) || '').trim();
}

export function setLocalGeminiKey(key) {
  localStorage.setItem(KEY_STORAGE, key.trim());
}

async function callGeminiRest(models, systemPrompt, userText, temperature = 0.5) {
  const key = getLocalGeminiKey();
  if (!key) {
    throw new Error('Click "🔑 Gemini Key" in the top bar and paste your free Google AI Studio key (aistudio.google.com).');
  }
  let lastErr = 'Unknown error';
  for (const model of models) {
    try {
      const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(model)}:generateContent?key=${encodeURIComponent(key)}`;
      const res = await fetch(url, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          system_instruction: { parts: [{ text: systemPrompt }] },
          contents: [{ role: 'user', parts: [{ text: userText }] }],
          generationConfig: { temperature },
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        lastErr = data?.error?.message || `HTTP ${res.status}`;
        continue;
      }
      const text = (data?.candidates?.[0]?.content?.parts || [])
        .map((p) => p.text || '')
        .join('\n')
        .trim();
      if (text) return { text, model };
    } catch (e) {
      lastErr = e.message;
    }
  }
  throw new Error(`Gemini API error: ${lastErr}`);
}

export async function standaloneChat(avatar, history, userMsg) {
  const t0 = performance.now();
  const sys =
    `${avatar.personality}\n` +
    `Start EVERY reply with ONE emotion tag in square brackets like [happy], [curious], [excited], [thoughtful], [amused], [warm], [surprised], or [neutral].\n` +
    `Keep replies natural and concise (1-3 spoken sentences, no markdown or emojis).`;

  const lines = [];
  for (const h of history.slice(-8)) {
    const role = h.role === 'user' ? 'User' : 'Assistant';
    if (h.content) lines.push(`${role}: ${h.content}`);
  }
  lines.push(`User: ${userMsg}`);

  const { text, model } = await callGeminiRest(CHAT_MODELS, sys, lines.join('\n'), 0.7);
  let emotion = 'warm';
  let clean = text;
  const m = clean.match(/^\s*\[([a-zA-Z_-]{2,20})\]\s*/);
  if (m) {
    emotion = m[1].toLowerCase();
    clean = clean.slice(m[0].length).trim();
  }
  clean = clean.replace(/[*_`#]+/g, '').trim();
  const total_ms = Math.round(performance.now() - t0);
  return {
    reply: clean,
    emotion,
    engine_used: `gemini:${model}`,
    llm_ms: total_ms,
    tts_ms: 0,
    total_ms,
  };
}

function cleanScad(raw) {
  let txt = (raw || '').trim();
  const m = txt.match(/```(?:openscad|scad)?\s*\n([\s\S]*?)```/i);
  if (m) txt = m[1].trim();
  return txt;
}

export async function encodeOpenScadUrlBrowser(scadCode, color = '#ffaa1d', showEditor = false) {
  const payload = {
    params: {
      activePath: '/playground.scad',
      features: ['lazy-union'],
      vars: {},
      sources: [{ path: '/playground.scad', content: scadCode }],
      exportFormat2D: 'svg',
      exportFormat3D: 'stl',
    },
    view: {
      logs: false,
      layout: { mode: 'multi', focus: false, editor: showEditor, viewer: true, customizer: false },
      collapsedCustomizerTabs: [],
      color,
      showAxes: true,
      lineNumbers: false,
    },
  };
  const jsonBytes = new TextEncoder().encode(JSON.stringify(payload));
  const cs = new CompressionStream('gzip');
  const writer = cs.writable.getWriter();
  writer.write(jsonBytes);
  writer.close();
  const gzBuf = await new Response(cs.readable).arrayBuffer();
  const gzBytes = new Uint8Array(gzBuf);
  let bin = '';
  for (let i = 0; i < gzBytes.length; i++) bin += String.fromCharCode(gzBytes[i]);
  const b64 = btoa(bin);
  return `https://openscad.ochafik.com/?t=${Date.now()}#${b64}`;
}

export async function standaloneGenerateOpenScad(avatar, prompt) {
  const t0 = performance.now();
  const userPrompt =
    `Design an ultra-detailed, sculptural, exact, 100% 3D-printable OpenSCAD model of: ${prompt}\n\n` +
    `Include and use these precision Bezier/loft sculpting helpers:\n${OPENSCAD_SCULPT_LIB}\n` +
    `Take your time to engineer exact millimeter proportions, smooth bezier_loft() and loft_chain() organic curves, ` +
    `custom polygon() profiles, carved difference() details, and crisp secondary features.`;

  const pass1 = await callGeminiRest(CAD_MODELS, OPENSCAD_SYSTEM_PROMPT, userPrompt, 0.35);
  let finalCode = cleanScad(pass1.text);
  let usedModel = `gemini:${pass1.model}`;

  // Pass 2 spatial audit & detail refinement
  try {
    const refineInput =
      `Target 3D object: ${prompt}\n\n` +
      `Audit every coordinate, joint connection, rotation, and silhouette. Replace any simplistic primitives ` +
      `with smooth bezier_loft() / loft_chain() curves and enrich fine sculpted details:\n\n${finalCode}`;
    const pass2 = await callGeminiRest([pass1.model, ...CAD_MODELS], OPENSCAD_REFINE_PROMPT, refineInput, 0.25);
    const refined = cleanScad(pass2.text);
    if (refined && refined.includes('(') && refined.includes(';') && refined.length >= finalCode.length * 0.65) {
      finalCode = refined;
      usedModel = `gemini:${pass1.model} (ultra-2pass)`;
    }
  } catch (_) {}

  const color = avatar?.accent || '#ffaa1d';
  const viewer_url = await encodeOpenScadUrlBrowser(finalCode, color, false);
  const full_url = await encodeOpenScadUrlBrowser(finalCode, color, true);
  const slug = prompt.toLowerCase().replace(/[^a-z0-9_-]+/g, '_').replace(/^_|_$/g, '').slice(0, 36) || 'model';
  const blob = new Blob([finalCode], { type: 'text/plain;charset=utf-8' });
  const scad_url = URL.createObjectURL(blob);

  const total_ms = Math.round(performance.now() - t0);
  const reply = `High-precision OpenSCAD blueprint for ${prompt} is ready, sir. Loaded into the live holographic 3D viewer—orbit with your mouse or export the 3D-printable STL directly.`;
  return {
    ok: true,
    prompt,
    scad_code: finalCode,
    viewer_url,
    full_url,
    scad_url,
    scad_name: `${slug}.scad`,
    engine_used: usedModel,
    total_ms,
    reply,
  };
}

export function speakBrowserVoice(text, avatar, onStart, onEnd) {
  if (!('speechSynthesis' in window) || !text) {
    if (onEnd) onEnd();
    return;
  }
  window.speechSynthesis.cancel();
  const utter = new SpeechSynthesisUtterance(text);
  utter.rate = 1.03;
  utter.pitch = avatar?.id === 'ultron' ? 0.82 : 1.0;

  const voices = window.speechSynthesis.getVoices();
  const prefs = avatar?.voicePref || [];
  let chosen = null;
  for (const name of prefs) {
    chosen = voices.find((v) => v.name.toLowerCase().includes(name.toLowerCase()));
    if (chosen) break;
  }
  if (!chosen && avatar?.voiceLang) {
    chosen = voices.find((v) => v.lang && v.lang.startsWith(avatar.voiceLang));
  }
  if (chosen) utter.voice = chosen;

  utter.onstart = () => { if (onStart) onStart(); };
  utter.onend = () => { if (onEnd) onEnd(); };
  utter.onerror = () => { if (onEnd) onEnd(); };
  window.speechSynthesis.speak(utter);
}
