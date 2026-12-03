import * as THREE from 'three';
import { OrbitControls } from 'three/addons/OrbitControls.js';
import {
  STANDALONE_AVATARS,
  getLocalGeminiKey,
  setLocalGeminiKey,
  standaloneChat,
  standaloneGenerateOpenScad,
  speakBrowserVoice,
} from './standalone_engine.js';

// ---------------- App State ----------------
let isStandaloneMode = false;
let avatars = [];
let currentAvatar = null;
let engineMode = 'gemini';
let voiceEnabled = true;
let chatHistory = [];
let isSending = false;
let isThinking = false;
let hasGeminiKey = false;

// 3D Model Forge State
let viewMode = 'shards'; // 'shards' | 'model'
let isBuildingModel = false;
let modelAutoSpin = true;
let printViewMode = false; // false = Hologram shader, true = Solid 3D-Print preview
let userDragging = false;
let holoVisibility = 1.0; // 1 = floating shards visible, 0 = 3D model mode
let sculptedMesh = null;
let sculptedWire = null;

// ---------------- Audio & Reactive FFT State ----------------
let audioCtx = null;
let analyser = null;
let freqData = null;
let currentSource = null;
let isSpeaking = false;
let currentEmotion = 'online';

// Mic capture state
let isRecording = false;
let micStream = null;
let micAudioCtx = null;
let micProcessor = null;
let micChunks = [];

// ---------------- Three.js Hologram Scene ----------------
const canvas = document.getElementById('avatar-canvas');
const renderer = new THREE.WebGLRenderer({
  canvas,
  antialias: true,
  alpha: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.25;

const scene = new THREE.Scene();

const camera = new THREE.PerspectiveCamera(42, window.innerWidth / window.innerHeight, 0.1, 60);
const stageOffsetX = window.innerWidth > 1050 ? 0.55 : 0.0;
camera.position.set(stageOffsetX, 0.55, 5.2);

const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true;
controls.dampingFactor = 0.06;
controls.enablePan = true;
controls.minDistance = 1.8;
controls.maxDistance = 11.0;
controls.target.set(stageOffsetX, 0.05, 0);
controls.addEventListener('start', () => { userDragging = true; });
controls.addEventListener('end', () => { userDragging = false; });

// Root groups
const holoGroup = new THREE.Group();
scene.add(holoGroup);

const modelRoot = new THREE.Group();
scene.add(modelRoot);

const modelGroup = new THREE.Group();
modelRoot.add(modelGroup);

// Studio lights for Solid 3D-Print Preview mode
const printHemi = new THREE.HemisphereLight(0xfff4e0, 0x1d2438, 0.9);
scene.add(printHemi);
const printKey = new THREE.DirectionalLight(0xffffff, 1.65);
printKey.position.set(2.5, 3.8, 3.0);
scene.add(printKey);
const printFill = new THREE.DirectionalLight(0x93c5fd, 0.75);
printFill.position.set(-2.5, 1.5, -2.0);
scene.add(printFill);

const printSolidMat = new THREE.MeshStandardMaterial({
  color: 0xd8dee9,
  roughness: 0.36,
  metalness: 0.14,
});

// Dynamic colors (updated smoothly per hologram avatar)
const cAccent = new THREE.Color('#ffaa1d');
const cAccent2 = new THREE.Color('#ffe066');
const cCore = new THREE.Color('#ff6a00');
const targetAccent = new THREE.Color('#ffaa1d');
const targetAccent2 = new THREE.Color('#ffe066');
const targetCore = new THREE.Color('#ff6a00');

// ---------------- Shared Hologram Shader Uniforms for Generated 3D Models ----------------
const modelHoloUniforms = {
  uTime: { value: 0 },
  uEnergy: { value: 0 },
  uColorA: { value: cAccent.clone() },
  uColorB: { value: cAccent2.clone() },
};

const modelEdgeMat = new THREE.LineBasicMaterial({
  color: cAccent2,
  transparent: true,
  opacity: 0.78,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});

const modelEdgeBrightMat = new THREE.LineBasicMaterial({
  color: 0xffffff,
  transparent: true,
  opacity: 0.92,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});

function createModelHoloMaterial(bright = false) {
  return new THREE.ShaderMaterial({
    uniforms: {
      uTime: modelHoloUniforms.uTime,
      uEnergy: modelHoloUniforms.uEnergy,
      uColorA: modelHoloUniforms.uColorA,
      uColorB: modelHoloUniforms.uColorB,
      uBright: { value: bright ? 1.0 : 0.0 },
    },
    transparent: true,
    side: THREE.DoubleSide,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    vertexShader: `
      varying vec3 vNormal;
      varying vec3 vViewPos;
      varying vec3 vWorldPos;
      void main() {
        vec4 wp = modelMatrix * vec4(position, 1.0);
        vWorldPos = wp.xyz;
        vec4 mv = viewMatrix * wp;
        vViewPos = -mv.xyz;
        vNormal = normalize(normalMatrix * normal);
        gl_Position = projectionMatrix * mv;
      }
    `,
    fragmentShader: `
      uniform float uTime;
      uniform float uEnergy;
      uniform vec3 uColorA;
      uniform vec3 uColorB;
      uniform float uBright;
      varying vec3 vNormal;
      varying vec3 vViewPos;
      varying vec3 vWorldPos;
      void main() {
        vec3 vd = normalize(vViewPos);
        float fresnel = pow(1.0 - abs(dot(normalize(vNormal), vd)), 1.9);
        float scan = 0.78 + 0.22 * sin(vWorldPos.y * 28.0 - uTime * 5.5);
        float flicker = 0.96 + 0.04 * sin(uTime * 19.0 + vWorldPos.x * 7.0);
        vec3 baseCol = mix(uColorA, uColorB, clamp(fresnel * 0.85 + uBright * 0.55, 0.0, 1.0));
        if (uBright > 0.5) baseCol = mix(baseCol, vec3(1.0), 0.32);
        float alpha = clamp((0.18 + fresnel * 0.68 + uBright * 0.22 + uEnergy * 0.14) * scan * flicker, 0.08, 0.92);
        gl_FragColor = vec4(baseCol * (1.05 + uBright * 0.45 + uEnergy * 0.35), alpha);
      }
    `,
  });
}

// Holographic Laser Scanner Ring (sweeps vertically while assembling 3D model)
const scanRingMat = new THREE.MeshBasicMaterial({
  color: cAccent2,
  transparent: true,
  opacity: 0.0,
  side: THREE.DoubleSide,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const scanRing = new THREE.Mesh(new THREE.RingGeometry(1.45, 1.54, 64), scanRingMat);
scanRing.rotation.x = -Math.PI / 2;
scene.add(scanRing);

// ---------------- 1. Volumetric Holographic Fresnel Core (J.A.R.V.I.S.) ----------------
const coreUniforms = {
  uTime: { value: 0 },
  uEnergy: { value: 0 },
  uColorA: { value: cCore.clone() },
  uColorB: { value: cAccent2.clone() },
};

const coreMat = new THREE.ShaderMaterial({
  uniforms: coreUniforms,
  transparent: true,
  depthWrite: false,
  blending: THREE.AdditiveBlending,
  vertexShader: `
    uniform float uTime;
    uniform float uEnergy;
    varying vec3 vNormal;
    varying vec3 vViewPos;
    varying float vDisp;
    void main() {
      vec3 p = position;
      float wave = sin(p.x * 5.0 + uTime * 2.8) * cos(p.y * 5.0 - uTime * 2.2) * sin(p.z * 5.0 + uTime * 1.9);
      float disp = wave * (0.045 + uEnergy * 0.16);
      p += normal * disp;
      vDisp = disp;
      vec4 mvPos = modelViewMatrix * vec4(p, 1.0);
      vViewPos = -mvPos.xyz;
      vNormal = normalize(normalMatrix * normal);
      gl_Position = projectionMatrix * mvPos;
    }
  `,
  fragmentShader: `
    uniform float uTime;
    uniform float uEnergy;
    uniform vec3 uColorA;
    uniform vec3 uColorB;
    varying vec3 vNormal;
    varying vec3 vViewPos;
    varying float vDisp;
    void main() {
      vec3 viewDir = normalize(vViewPos);
      float fresnel = pow(1.0 - abs(dot(normalize(vNormal), viewDir)), 2.2);
      float scan = 0.85 + 0.15 * sin(gl_FragCoord.y * 0.65 - uTime * 7.0);
      vec3 col = mix(uColorA, uColorB, clamp(fresnel + vDisp * 3.5 + uEnergy * 0.45, 0.0, 1.0));
      float alpha = clamp((0.26 + fresnel * 0.85 + uEnergy * 0.32) * scan, 0.0, 0.95);
      gl_FragColor = vec4(col * (1.15 + uEnergy * 0.7), alpha);
    }
  `,
});

const innerCore = new THREE.Mesh(new THREE.IcosahedronGeometry(0.46, 4), coreMat);
holoGroup.add(innerCore);

const coreWireMat = new THREE.MeshBasicMaterial({
  color: cAccent2,
  wireframe: true,
  transparent: true,
  opacity: 0.42,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const coreWire = new THREE.Mesh(new THREE.IcosahedronGeometry(0.62, 2), coreWireMat);
holoGroup.add(coreWire);

// ---------------- 2. 160 Floating Holographic Shards ----------------
const SHARD_COUNT = 160;
const shardGeo = new THREE.OctahedronGeometry(0.068, 0);
shardGeo.scale(1.35, 0.42, 1.0);
const shardMat = new THREE.MeshBasicMaterial({
  color: 0xffffff,
  transparent: true,
  opacity: 0.82,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const shardMesh = new THREE.InstancedMesh(shardGeo, shardMat, SHARD_COUNT);
holoGroup.add(shardMesh);

const shardData = [];
for (let i = 0; i < SHARD_COUNT; i++) {
  const phi = Math.acos(1 - (2 * (i + 0.5)) / SHARD_COUNT);
  const theta = Math.PI * (1 + Math.sqrt(5)) * i;
  const baseRadius = 0.95 + (i % 5) * 0.18 + Math.random() * 0.14;
  shardData.push({
    phi,
    theta,
    baseRadius,
    orbitSpeed: (0.14 + Math.random() * 0.28) * (i % 2 === 0 ? 1 : -1),
    bobPhase: Math.random() * Math.PI * 2,
    bobAmp: 0.04 + Math.random() * 0.07,
    spinSpeed: (Math.random() - 0.5) * 2.2,
    baseScale: 0.55 + Math.random() * 0.95,
    freqBin: Math.floor((i / SHARD_COUNT) * 64),
    isBright: i % 4 === 0,
  });
}

// ---------------- 3. 90 Floating Neural Nodes + Synaptic Web ----------------
const NODE_COUNT = 90;
const nodeGeo = new THREE.OctahedronGeometry(0.032, 0);
const nodeMat = new THREE.MeshBasicMaterial({
  color: 0xffffff,
  transparent: true,
  opacity: 0.92,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const nodeMesh = new THREE.InstancedMesh(nodeGeo, nodeMat, NODE_COUNT);
holoGroup.add(nodeMesh);

const nodeData = [];
const nodePositions = [];
for (let i = 0; i < NODE_COUNT; i++) {
  const phi = Math.acos(1 - (2 * (i + 0.5)) / NODE_COUNT);
  const theta = Math.PI * (1 + Math.sqrt(5)) * i * 1.3;
  const r = 0.68 + (i % 4) * 0.19;
  nodeData.push({
    phi,
    theta,
    r,
    speed: (0.2 + Math.random() * 0.25) * (i % 2 === 0 ? 1 : -1),
    phase: Math.random() * Math.PI * 2,
    freqBin: Math.floor((i / NODE_COUNT) * 48),
  });
  nodePositions.push(new THREE.Vector3());
}

const synapsePairs = [];
{
  const tmpPos = nodeData.map((nd) => new THREE.Vector3(
    nd.r * Math.sin(nd.phi) * Math.cos(nd.theta),
    nd.r * Math.cos(nd.phi),
    nd.r * Math.sin(nd.phi) * Math.sin(nd.theta)
  ));
  for (let i = 0; i < NODE_COUNT; i++) {
    const dists = [];
    for (let j = i + 1; j < NODE_COUNT; j++) dists.push({ j, d: tmpPos[i].distanceTo(tmpPos[j]) });
    dists.sort((a, b) => a.d - b.d);
    for (let k = 0; k < 3 && k < dists.length; k++) {
      if (dists[k].d < 0.85) synapsePairs.push([i, dists[k].j]);
    }
  }
}

const synPosArr = new Float32Array(synapsePairs.length * 6);
const synGeo = new THREE.BufferGeometry();
synGeo.setAttribute('position', new THREE.BufferAttribute(synPosArr, 3));
const synMat = new THREE.LineBasicMaterial({
  color: cAccent,
  transparent: true,
  opacity: 0.36,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const synapseLines = new THREE.LineSegments(synGeo, synMat);
holoGroup.add(synapseLines);

// ---------------- 4. Segmented Stark HUD Gyro Rings ----------------
const hudRings = [];
function createSegmentedRing(radius, thickness, segments, gapRatio, tiltX, tiltZ, speed, opacity) {
  const group = new THREE.Group();
  const step = (Math.PI * 2) / segments;
  const arcLen = step * (1 - gapRatio);
  const mat = new THREE.MeshBasicMaterial({
    color: cAccent,
    transparent: true,
    opacity,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    depthWrite: false,
  });
  for (let i = 0; i < segments; i++) {
    const segGeo = new THREE.RingGeometry(radius, radius + thickness, 16, 1, i * step, arcLen);
    group.add(new THREE.Mesh(segGeo, mat));
  }
  group.rotation.x = tiltX;
  group.rotation.z = tiltZ;
  holoGroup.add(group);
  hudRings.push({ group, mat, baseTiltX: tiltX, baseTiltZ: tiltZ, speed, baseOpacity: opacity });
}

createSegmentedRing(1.36, 0.016, 4, 0.22, Math.PI * 0.42, 0.2, 0.38, 0.58);
createSegmentedRing(1.52, 0.010, 12, 0.38, -Math.PI * 0.34, -0.35, -0.26, 0.42);
createSegmentedRing(1.68, 0.022, 3, 0.45, Math.PI * 0.18, 0.65, 0.19, 0.48);
createSegmentedRing(1.86, 0.008, 36, 0.55, Math.PI * 0.5, 0.0, -0.14, 0.35);
createSegmentedRing(1.18, 0.012, 6, 0.32, -Math.PI * 0.52, 0.45, 0.52, 0.5);
createSegmentedRing(2.05, 0.007, 8, 0.62, Math.PI * 0.28, -0.5, 0.11, 0.28);

// ---------------- 5. Holographic Projector Base & Rising Sparks (Always Visible!) ----------------
const emitterGroup = new THREE.Group();
emitterGroup.position.y = -2.0;
scene.add(emitterGroup);

const emitRing1 = new THREE.Mesh(
  new THREE.RingGeometry(0.7, 0.77, 64),
  new THREE.MeshBasicMaterial({ color: cAccent, transparent: true, opacity: 0.45, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
);
emitRing1.rotation.x = -Math.PI / 2;
emitterGroup.add(emitRing1);

const emitRing2 = new THREE.Mesh(
  new THREE.RingGeometry(1.35, 1.38, 64),
  new THREE.MeshBasicMaterial({ color: cAccent2, transparent: true, opacity: 0.24, side: THREE.DoubleSide, blending: THREE.AdditiveBlending, depthWrite: false })
);
emitRing2.rotation.x = -Math.PI / 2;
emitterGroup.add(emitRing2);

const coneGeo = new THREE.CylinderGeometry(1.75, 0.7, 2.2, 48, 1, true);
const coneMat = new THREE.MeshBasicMaterial({
  color: cAccent,
  transparent: true,
  opacity: 0.055,
  side: THREE.DoubleSide,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const holoCone = new THREE.Mesh(coneGeo, coneMat);
holoCone.position.y = 1.1;
emitterGroup.add(holoCone);

const SPARK_COUNT = 200;
const sparkPos = new Float32Array(SPARK_COUNT * 3);
const sparkSpeeds = new Float32Array(SPARK_COUNT);
for (let i = 0; i < SPARK_COUNT; i++) {
  const ang = Math.random() * Math.PI * 2;
  const rad = 0.4 + Math.random() * 2.4;
  sparkPos[i * 3] = Math.cos(ang) * rad;
  sparkPos[i * 3 + 1] = (Math.random() - 0.5) * 4.4;
  sparkPos[i * 3 + 2] = Math.sin(ang) * rad;
  sparkSpeeds[i] = 0.12 + Math.random() * 0.35;
}
const sparkGeo = new THREE.BufferGeometry();
sparkGeo.setAttribute('position', new THREE.BufferAttribute(sparkPos, 3));
const sparkMat = new THREE.PointsMaterial({
  color: cAccent2,
  size: 0.025,
  transparent: true,
  opacity: 0.6,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});
const sparks = new THREE.Points(sparkGeo, sparkMat);
scene.add(sparks);

// ---------------- 3D Model Forge: Live Smooth SDF Mesh Builder ----------------
const sculptHoloMat = createModelHoloMaterial(false);
const sculptWireMat = new THREE.MeshBasicMaterial({
  color: cAccent2,
  wireframe: true,
  transparent: true,
  opacity: 0.11,
  blending: THREE.AdditiveBlending,
  depthWrite: false,
});

function decodeBase64ToTypedArray(b64, TypedArrayCtor) {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return new TypedArrayCtor(bytes.buffer);
}

function clearGeneratedModel() {
  if (sculptedMesh) {
    modelGroup.remove(sculptedMesh);
    sculptedMesh.geometry.dispose();
    sculptedMesh = null;
  }
  if (sculptedWire) {
    modelGroup.remove(sculptedWire);
    sculptedWire = null;
  }
  modelGroup.position.set(0, 0, 0);
  modelGroup.scale.setScalar(1);
  modelRoot.rotation.set(0, 0, 0);
  const dlBtn = document.getElementById('btn-download-stl');
  dlBtn.classList.add('hidden');
  dlBtn.href = '#';
}

function updateSculptedMesh(evt) {
  const verts = decodeBase64ToTypedArray(evt.verts_b64, Float32Array);
  const faces = decodeBase64ToTypedArray(evt.faces_b64, Uint32Array);
  const normals = decodeBase64ToTypedArray(evt.normals_b64, Float32Array);

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(verts, 3));
  geo.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
  geo.setIndex(new THREE.BufferAttribute(faces, 1));
  geo.computeBoundingSphere();

  if (sculptedMesh) {
    const oldGeo = sculptedMesh.geometry;
    sculptedMesh.geometry = geo;
    if (sculptedWire) sculptedWire.geometry = geo;
    oldGeo.dispose();
  } else {
    sculptedMesh = new THREE.Mesh(geo, printViewMode ? printSolidMat : sculptHoloMat);
    sculptedWire = new THREE.Mesh(geo, sculptWireMat);
    sculptedWire.visible = !printViewMode;
    modelGroup.add(sculptedMesh);
    modelGroup.add(sculptedWire);
  }
}

function applyPrintViewMode() {
  if (sculptedMesh) sculptedMesh.material = printViewMode ? printSolidMat : sculptHoloMat;
  if (sculptedWire) sculptedWire.visible = !printViewMode;
  const btn = document.getElementById('btn-print-view');
  btn.textContent = printViewMode ? '✨ Holo View' : '🖨️ Print View';
  btn.classList.toggle('active', printViewMode);
}

let lastScadViewerUrl = '';
let lastScadFullUrl = '';
let scadEditorOpen = false;

function closeOpenScadPreview() {
  const frame = document.getElementById('openscad-frame');
  if (frame) frame.src = 'about:blank';
  setViewMode('shards');
}

function setViewMode(mode) {
  viewMode = mode;
  const btnReturn = document.getElementById('btn-return-holo');
  const btnSpin = document.getElementById('btn-spin');
  const btnPrint = document.getElementById('btn-print-view');
  const btnDl = document.getElementById('btn-download-stl');
  const scadStage = document.getElementById('openscad-stage');
  if (mode === 'openscad') {
    btnReturn.classList.remove('hidden');
    btnSpin.classList.add('hidden');
    btnPrint.classList.add('hidden');
    btnDl.classList.add('hidden');
    scadStage.classList.remove('hidden');
  } else if (mode === 'model') {
    btnReturn.classList.remove('hidden');
    btnSpin.classList.remove('hidden');
    btnPrint.classList.remove('hidden');
    scadStage.classList.add('hidden');
  } else {
    btnReturn.classList.add('hidden');
    btnSpin.classList.add('hidden');
    btnPrint.classList.add('hidden');
    btnDl.classList.add('hidden');
    scadStage.classList.add('hidden');
    document.getElementById('tele-shards').textContent = '250 FLOATING SHARDS · 60 FPS';
    triggerHoloPulse();
  }
}

async function generateHoloModel(prompt) {
  const cleanPrompt = prompt.trim();
  if (!cleanPrompt || isBuildingModel) return;
  ensureAudioCtx();

  isBuildingModel = true;
  isThinking = true;
  updateStatusDot('thinking');
  setEmotion('deep CAD');
  document.getElementById('tele-state').textContent = 'GEMINI 4 HYDROGEN · 2-PASS PRECISION CAD';
  document.getElementById('tele-shards').textContent = `SCULPTING: ${cleanPrompt.toUpperCase().slice(0, 26)}`;
  document.getElementById('latency-pill').textContent = 'Pass 1/2 (0s)...';
  appendMessage('user', `🧊 Build High-Precision OpenSCAD 3D Model: ${cleanPrompt}`);

  const buildStart = Date.now();
  const buildTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - buildStart) / 1000);
    const phase = sec < 28 ? 'Pass 1/2: Sculpting' : 'Pass 2/2: Refining';
    document.getElementById('latency-pill').textContent = `${phase} (${sec}s)...`;
  }, 1000);

  try {
    let data;
    if (isStandaloneMode) {
      data = await standaloneGenerateOpenScad(currentAvatar, cleanPrompt);
    } else {
      const res = await fetch('/api/generate_openscad', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          prompt: cleanPrompt,
          avatar_id: currentAvatar ? currentAvatar.id : 'jarvis',
          engine: engineMode,
          voice_enabled: voiceEnabled,
        }),
      });
      data = await res.json();
      if (!res.ok || !data.ok) throw new Error(data.error || `HTTP ${res.status}`);
    }

    lastScadViewerUrl = data.viewer_url;
    lastScadFullUrl = data.full_url;
    scadEditorOpen = false;

    const frame = document.getElementById('openscad-frame');
    // Reset iframe cleanly before loading the new model so hash changes always re-render
    frame.src = 'about:blank';
    setTimeout(() => { frame.src = data.viewer_url; }, 40);
    document.getElementById('openscad-title').textContent = `OPENSCAD HOLOGRAM · ${cleanPrompt.toUpperCase().slice(0, 32)}`;
    document.getElementById('btn-scad-editor').textContent = '📝 Show Code';

    const dlScad = document.getElementById('btn-scad-download');
    dlScad.href = data.scad_url;
    dlScad.download = data.scad_name || 'model.scad';

    const openLink = document.getElementById('btn-scad-open');
    openLink.href = data.full_url;

    isBuildingModel = false;
    isThinking = false;
    setViewMode('openscad');

    const eng = data.engine_used || engineMode;
    document.getElementById('tele-state').textContent = 'OPENSCAD LIVE PREVIEW · ORBIT & EXPORT STL';
    document.getElementById('tele-shards').textContent = `${cleanPrompt.toUpperCase().slice(0, 26)} · OPENSCAD`;
    document.getElementById('latency-pill').textContent = `${(data.total_ms / 1000).toFixed(1)}s · ${eng.split(':')[0]}`;
    setEmotion('CAD ready');

    // Append message with clickable OpenSCAD Playground link
    const container = document.getElementById('chat-messages');
    const div = document.createElement('div');
    div.className = 'msg assistant';
    div.innerHTML = `
      <div>${data.reply}</div>
      <div style="margin-top:8px;display:flex;gap:8px;flex-wrap:wrap;">
        <a href="${data.full_url}" target="_blank" rel="noopener" style="color:var(--accent2);font-weight:700;text-decoration:underline;">🔗 Open in OpenSCAD Playground (Export STL)</a>
        <a href="${data.scad_url}" download="${data.scad_name}" style="color:#fff;opacity:0.85;text-decoration:underline;">📄 Download .SCAD</a>
      </div>
      <div class="msg-meta">OpenSCAD Forge · ${(data.total_ms / 1000).toFixed(1)}s · ${eng}</div>
    `;
    container.appendChild(div);
    container.scrollTop = container.scrollHeight;

    playAudioBase64(data.audio_b64, data.audio_mime, data.reply);
  } catch (err) {
    appendMessage('assistant', `OpenSCAD Forge hit a snag: ${err.message}`);
    updateStatusDot('idle');
    document.getElementById('latency-pill').textContent = 'Error';
  } finally {
    clearInterval(buildTimer);
    isBuildingModel = false;
    isThinking = false;
  }
}

// ---------------- Interactive Pointer & Pulse Shockwaves ----------------
const pointerNdc = new THREE.Vector2(99, 99);
const raycaster = new THREE.Raycaster();
const cursorPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0);
const cursorWorld = new THREE.Vector3(99, 99, 0);
let pulseWave = 0;
let pulseActive = false;

window.addEventListener('pointermove', (e) => {
  pointerNdc.x = (e.clientX / window.innerWidth) * 2 - 1;
  pointerNdc.y = -(e.clientY / window.innerHeight) * 2 + 1;
  raycaster.setFromCamera(pointerNdc, camera);
  raycaster.ray.intersectPlane(cursorPlane, cursorWorld);
});

canvas.addEventListener('click', () => {
  if (viewMode === 'shards') triggerHoloPulse();
});

function triggerHoloPulse() {
  pulseWave = 0.01;
  pulseActive = true;
}

// ---------------- Audio Playback & Multi-Band FFT ----------------
function ensureAudioCtx() {
  if (!audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    analyser = audioCtx.createAnalyser();
    analyser.fftSize = 512;
    analyser.smoothingTimeConstant = 0.48;
    freqData = new Uint8Array(analyser.frequencyBinCount);
    analyser.connect(audioCtx.destination);
  }
  if (audioCtx.state === 'suspended') audioCtx.resume();
}

function stopSpeaking() {
  if (currentSource) {
    try { currentSource.stop(); } catch (_) {}
    currentSource = null;
  }
  isSpeaking = false;
  updateStatusDot('idle');
}

async function playAudioBase64(b64, _mime, subtitle) {
  showSubtitle(subtitle);
  if (!voiceEnabled) {
    setTimeout(() => hideSubtitle(), Math.min(6000, Math.max(2500, (subtitle || '').length * 55)));
    return;
  }
  // In standalone browser mode (no server MP3), use Web Speech API + simulated hologram pulse
  if (!b64) {
    if (isStandaloneMode && subtitle) {
      speakBrowserVoice(
        subtitle,
        currentAvatar,
        () => {
          isSpeaking = true;
          if (viewMode === 'shards') triggerHoloPulse();
          updateStatusDot('speaking');
        },
        () => {
          isSpeaking = false;
          updateStatusDot('idle');
          setTimeout(() => { if (!isSpeaking) hideSubtitle(); }, 1800);
        }
      );
    } else {
      setTimeout(() => hideSubtitle(), Math.min(6000, Math.max(2500, (subtitle || '').length * 55)));
    }
    return;
  }
  try {
    ensureAudioCtx();
    stopSpeaking();
    const bin = atob(b64);
    const bytes = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
    const decoded = await audioCtx.decodeAudioData(bytes.buffer.slice(0));
    const src = audioCtx.createBufferSource();
    src.buffer = decoded;
    src.connect(analyser);
    currentSource = src;
    isSpeaking = true;
    if (viewMode === 'shards') triggerHoloPulse();
    updateStatusDot('speaking');
    src.onended = () => {
      if (currentSource === src) {
        isSpeaking = false;
        currentSource = null;
        updateStatusDot('idle');
        setTimeout(() => { if (!isSpeaking) hideSubtitle(); }, 1800);
      }
    };
    src.start(0);
  } catch (err) {
    console.warn('Audio playback skipped:', err);
    isSpeaking = false;
    updateStatusDot('idle');
  }
}

function sampleAudioEnergy() {
  if (!isSpeaking) {
    return { bass: 0, mid: 0, high: 0, overall: 0, bins: null };
  }
  if (!analyser || !freqData || isStandaloneMode) {
    // Smooth organic vocal pulse when using Web Speech Synthesis in standalone web app mode
    const t = performance.now() / 1000;
    const wave = 0.35 + 0.35 * Math.abs(Math.sin(t * 7.5) * Math.cos(t * 3.1));
    return { bass: wave * 0.8, mid: wave, high: wave * 0.6, overall: wave, bins: null };
  }
  analyser.getByteFrequencyData(freqData);
  const avg = (a, b) => {
    let s = 0;
    for (let i = a; i < b; i++) s += freqData[i];
    return s / ((b - a) * 255);
  };
  const bass = avg(1, 12);
  const mid = avg(12, 48);
  const high = avg(48, 110);
  const overall = Math.min(1, bass * 0.9 + mid * 1.15 + high * 0.65);
  return { bass, mid, high, overall, bins: freqData };
}

// ---------------- Theme & Hologram Switching ----------------
function selectHologram(avatar, shouldGreet = true) {
  stopSpeaking();
  currentAvatar = avatar;

  targetAccent.set(avatar.accent || '#ffaa1d');
  targetAccent2.set(avatar.accent2 || '#ffe066');
  targetCore.set(avatar.core_color || '#ff6a00');

  document.documentElement.style.setProperty('--accent', avatar.accent || '#ffaa1d');
  document.documentElement.style.setProperty('--accent2', avatar.accent2 || '#ffe066');
  document.documentElement.style.setProperty('--bg-top', avatar.bg_top || '#1c1204');
  document.documentElement.style.setProperty('--bg-bottom', avatar.bg_bottom || '#04050a');

  document.getElementById('active-name').textContent = avatar.name;
  document.getElementById('chat-companion-name').textContent = avatar.name;
  document.getElementById('chat-companion-role').textContent = `${avatar.role} · ${avatar.style}`;
  document.getElementById('chat-input').placeholder = `Chat or say "build a 3D model of a..."`;
  document.getElementById('tele-matrix').textContent = `${avatar.name} // ${avatar.badge || 'NEURAL-CORE'}`;

  updateRailSelection();
  updatePickerSelection();
  triggerHoloPulse();

  chatHistory = [];
  document.getElementById('chat-messages').innerHTML = '';
  setEmotion('online');
  if (shouldGreet) triggerGreeting(avatar);
}

// ---------------- 60 FPS Animation Loop ----------------
const clock = new THREE.Clock();
const dummy = new THREE.Object3D();
const tmpCol = new THREE.Color();
const tmpVec = new THREE.Vector3();
const auraEl = document.getElementById('aura-glow');
let smoothEnergy = 0;

function animate() {
  requestAnimationFrame(animate);
  const dt = Math.min(clock.getDelta(), 0.05);
  const t = clock.elapsedTime;

  controls.update();

  // Smooth palette interpolation
  cAccent.lerp(targetAccent, dt * 4.5);
  cAccent2.lerp(targetAccent2, dt * 4.5);
  cCore.lerp(targetCore, dt * 4.5);

  coreUniforms.uColorA.value.copy(cCore);
  coreUniforms.uColorB.value.copy(cAccent2);
  coreWireMat.color.copy(cAccent2);
  synMat.color.copy(cAccent);
  emitRing1.material.color.copy(cAccent);
  emitRing2.material.color.copy(cAccent2);
  coneMat.color.copy(cAccent);
  sparkMat.color.copy(cAccent2);
  for (const r of hudRings) r.mat.color.copy(cAccent);

  // Sync generated 3D model hologram colors
  modelHoloUniforms.uTime.value = t;
  modelHoloUniforms.uColorA.value.copy(cAccent);
  modelHoloUniforms.uColorB.value.copy(cAccent2);
  modelEdgeMat.color.copy(cAccent2);
  sculptWireMat.color.copy(cAccent2);
  scanRingMat.color.copy(cAccent2);

  // Audio energy
  const audio = sampleAudioEnergy();
  const targetEnergy = isSpeaking
    ? audio.overall
    : isThinking
      ? 0.45 + 0.2 * Math.sin(t * 9.0)
      : 0.08 + 0.05 * Math.sin(t * 2.0);
  smoothEnergy = THREE.MathUtils.lerp(smoothEnergy, targetEnergy, Math.min(1, dt * 14));
  modelHoloUniforms.uEnergy.value = smoothEnergy;

  // Smooth transition between Floating Shards vs Generated 3D Hologram Model
  const targetHoloVis = viewMode === 'shards' ? 1.0 : 0.0;
  holoVisibility = THREE.MathUtils.lerp(holoVisibility, targetHoloVis, Math.min(1, dt * 6.5));
  holoGroup.visible = holoVisibility > 0.02;
  holoGroup.scale.setScalar(Math.max(0.01, holoVisibility));

  const modelVis = 1.0 - holoVisibility;
  modelRoot.visible = modelVis > 0.02;
  modelRoot.scale.setScalar(Math.max(0.01, modelVis));

  // Animate laser scanner ring during live 3D build
  if (isBuildingModel) {
    scanRingMat.opacity = THREE.MathUtils.lerp(scanRingMat.opacity, 0.72, dt * 8);
    scanRing.position.y = Math.sin(t * 3.4) * 1.35;
    scanRing.rotation.z = t * 1.5;
  } else {
    scanRingMat.opacity = THREE.MathUtils.lerp(scanRingMat.opacity, 0.0, dt * 6);
  }

  // Animate generated 3D model gentle rotation & hover
  if (modelRoot.visible) {
    if (modelAutoSpin && !userDragging) {
      modelRoot.rotation.y += dt * (isBuildingModel ? 0.55 : 0.28);
    }
    modelRoot.position.y = Math.sin(t * 1.4) * 0.04;
  }

  // Aura glow
  const auraScale = 1.0 + smoothEnergy * 0.32;
  auraEl.style.transform = `translate(-50%, -50%) scale(${auraScale.toFixed(3)})`;

  // Floating Shards animation (when visible)
  if (holoGroup.visible) {
    if (pulseActive) {
      pulseWave += dt * 3.4;
      if (pulseWave > 3.2) { pulseActive = false; pulseWave = 0; }
    }

    coreUniforms.uTime.value = t;
    coreUniforms.uEnergy.value = smoothEnergy;
    innerCore.scale.setScalar(1.0 + smoothEnergy * 0.34 + (isSpeaking ? audio.bass * 0.25 : 0));
    innerCore.rotation.y = t * 0.45;
    innerCore.rotation.x = t * 0.22;
    coreWire.scale.setScalar(1.0 + smoothEnergy * 0.22);
    coreWire.rotation.y = -t * 0.32;
    coreWire.rotation.z = t * 0.18;
    coreWireMat.opacity = 0.28 + smoothEnergy * 0.55;

    holoGroup.position.y = Math.sin(t * 1.35) * 0.07;
    const speedMult = isThinking ? 3.2 : isSpeaking ? 1.55 + smoothEnergy * 1.4 : 1.0;

    for (let i = 0; i < SHARD_COUNT; i++) {
      const s = shardData[i];
      const binVal = audio.bins ? audio.bins[s.freqBin + 2] / 255 : 0;
      const theta = s.theta + t * s.orbitSpeed * (isThinking ? 2.4 : 1.0);
      const phi = s.phi + Math.sin(t * 0.8 + s.bobPhase) * 0.08;

      let r = s.baseRadius + Math.sin(t * 1.9 + s.bobPhase) * s.bobAmp;
      if (isThinking) r *= 0.86;
      r += binVal * 0.58 + smoothEnergy * 0.14;
      if (pulseActive) {
        const waveDist = Math.abs(r - pulseWave);
        if (waveDist < 0.45) r += (1 - waveDist / 0.45) * 0.38;
      }

      tmpVec.set(r * Math.sin(phi) * Math.cos(theta), r * Math.cos(phi), r * Math.sin(phi) * Math.sin(theta));
      const distToCursor = tmpVec.distanceTo(cursorWorld);
      let hoverBoost = 0;
      if (distToCursor < 1.15) {
        hoverBoost = 1 - distToCursor / 1.15;
        tmpVec.addScaledVector(tmpVec.clone().normalize(), hoverBoost * 0.35);
      }

      dummy.position.copy(tmpVec);
      dummy.lookAt(0, 0, 0);
      dummy.rotateZ(t * s.spinSpeed + binVal * 1.5 + hoverBoost * 2.0);
      const sc = s.baseScale * (1.0 + binVal * 0.85 + hoverBoost * 0.55);
      dummy.scale.set(sc, sc, sc);
      dummy.updateMatrix();
      shardMesh.setMatrixAt(i, dummy.matrix);

      tmpCol.copy(s.isBright ? cAccent2 : cAccent);
      if (binVal > 0.35 || hoverBoost > 0.3) {
        tmpCol.lerp(new THREE.Color(0xffffff), Math.min(0.85, binVal * 0.7 + hoverBoost * 0.6));
      }
      shardMesh.setColorAt(i, tmpCol);
    }
    shardMesh.instanceMatrix.needsUpdate = true;
    if (shardMesh.instanceColor) shardMesh.instanceColor.needsUpdate = true;

    for (let i = 0; i < NODE_COUNT; i++) {
      const nd = nodeData[i];
      const binVal = audio.bins ? audio.bins[nd.freqBin + 4] / 255 : 0;
      const th = nd.theta + t * nd.speed * speedMult * 0.55;
      const ph = nd.phi + Math.cos(t * 0.9 + nd.phase) * 0.06;
      let r = nd.r * (isThinking ? 0.88 : 1.0) + binVal * 0.35 + Math.sin(t * 2.2 + nd.phase) * 0.03;
      if (pulseActive) {
        const wd = Math.abs(r - pulseWave);
        if (wd < 0.4) r += (1 - wd / 0.4) * 0.28;
      }
      const np = nodePositions[i];
      np.set(r * Math.sin(ph) * Math.cos(th), r * Math.cos(ph), r * Math.sin(ph) * Math.sin(th));
      dummy.position.copy(np);
      dummy.rotation.set(t + nd.phase, t * 0.7, 0);
      dummy.scale.setScalar(0.8 + binVal * 1.2 + smoothEnergy * 0.45);
      dummy.updateMatrix();
      nodeMesh.setMatrixAt(i, dummy.matrix);
      tmpCol.copy(cAccent2).lerp(new THREE.Color(0xffffff), Math.min(0.9, binVal * 0.8 + (isThinking ? 0.35 : 0)));
      nodeMesh.setColorAt(i, tmpCol);
    }
    nodeMesh.instanceMatrix.needsUpdate = true;
    if (nodeMesh.instanceColor) nodeMesh.instanceColor.needsUpdate = true;

    const posAttr = synGeo.attributes.position;
    for (let k = 0; k < synapsePairs.length; k++) {
      const [a, b] = synapsePairs[k];
      const pa = nodePositions[a];
      const pb = nodePositions[b];
      const idx = k * 6;
      posAttr.array[idx] = pa.x; posAttr.array[idx + 1] = pa.y; posAttr.array[idx + 2] = pa.z;
      posAttr.array[idx + 3] = pb.x; posAttr.array[idx + 4] = pb.y; posAttr.array[idx + 5] = pb.z;
    }
    posAttr.needsUpdate = true;
    synMat.opacity = 0.22 + smoothEnergy * 0.52 + (isThinking ? 0.2 : 0);

    for (let i = 0; i < hudRings.length; i++) {
      const r = hudRings[i];
      r.group.rotation.z += dt * r.speed * speedMult;
      r.group.rotation.x = r.baseTiltX + Math.sin(t * 0.7 + i) * (0.06 + smoothEnergy * 0.14);
      r.group.scale.setScalar(1.0 + smoothEnergy * (0.06 + (i % 3) * 0.04));
      r.mat.opacity = Math.min(0.95, r.baseOpacity + smoothEnergy * 0.35);
    }
  }

  // Rising sparks (always active)
  const spAttr = sparkGeo.attributes.position;
  for (let i = 0; i < SPARK_COUNT; i++) {
    let y = spAttr.array[i * 3 + 1] + dt * sparkSpeeds[i] * (1 + smoothEnergy * 2.5);
    if (y > 2.2) y = -2.1;
    spAttr.array[i * 3 + 1] = y;
  }
  spAttr.needsUpdate = true;
  sparks.rotation.y = t * 0.06;

  renderer.render(scene, camera);
}

window.addEventListener('resize', () => {
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
});

// ---------------- UI Helpers ----------------
function updateStatusDot(state) {
  const dot = document.getElementById('status-dot');
  dot.className = 'status-dot' + (state === 'idle' ? '' : ` ${state}`);
  const tele = document.getElementById('tele-state');
  if (isBuildingModel) tele.textContent = 'GEMINI 3D FORGE · STREAMING PARTS';
  else if (state === 'speaking') tele.textContent = 'VOCAL SYNTHESIS · AUDIO-SYNC ACTIVE';
  else if (state === 'thinking') tele.textContent = 'COMPUTING · SYNAPTIC SURGE';
  else if (viewMode === 'model') tele.textContent = '3D HOLOGRAM READY · DRAG TO INSPECT';
  else tele.textContent = 'STANDBY · HOLOGRAM LOCKED';
}

function setEmotion(emotion) {
  currentEmotion = emotion || 'online';
  document.getElementById('emotion-pill').textContent = currentEmotion;
}

function showSubtitle(text) {
  const el = document.getElementById('subtitle-text');
  el.textContent = text;
  el.classList.add('visible');
}

function hideSubtitle() {
  document.getElementById('subtitle-text').classList.remove('visible');
}

function appendMessage(role, text, meta = '') {
  const container = document.getElementById('chat-messages');
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.textContent = text;
  if (meta) {
    const m = document.createElement('div');
    m.className = 'msg-meta';
    m.textContent = meta;
    div.appendChild(m);
  }
  container.appendChild(div);
  container.scrollTop = container.scrollHeight;
}

function renderAvatarPicker() {
  const grid = document.getElementById('avatar-grid');
  const rail = document.getElementById('avatar-rail');
  grid.innerHTML = '';
  rail.innerHTML = '';

  for (const av of avatars) {
    const card = document.createElement('div');
    card.className = 'av-card' + (currentAvatar && currentAvatar.id === av.id ? ' active' : '');
    card.dataset.id = av.id;
    card.style.setProperty('--card-accent', av.accent);
    card.style.setProperty('--card-accent2', av.accent2);
    card.innerHTML = `
      <span class="av-badge">${av.badge || 'HOLO'}</span>
      <div class="av-orb" style="background:radial-gradient(circle at 35% 35%, ${av.accent2}, ${av.accent}, ${av.core_color || '#111'})">✦</div>
      <div class="av-name">${av.name}</div>
      <div class="av-role">${av.role}</div>
      <div class="av-tag">${av.tagline}</div>
      <div class="av-cta">Activate ${av.name}</div>
    `;
    card.addEventListener('click', () => {
      document.getElementById('picker-modal').classList.add('hidden');
      ensureAudioCtx();
      selectHologram(av, true);
    });
    grid.appendChild(card);

    const btn = document.createElement('button');
    btn.className = 'rail-item' + (currentAvatar && currentAvatar.id === av.id ? ' selected' : '');
    btn.dataset.id = av.id;
    btn.title = `${av.name} — ${av.role}`;
    btn.style.background = `radial-gradient(circle, ${av.accent}55, ${av.core_color || av.accent}22)`;
    btn.innerHTML = `${av.name[0]}<span class="rail-name">${av.id.toUpperCase().slice(0, 6)}</span>`;
    btn.addEventListener('click', () => {
      if (!currentAvatar || currentAvatar.id !== av.id) {
        ensureAudioCtx();
        selectHologram(av, true);
      }
    });
    rail.appendChild(btn);
  }
}

function updateRailSelection() {
  document.querySelectorAll('.rail-item').forEach((el) => {
    el.classList.toggle('selected', currentAvatar && el.dataset.id === currentAvatar.id);
  });
}

function updatePickerSelection() {
  document.querySelectorAll('.av-card').forEach((el) => {
    el.classList.toggle('active', currentAvatar && el.dataset.id === currentAvatar.id);
  });
}

function updateGeminiKeyBtn() {
  const btn = document.getElementById('btn-gemini-key');
  btn.textContent = hasGeminiKey ? '🔑 Gemini Linked' : '🔑 Gemini Key';
  btn.classList.toggle('active', hasGeminiKey);
}

// ---------------- Backend API Calls ----------------
async function triggerGreeting(avatar) {
  if (isStandaloneMode) {
    const reply = avatar.greeting || `Hey! I'm ${avatar.name}.`;
    appendMessage('assistant', reply, `${avatar.name} · web app ready`);
    chatHistory.push({ role: 'assistant', content: reply });
    setEmotion('online');
    playAudioBase64('', '', reply);
    return;
  }
  try {
    const res = await fetch('/api/greet', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ avatar_id: avatar.id, engine: engineMode, voice_enabled: voiceEnabled }),
    });
    const data = await res.json();
    if (data.reply) {
      appendMessage('assistant', data.reply, `${avatar.name} · matrix online`);
      chatHistory.push({ role: 'assistant', content: data.reply });
      setEmotion(data.emotion || 'online');
      playAudioBase64(data.audio_b64, data.audio_mime, data.reply);
    }
  } catch (e) {
    console.warn('Greeting error:', e);
  }
}

const MODEL_INTENT_RE = /(?:(?:make|build|create|generate|render|design|show|draw)\s+(?:me\s+)?(?:a\s+|an\s+)?(?:(?:3d|3-d)\s+)?(?:hologram\s+|holographic\s+|openscad\s+)?(?:(?:3d|3-d)\s+)?(?:model|hologram|cad)\s+(?:of\s+)?|(?:3d|3-d)\s+model\s+of\s+)(.+)/i;

async function sendMessage(text) {
  const msg = text.trim();
  if (!msg || isSending || !currentAvatar) return;

  // Auto-detect "make a 3d model of ..." anywhere in typed or spoken message!
  const m3d = msg.match(MODEL_INTENT_RE);
  if (m3d && m3d[1]) {
    const subject = m3d[1].replace(/[.!?]+$/, '').trim();
    if (subject) {
      generateHoloModel(subject);
      return;
    }
  }

  ensureAudioCtx();
  isSending = true;
  isThinking = true;
  if (viewMode === 'shards') triggerHoloPulse();
  appendMessage('user', msg);
  chatHistory.push({ role: 'user', content: msg });
  updateStatusDot('thinking');
  setEmotion('processing');
  document.getElementById('latency-pill').textContent = 'Processing...';

  try {
    let data;
    if (isStandaloneMode) {
      data = await standaloneChat(currentAvatar, chatHistory.slice(-10), msg);
    } else {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          avatar_id: currentAvatar.id,
          message: msg,
          history: chatHistory.slice(-10),
          engine: engineMode,
          voice_enabled: voiceEnabled,
        }),
      });
      data = await res.json();
      if (!res.ok) throw new Error(data.error || 'Chat failed');
    }

    isThinking = false;
    setEmotion(data.emotion || 'online');
    const engineLabel = (data.engine_used || engineMode).split(':')[0];
    document.getElementById('latency-pill').textContent = `${data.total_ms}ms · ${engineLabel}`;
    appendMessage('assistant', data.reply, `${data.emotion} · ${data.llm_ms}ms AI + ${data.tts_ms}ms voice`);
    chatHistory.push({ role: 'assistant', content: data.reply });
    await playAudioBase64(data.audio_b64, data.audio_mime, data.reply);
  } catch (err) {
    isThinking = false;
    appendMessage('assistant', `System fault: ${err.message}`);
    updateStatusDot('idle');
    document.getElementById('latency-pill').textContent = 'Error';
  } finally {
    isSending = false;
    isThinking = false;
  }
}

// ---------------- Browser 16kHz WAV Mic Capture ----------------
function encodeWav16k(floatChunks, srcRate) {
  const totalLen = floatChunks.reduce((a, b) => a + b.length, 0);
  const merged = new Float32Array(totalLen);
  let off = 0;
  for (const c of floatChunks) { merged.set(c, off); off += c.length; }
  const ratio = srcRate / 16000;
  const outLen = Math.max(1, Math.floor(merged.length / ratio));
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const s = Math.max(-1, Math.min(1, merged[Math.floor(i * ratio)] || 0));
    pcm[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
  }
  const buf = new ArrayBuffer(44 + pcm.length * 2);
  const view = new DataView(buf);
  const writeStr = (o, s) => { for (let i = 0; i < s.length; i++) view.setUint8(o + i, s.charCodeAt(i)); };
  writeStr(0, 'RIFF'); view.setUint32(4, 36 + pcm.length * 2, true); writeStr(8, 'WAVE');
  writeStr(12, 'fmt '); view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
  view.setUint32(24, 16000, true); view.setUint32(28, 32000, true); view.setUint16(32, 2, true); view.setUint16(34, 16, true);
  writeStr(36, 'data'); view.setUint32(40, pcm.length * 2, true);
  let p = 44;
  for (let i = 0; i < pcm.length; i++, p += 2) view.setInt16(p, pcm[i], true);
  return new Blob([buf], { type: 'audio/wav' });
}

async function toggleMic() {
  const btn = document.getElementById('btn-mic');
  // In standalone web app mode, use built-in browser Web Speech Recognition
  if (isStandaloneMode) {
    const SR = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (!SR) {
      appendMessage('assistant', 'Voice recognition is not supported in this browser—try Chrome/Edge or type here!');
      return;
    }
    if (isRecording && window._jarvisSR) {
      window._jarvisSR.stop();
      return;
    }
    stopSpeaking();
    const rec = new SR();
    rec.lang = 'en-US';
    rec.interimResults = false;
    window._jarvisSR = rec;
    isRecording = true;
    btn.classList.add('recording');
    btn.textContent = '⏹️';
    document.getElementById('latency-pill').textContent = 'Listening...';
    rec.onresult = (ev) => {
      const txt = ev.results?.[0]?.[0]?.transcript || '';
      if (txt) sendMessage(txt);
    };
    rec.onend = () => {
      isRecording = false;
      btn.classList.remove('recording');
      btn.textContent = '🎙️';
    };
    rec.onerror = () => {
      isRecording = false;
      btn.classList.remove('recording');
      btn.textContent = '🎙️';
    };
    rec.start();
    return;
  }
  if (!isRecording) {
    try {
      stopSpeaking();
      micStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      micAudioCtx = new (window.AudioContext || window.webkitAudioContext)();
      const src = micAudioCtx.createMediaStreamSource(micStream);
      micProcessor = micAudioCtx.createScriptProcessor(4096, 1, 1);
      micChunks = [];
      micProcessor.onaudioprocess = (e) => {
        if (isRecording) micChunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
      };
      src.connect(micProcessor);
      micProcessor.connect(micAudioCtx.destination);
      isRecording = true;
      btn.classList.add('recording');
      btn.textContent = '⏹️';
      document.getElementById('latency-pill').textContent = 'Listening...';
    } catch (err) {
      appendMessage('assistant', `Mic unavailable (${err.message}). Type here anytime!`);
    }
  } else {
    isRecording = false;
    btn.classList.remove('recording');
    btn.textContent = '🎙️';
    const sr = micAudioCtx ? micAudioCtx.sampleRate : 44100;
    if (micProcessor) micProcessor.disconnect();
    if (micStream) micStream.getTracks().forEach((t) => t.stop());
    if (micAudioCtx) micAudioCtx.close();

    const wavBlob = encodeWav16k(micChunks, sr);
    document.getElementById('latency-pill').textContent = 'Transcribing...';
    try {
      const res = await fetch(`/api/stt?engine=${engineMode}`, {
        method: 'POST',
        headers: { 'Content-Type': 'audio/wav' },
        body: wavBlob,
      });
      const data = await res.json();
      if (data.text) sendMessage(data.text);
      else document.getElementById('latency-pill').textContent = 'No speech heard';
    } catch (_) {
      document.getElementById('latency-pill').textContent = 'STT error';
    }
  }
}

// ---------------- Event Bindings ----------------
document.getElementById('btn-picker').addEventListener('click', () => {
  document.getElementById('picker-modal').classList.remove('hidden');
});
document.getElementById('btn-close-picker').addEventListener('click', () => {
  document.getElementById('picker-modal').classList.add('hidden');
});

// 3D Model Forge modal
const forgeModal = document.getElementById('forge-modal');
const forgeInput = document.getElementById('forge-input');
document.getElementById('btn-forge').addEventListener('click', () => {
  forgeModal.classList.remove('hidden');
  setTimeout(() => forgeInput.focus(), 60);
});
document.getElementById('btn-close-forge').addEventListener('click', () => {
  forgeModal.classList.add('hidden');
});
document.getElementById('btn-start-forge').addEventListener('click', () => {
  const val = forgeInput.value.trim();
  if (!val) return;
  forgeModal.classList.add('hidden');
  forgeInput.value = '';
  generateHoloModel(val);
});
forgeInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter') {
    e.preventDefault();
    document.getElementById('btn-start-forge').click();
  }
});

document.querySelectorAll('.forge-preset, .forge-chip').forEach((btn) => {
  btn.addEventListener('click', () => {
    forgeModal.classList.add('hidden');
    generateHoloModel(btn.dataset.model);
  });
});

document.getElementById('btn-return-holo').addEventListener('click', () => {
  closeOpenScadPreview();
});

document.getElementById('btn-scad-close').addEventListener('click', () => {
  closeOpenScadPreview();
});

document.getElementById('btn-scad-editor').addEventListener('click', (e) => {
  scadEditorOpen = !scadEditorOpen;
  e.currentTarget.textContent = scadEditorOpen ? '👁️ Viewer Only' : '📝 Show Code';
  const frame = document.getElementById('openscad-frame');
  if (scadEditorOpen && lastScadFullUrl) frame.src = lastScadFullUrl;
  else if (!scadEditorOpen && lastScadViewerUrl) frame.src = lastScadViewerUrl;
});

document.getElementById('btn-spin').addEventListener('click', (e) => {
  modelAutoSpin = !modelAutoSpin;
  e.currentTarget.textContent = modelAutoSpin ? '🔄 Spin' : '⏸️ Spin';
});

document.getElementById('btn-print-view').addEventListener('click', () => {
  printViewMode = !printViewMode;
  applyPrintViewMode();
});

// Gemini API Key modal
const keyModal = document.getElementById('key-modal');
document.getElementById('btn-gemini-key').addEventListener('click', () => {
  keyModal.classList.remove('hidden');
  document.getElementById('key-status').textContent = hasGeminiKey
    ? 'Gemini key is currently linked. Paste a new key to replace it.'
    : 'No Gemini key linked yet (using local Ollama fallback until linked).';
});
document.getElementById('btn-close-key').addEventListener('click', () => {
  keyModal.classList.add('hidden');
});
document.getElementById('btn-save-key').addEventListener('click', async () => {
  const inp = document.getElementById('gemini-key-input');
  const key = inp.value.trim();
  const statusEl = document.getElementById('key-status');
  if (key.length < 10) {
    statusEl.textContent = 'Please paste a valid Gemini API key.';
    return;
  }
  if (isStandaloneMode) {
    setLocalGeminiKey(key);
    hasGeminiKey = true;
    updateGeminiKeyBtn();
    inp.value = '';
    statusEl.textContent = 'Saved in your browser! Gemini is now active for chat & 3D OpenSCAD Forge.';
    setTimeout(() => keyModal.classList.add('hidden'), 700);
    return;
  }
  const res = await fetch('/api/set_gemini_key', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ api_key: key }),
  });
  const data = await res.json();
  if (data.ok) {
    hasGeminiKey = true;
    updateGeminiKeyBtn();
    inp.value = '';
    statusEl.textContent = 'Saved! Gemini is now active for 3D Model Forge & chat.';
    setTimeout(() => keyModal.classList.add('hidden'), 700);
  } else {
    statusEl.textContent = data.error || 'Failed to save key.';
  }
});

document.getElementById('btn-engine').addEventListener('click', (e) => {
  engineMode = engineMode === 'gemini' ? 'local' : 'gemini';
  e.currentTarget.textContent = engineMode === 'gemini' ? '⚡ Gemini' : '🧠 Ollama';
  e.currentTarget.classList.toggle('active', engineMode === 'local');
});

document.getElementById('btn-voice').addEventListener('click', (e) => {
  voiceEnabled = !voiceEnabled;
  e.currentTarget.textContent = voiceEnabled ? '🔊 Voice' : '🔇 Muted';
  e.currentTarget.classList.toggle('active', voiceEnabled);
  if (!voiceEnabled) stopSpeaking();
});

document.getElementById('btn-clear').addEventListener('click', () => {
  chatHistory = [];
  document.getElementById('chat-messages').innerHTML = '';
  stopSpeaking();
  hideSubtitle();
});

document.getElementById('btn-mic').addEventListener('click', toggleMic);

const chatInput = document.getElementById('chat-input');
document.getElementById('btn-send').addEventListener('click', () => {
  const val = chatInput.value;
  chatInput.value = '';
  sendMessage(val);
});
chatInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    const val = chatInput.value;
    chatInput.value = '';
    sendMessage(val);
  }
});

document.querySelectorAll('.chip[data-prompt]').forEach((chip) => {
  chip.addEventListener('click', () => sendMessage(chip.dataset.prompt));
});

// ---------------- Boot ----------------
async function init() {
  animate();
  try {
    const hRes = await fetch('/api/health');
    if (!hRes.ok) throw new Error('No local backend');
    const h = await hRes.json();
    hasGeminiKey = Boolean(h.has_gemini);
    const res = await fetch('/api/avatars');
    const data = await res.json();
    avatars = data.avatars || [];
  } catch (_) {
    // Running as a standalone static Web App (e.g. GitHub Pages)
    isStandaloneMode = true;
    hasGeminiKey = Boolean(getLocalGeminiKey());
    avatars = STANDALONE_AVATARS;
    const engBtn = document.getElementById('btn-engine');
    if (engBtn) engBtn.classList.add('hidden');
  }
  updateGeminiKeyBtn();
  renderAvatarPicker();
  if (avatars.length > 0) {
    selectHologram(avatars[0], false);
  }
}

init();
