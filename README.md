# J.A.R.V.I.S. Hologram Studio & 3D Model Forge

An interactive **Avengers: Age of Ultron–inspired 3D Holographic AI Companion** and **Gemini-powered OpenSCAD 3D Model Forge** built for **NVIDIA Jetson Orin Nano Super** and **macOS**.

## Features
* **Age of Ultron 3D Floating Hologram (60 FPS WebGL2):**
  * Volumetric Fresnel energy core, 160 audio-reactive floating geometric shards, 90 neural nodes connected by a live 3D synaptic web, 6 counter-rotating Stark HUD gyro rings, and a holographic projector emitter base.
  * Reacts live to speech FFT audio frequencies, mouse hover ripples, click energy pulses, and 360° orbit controls.
* **4 Selectable Holographic AI Matrices:**
  * **J.A.R.V.I.S.** (Golden Neural Matrix · `en-GB-RyanNeural`)
  * **F.R.I.D.A.Y.** (Cyan Tactical Matrix · `en-IE-EmilyNeural`)
  * **U.L.T.R.O.N.** (Crimson Fracture Core · `en-US-AndrewNeural`)
  * **V.I.S.I.O.N.** (Solar Prism Matrix · `en-GB-SoniaNeural`)
* **Voice & Chat-Driven OpenSCAD 3D Model Forge:**
  * Say or type `"make a 3d model of <anything>"` (or click **Build 3D Model**).
  * **Gemini Free Tier** (`gemini-3.5-flash-lite` / `gemini-3.6-flash` / `gemini-4-hydrogen`) or local **Ollama** generates parametric, 3D-printable OpenSCAD (`.scad`) code.
  * Automatically encodes and embeds the live interactive 3D preview via **OpenSCAD Playground** (`openscad.ochafik.com`) with 360° mouse inspection, **Show Code** toggle, **`.SCAD` download**, **`.STL` export**, and a one-click **`✕`** close button to return to J.A.R.V.I.S.
* **Fast Online + Offline Modes:**
  * **Gemini Free Tier + Edge Neural TTS** for ~5-second 3D generation and snappy voice replies.
  * **Local Ollama + Piper TTS + faster-whisper** toggle for offline operation on Jetson Orin Nano or Mac.
* **Clickable Jetson Desktop App:** Includes `AI_Companion.desktop`, `launch_companion.sh`, and custom `companion_icon.svg`.

## Quick Start
```bash
pip install aiohttp edge-tts google-genai requests numpy scipy scikit-image
python3 companion_server.py
```
Then open **http://localhost:8780** (or `http://<your-ip>:8780` from any device on your Wi-Fi) and click **`🔑 Gemini Key`** to link a free Google AI Studio key.
