# Necklace Renderer ✨

![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Rust](https://img.shields.io/badge/rust-edition%202024-orange.svg)
![Python](https://img.shields.io/badge/python-3.11-blue.svg)
![Status](https://img.shields.io/badge/status-active-success.svg)

**Necklace Renderer** is a high-performance computer vision pipeline built in Rust and Python. It realistically overlays jewelry (chokers, pendants) onto images of people. By utilizing MediaPipe for precise body pose detection and applying dynamic alpha-clipping masks, it creates a true 3D wrap-around effect—fading out back chains and clipping laces that exceed neck boundaries.

---

## 🌟 Vision

Our vision is to provide a seamless, state-of-the-art virtual try-on experience for jewelry e-commerce, digital fashion, and augmented reality applications. 

By leveraging the memory safety and speed of Rust combined with the robust machine learning ecosystem of Python, we aim to deliver real-time, highly accurate jewelry overlays. We believe that photorealistic virtual try-ons can dramatically increase customer confidence, reduce return rates, and revolutionize the online jewelry shopping experience.

---

## 🚀 Future Goals

We are continuously iterating to build the ultimate virtual jewelry try-on engine. Our roadmap includes:

- **Expanded Accessory Support**: Integrate MediaPipe Face Mesh to support earrings, glasses, and headwear.
- **Lighting & Shadow Estimation**: Dynamically adjust accessory brightness based on the source image and cast realistic shadows onto the collarbone and chest.
- **Real-Time Video Processing**: Adapt the core engine to support WebRTC and WebSocket streaming for live camera virtual try-ons.
- **3D Asset Rendering**: Transition from 2D PNG overlays to full 3D rendering (using GLTF/OBJ formats) for dynamic rotation and perspective matching.
- **Enterprise Scalability**: Provide Kubernetes manifests and Helm charts for auto-scaling during high-traffic e-commerce events.

---

## 📂 Repository Structure

The architecture is split between a blazing-fast Rust web server and a Python-backed computer vision engine.

```text
necklace_renderer/
├── src/
│   ├── main.rs       # Rust Axum server, routing, and CLI entrypoint.
│   ├── pose.rs       # PyO3 bindings for executing Python CV logic from Rust.
│   └── index.html    # The interactive Try-On Studio Web GUI.
├── pipeline.py       # Core MediaPipe pose estimation and image manipulation logic.
├── Dockerfile        # Multi-stage build for deploying the Rust/Python hybrid server.
├── .github/          # CI/CD workflows for automated Docker Hub publishing.
└── .env.example      # Example environment variables for cloud deployment.
```

---

## ⚡ Quickstart Guide

The easiest way to test and develop the pipeline is via the built-in Try-On Studio web server.

### 1. Prerequisites
Ensure your local environment meets the following requirements:
- **Rust Toolchain**: [Install Rust](https://rustup.rs/) (edition 2024 / nightly recommended)
- **Python**: [Install Python 3.11+](https://www.python.org/downloads/)
- **Python Dependencies**:
  ```bash
  pip install mediapipe==0.10.14 opencv-python-headless numpy
  ```
  *(Note: MediaPipe `0.10.14` is pinned to ensure API compatibility across platforms).*

### 2. Clone the Repository
```bash
git clone https://github.com/your-username/necklace_renderer.git
cd necklace_renderer
```

### 3. Run the Try-On Sandbox
Launch the integrated Axum web server:
```bash
cargo run --release -- --server
```
*Wait for the compilation to finish. The server will bind to `0.0.0.0:3000` (or the port specified in your `.env` file).*

### 4. Experience the GUI
1. Open your browser and navigate to [http://localhost:3000](http://localhost:3000).
2. Drag and drop a photo of a person into the first dropzone.
3. Drag and drop an isolated necklace image (with a transparent background) into the second dropzone.
4. Select your **Try-on Style** (Choker or Pendant).
5. Click **Render Try-on** and watch the magic happen!

---

## 💻 Command Line Interface (CLI)

For batch processing or serverless environments, you can run the renderer directly from the command line without the web GUI:

```bash
cargo run --release -- \
  --person ./input/person.jpg \
  --necklace ./input/jewelry.png \
  --style choker \
  --output ./output/result.png
```

---

## 🐳 Docker Deployment

The project is fully containerized and cloud-ready for platforms like Render, Heroku, or AWS.

**Build locally:**
```bash
docker build -t necklace_renderer .
```

**Run locally:**
```bash
docker run -p 3000:3000 -e PORT=3000 necklace_renderer
```

**CI/CD Pipeline:**
A GitHub Actions workflow (`.github/workflows/docker-publish.yml`) automatically builds and pushes the image to Docker Hub on every commit to the `main` branch. Ensure your `DOCKER_USERNAME` and `DOCKER_PASSWORD` repository secrets are configured.

---

## 🤝 Contributing
Contributions are welcome! Whether it's adding new features from the **Future Goals** list or optimizing the computer vision pipeline, feel free to open an issue or submit a pull request.
