# 01: Core Dual-Modal Inference Engine & Hardware Detection

**What to build:** Upgraded singleton inference engine capable of generating 512-dimensional, L2-normalized vector embeddings for both visual images and natural language text prompts. The engine automatically detects available hardware acceleration (Apple Silicon MPS, NVIDIA CUDA) and gracefully falls back to CPU. A verified health check endpoint reports current hardware acceleration status and readiness.

**Blocked by:** None (can start immediately)

**Status:** ready-for-agent

- [ ] Inference engine loads CLIP model weights as a singleton on service startup without blocking request paths
- [ ] Automatically detects and selects `mps` on Apple Silicon, `cuda` on NVIDIA GPUs, and falls back cleanly to `cpu`
- [ ] Provides image embedding producing a 512-dimensional float32 vector with L2 norm equal to 1.0
- [ ] Provides text embedding producing a 512-dimensional float32 vector with L2 norm equal to 1.0 in the identical semantic space
- [ ] Exposes a `GET /health` endpoint reporting operational status, active compute device, and service readiness
- [ ] Unit and integration tests verify image and text embeddings have expected dimensions and unit lengths across supported devices
