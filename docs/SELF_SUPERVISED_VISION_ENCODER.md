# Self-Supervised Vision Encoder

This module establishes the first trainable visual representation path from raw
screen and camera frames. It is intentionally not wired into the runtime daemon
yet: the daemon currently requires screen, camera, and audio embeddings together,
while this PR only supplies visual embeddings.

## Input contract

- Payload: NumPy array or torch tensor with exactly three dimensions.
- Layout: HWC or CHW with 3 or 4 channels; ambiguous layouts are rejected.
- Dtype: uint8 or floating point. Floating point input must be finite and in
  [0, 1]; integer types other than uint8 are rejected.
- Metadata: channel_order must explicitly be RGB or BGR.
- Alpha is discarded; frames are resized to a configured square resolution.
- Output: normalized RGB float32 BCHW tensor.

The platform screen and camera adapters currently emit BGR uint8 HWC arrays,
so their metadata satisfies this contract.

## Model and objective

SelfSupervisedVisionEncoder is a convolutional autoencoder. Its latent vector
is exposed by encode; its decoder reconstructs the input frame. Training uses
mean-squared pixel reconstruction loss and requires no semantic labels or
pretrained encoder. The objective is a simple baseline, not a claim of robust
visual semantics, invariance, object recognition, or scene understanding.

The model is backend-neutral PyTorch and can run on CPU, CUDA, or MPS when the
installed PyTorch build supports the requested device. Numerical equivalence
across accelerators is not assumed.

## Runtime boundary

VisionSensorEncoder encodes the latest valid screen and camera packets in a
SensorBatch. Missing or invalid modalities remain None; no synthetic
embeddings are created. It preserves packet sequence/status provenance.
Audio encoding, temporal feature learning, multimodal fusion, daemon integration,
and action inference remain separate follow-up work.

## Evaluation still required

This PR adds shape, input-validation, gradient-flow, and provenance tests.
It does not establish learned competence. Follow-up evaluation should measure
held-out reconstruction, representation stability under controlled transforms,
temporal prediction, downstream visual tasks, latency, throughput, and memory
on CPU/MPS/CUDA. Compare against disclosed simple and pretrained baselines
without replacing the self-trained model.
