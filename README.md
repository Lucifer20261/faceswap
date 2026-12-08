# FaceSwap Studio

On-device Android video face swap using InsightFace `inswapper_128` + ArcFace via ONNX Runtime.

- Face alignment from ML Kit landmarks (similarity transform to the ArcFace 128 template)
- Soft elliptical blending + skin-tone matching to kill the pasted-on look
- MediaCodec decode/encode + MediaMuxer with original audio passthrough
- Models download on first launch (~700 MB), everything runs locally

## Build

Push to `main`, open the **Actions** tab, wait for the green check, download the
`FaceSwap-APK` artifact, unzip it, install `app-debug.apk` (allow unknown sources).

Models are licensed for non-commercial use by InsightFace.
