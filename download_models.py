"""Downloads the pretrained models FaceGuard needs (~40 MB total).

  YuNet  - face detector (+ 5 landmarks)   face_detection_yunet_2023mar.onnx
  SFace  - face recognizer (128-d feature) face_recognition_sface_2021dec.onnx
           Source: https://github.com/opencv/opencv_zoo (MIT / Apache-2.0)
  MiniFASNetV2 - AI anti-spoofing          MiniFASNetV2.onnx
           Original: https://github.com/minivision-ai/Silent-Face-Anti-Spoofing (Apache-2.0)
           ONNX export: https://github.com/yakhyo/face-anti-spoofing (as used by UniFace)
"""
import hashlib
import os
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models")

MODELS = {
    "face_detection_yunet_2023mar.onnx": "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "face_recognition_sface_2021dec.onnx": "models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
}
MIRRORS = [
    "https://github.com/opencv/opencv_zoo/raw/main/{}",
    "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/{}",
]


def fetch(name, rel):
    dest = os.path.join(MODEL_DIR, name)
    if os.path.exists(dest) and os.path.getsize(dest) > 100_000:
        print(f"already have {name}")
        return True
    for mirror in MIRRORS:
        url = mirror.format(rel)
        try:
            print(f"downloading {name} from {url} ...")
            urllib.request.urlretrieve(url, dest)
            if os.path.getsize(dest) > 100_000:  # a tiny file is a Git LFS pointer, not the model
                print(f"  ok ({os.path.getsize(dest) / 1e6:.1f} MB)")
                return True
            print("  got a placeholder file, trying the next mirror")
        except Exception as exc:  # noqa: BLE001
            print(f"  failed: {exc}")
    return False


PAD_URL = "https://github.com/yakhyo/face-anti-spoofing/releases/download/weights/MiniFASNetV2.onnx"
PAD_SHA256 = "b32929adc2d9c34b9486f8c4c7bc97c1b69bc0ea9befefc380e4faae4e463907"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_pad():
    dest = os.path.join(MODEL_DIR, "MiniFASNetV2.onnx")
    if os.path.exists(dest) and sha256(dest) == PAD_SHA256:
        print("already have MiniFASNetV2.onnx")
        return True
    try:
        print(f"downloading MiniFASNetV2.onnx from {PAD_URL} ...")
        urllib.request.urlretrieve(PAD_URL, dest)
    except Exception as exc:  # noqa: BLE001
        print(f"  failed: {exc}")
        return False
    if sha256(dest) != PAD_SHA256:
        print("  checksum does not match the published file; deleting it")
        os.remove(dest)
        return False
    print(f"  ok ({os.path.getsize(dest) / 1e6:.1f} MB, checksum verified)")
    return True


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    ok = all(fetch(n, r) for n, r in MODELS.items()) and fetch_pad()
    if not ok:
        sys.exit("Download failed. Download the two .onnx files manually from "
                 "https://github.com/opencv/opencv_zoo/tree/main/models and put them in the models/ folder.")
    print("All models ready.")


if __name__ == "__main__":
    main()
