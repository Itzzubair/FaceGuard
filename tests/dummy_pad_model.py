"""Builds a tiny stand-in ONNX model with the same input/output shapes as
MiniFASNetV2 (1x3x80x80 -> 1x3), written by hand as protobuf bytes so no
extra packages are needed. Output = mean of the B, G, R channels, so after
softmax a GREEN image scores "real" (class 1) and a RED image scores "fake".
Used only to test FaceGuard's PassiveDetector plumbing without the real model.
"""
import struct


def _varint(n):
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _key(field, wire):
    return _varint((field << 3) | wire)


def _int(field, n):
    return _key(field, 0) + _varint(n)


def _bytes(field, data):
    if isinstance(data, str):
        data = data.encode()
    return _key(field, 2) + _varint(len(data)) + data


def _float(field, x):
    return _key(field, 5) + struct.pack("<f", x)


def _value_info(name, dims):
    shape = b"".join(_bytes(1, _int(1, d)) for d in dims)             # Dimension.dim_value
    tensor = _int(1, 1) + _bytes(2, shape)                              # elem_type FLOAT, shape
    return _bytes(1, name) + _bytes(2, _bytes(1, tensor))               # name, type.tensor_type


def build(path):
    scale = (_int(1, 1) + _int(2, 1)                                # TensorProto: dims [1], FLOAT
             + _float(4, 0.05) + _bytes(8, "scale"))                # float_data 0.05, name
    nodes = [
        _bytes(1, _bytes(1, "input") + _bytes(2, "gap") + _bytes(4, "GlobalAveragePool")),
        _bytes(1, _bytes(1, "gap") + _bytes(2, "flat") + _bytes(4, "Flatten")),
        _bytes(1, _bytes(1, "flat") + _bytes(1, "scale") + _bytes(2, "output") + _bytes(4, "Mul")),
    ]
    graph = (b"".join(nodes) + _bytes(2, "dummy") + _bytes(5, scale)
             + _bytes(11, _value_info("input", [1, 3, 80, 80]))
             + _bytes(12, _value_info("output", [1, 3])))
    model = (_int(1, 8) + _bytes(2, "faceguard-test") + _bytes(7, graph)
             + _bytes(8, _bytes(1, "") + _int(2, 13)))
    with open(path, "wb") as f:
        f.write(model)
    return path


if __name__ == "__main__":
    print(build("dummy_pad.onnx"))
