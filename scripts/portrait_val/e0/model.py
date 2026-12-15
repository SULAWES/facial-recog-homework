"""Frozen E0 tensor contract. Expose existing values; never add any graph operations."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import archive as a

CONFIG = Path("configs/anonymizer/hyperswap_e0.json")
CONFIG_SHA = "41ea9410fbf745afb502e3d11ff0b688155990dd2500ce8408de0725e5562969"
RUNTIME = Path("/root/autodl-tmp/geoanon/diagnostic_assets/crop_env/lib/python3.12/site-packages")
FACE = "/model/generator/generator/Tanh_output_0"
# Image coordinates in units of the output crop. FaceFusion template names in the config.
TEMPLATE = {
    112: np.array(
        [
            [0.34191607, 0.46157411],
            [0.65653393, 0.45983393],
            [0.50022500, 0.64050536],
            [0.37097589, 0.82469196],
            [0.63151696, 0.82325089],
        ]
    ),
    256: np.array(
        [
            [0.36167656, 0.40387734],
            [0.63696719, 0.40235469],
            [0.50019687, 0.56044219],
            [0.38710391, 0.72160547],
            [0.61507734, 0.72034453],
        ]
    ),
}


def settings():
    return json.loads(a.checked(CONFIG, CONFIG_SHA))


def align(rgb, five, size):
    pts = np.asarray(five, np.float32)
    if (
        size not in TEMPLATE
        or pts.shape != (5, 2)
        or not np.isfinite(pts).all()
        or np.linalg.norm(pts[0] - pts[1]) < 2
        or rgb.ndim != 3
        or rgb.shape[2] != 3
        or rgb.dtype != np.uint8
    ):
        raise ValueError("Invalid E0 alignment input")
    affine, _ = cv2.estimateAffinePartial2D(
        pts, TEMPLATE[size] * size, method=cv2.RANSAC, ransacReprojThreshold=100
    )
    if affine is None or not np.isfinite(affine).all() or np.linalg.det(affine[:, :2]) <= 0:
        raise ValueError("Degenerate five-point transform")
    crop = cv2.warpAffine(
        rgb, affine, (size, size), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REPLICATE
    )
    return crop, affine


def tensor(rgb):
    """Input was decoded as RGB, so no BGR reordering is necessary."""
    if rgb.dtype != np.uint8 or rgb.shape not in ((112, 112, 3), (256, 256, 3)):
        raise ValueError("Expected a uint8 RGB crop")
    x = rgb / 127.5 - 1 if rgb.shape[0] == 112 else (rgb / 255.0 - 0.5) / 0.5
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None], dtype=np.float32)


def normalized(embedding):
    if embedding.shape != (1, 512) or embedding.dtype != np.float32:
        raise ValueError("Wrong identity representation")
    norm = np.linalg.norm(embedding)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Degenerate identity")
    return np.ascontiguousarray(embedding / norm)


def as_rgb(value):
    if value.shape != (1, 3, 256, 256) or not np.isfinite(value).all():
        raise ValueError("Invalid swap output")
    return np.clip(value[0].astype(np.float32).transpose(1, 2, 0) * 0.5 + 0.5, 0, 1)


def byte_image(x):
    return np.rint(x.clip(0, 1) * 255).astype(np.uint8)


def check_forward(values, embedding, crop):
    """Audit graph-returned source and target against their independent inputs."""
    inp, tgt = values["source"], values["target"]
    expected = normalized(embedding)
    pixels = (crop.astype(np.float64) / 127.5 - 1).transpose(2, 0, 1)[None].astype(np.float32)
    if inp.dtype != np.float32 or tgt.dtype != np.float32:
        raise ValueError("Dtype changed at the model input")
    np.testing.assert_array_equal(inp, expected)
    np.testing.assert_array_equal(tgt, pixels)
    mask = values["mask"]
    if (
        mask.shape != (1, 1, 256, 256)
        or not np.isfinite(mask).all()
        or mask.min() < 0
        or mask.max() > 1
    ):
        raise ValueError("Invalid native mask")
    y, raw = values["output"], values["unmixed"]
    if y.dtype != np.float32 or raw.dtype != np.float16:
        raise ValueError("Wrong native output precision")
    as_rgb(y)
    as_rgb(raw)
    # CPUExecutionProvider may promote internal half-precision arithmetic.
    residual = np.abs(y - (raw.astype(np.float32) * mask + tgt * (1 - mask)))
    if residual.max() > 0.003:
        raise ValueError("Native blend failed numerical audit")
    return dict(
        source=a.fingerprint(inp.tobytes()),
        target=a.fingerprint(tgt.tobytes()),
        source_l2=float(np.linalg.norm(inp)),
        source_max_error=float(abs(inp - expected).max()),
        target_max_error=float(abs(tgt - pixels).max()),
        native_max_error=float(residual.max()),
        native_mean_error=float(residual.mean()),
        native_area=float(mask.mean()),
    )


def observed_graph(raw, onnx):
    model = onnx.load_model_from_string(raw)
    graph = model.graph
    if (
        any(t.data_location == 1 for t in graph.initializer)
        or [v.name for v in graph.input] != ["source", "target"]
        or [v.name for v in graph.output] != ["output", "mask"]
        or [(x.domain, x.version) for x in model.opset_import] != [("", 15)]
    ):
        raise ValueError("Unexpected HyperSwap graph")
    nodes = {key: n for n in graph.node for key in n.output}

    def children(k, op):
        if nodes[k].op_type != op:
            raise ValueError(f"Unexpected node at {k}")
        return list(nodes[k].input)

    (alpha,) = children("mask", "Cast")
    (last,) = children("output", "Cast")
    face, background = children(last, "Add")
    if children(face, "Mul") != [FACE, alpha] or nodes[FACE].op_type != "Tanh":
        raise ValueError("Unexpected foreground")
    image, inverse = children(background, "Mul")
    one, m = children(inverse, "Sub")
    if (
        children(image, "Cast") != ["target"]
        or m != alpha
        or float(onnx.numpy_helper.to_array(nodes[one].attribute[0].t).item()) != 1
    ):
        raise ValueError("Unexpected internal target path")
    graph.output.append(
        onnx.helper.make_tensor_value_info(FACE, onnx.TensorProto.FLOAT16, [1, 3, 256, 256])
    )
    graph.output.extend(graph.input)
    observed = model.SerializeToString()
    del graph.output[2:]
    if model.SerializeToString() != raw:
        raise ValueError("Observer changed model weights or graph")
    return observed


def sessions():
    cfg = settings()
    sys.path.append(str(RUNTIME))
    import onnx
    import onnxruntime as ort

    if onnx.__version__ != "1.17.0" or ort.__version__ != cfg["runtime"]:
        raise ValueError("Unexpected archive inference runtime")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = cfg["threads"]
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.log_severity_level = 3
    models = {}
    trace = dict(
        config_sha=CONFIG_SHA,
        config=cfg,
        onnx=onnx.__version__,
        ort=ort.__version__,
        cv2=cv2.__version__,
        numpy=np.__version__,
    )
    for name in ("identity", "swap"):
        spec = cfg[name]
        raw = a.checked(a.MODELS / spec["file"], spec["sha256"])
        if name == "swap":
            raw = observed_graph(raw, onnx)
            trace["observed_sha"] = a.fingerprint(raw)
        sess = ort.InferenceSession(raw, opts, providers=[cfg["provider"]])
        if sess.get_providers() != [cfg["provider"]]:
            raise ValueError("Unexpected execution provider")
        sess.disable_fallback()
        shape = {x.name: x.shape for x in sess.get_inputs()}
        expected = (
            {"input": ["None", 3, 112, 112]}
            if name == "identity"
            else {"source": [1, 512], "target": [1, 3, 256, 256]}
        )
        if shape != expected or any(x.type != "tensor(float)" for x in sess.get_inputs()):
            raise ValueError("Unexpected model input contract")
        trace[name] = dict(
            inputs=shape, outputs={x.name: [x.shape, x.type] for x in sess.get_outputs()}
        )
        models[name] = sess
    return models, trace


def infer(swap, embedding, target):
    """The sole inference call. No target identity encoder or weight control."""
    feed = {"source": normalized(embedding), "target": tensor(target)}
    output, mask, unmixed, source, tgt = swap.run(
        ["output", "mask", FACE, "source", "target"], feed
    )
    # ORT may alias a passthrough fetch to the memory of a numpy feed without
    # keeping the Python owner alive. Copy *before* the local feed can expire.
    src_copy, target_copy = source.copy(), tgt.copy()
    np.testing.assert_array_equal(src_copy, feed["source"])
    np.testing.assert_array_equal(target_copy, feed["target"])
    return dict(output=output, mask=mask, unmixed=unmixed, source=src_copy, target=target_copy)
