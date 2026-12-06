"""Batched CPU serving for TFT_GOAT CombatNet and its cold-start ONNX graph."""
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from core.combat import Backend, CombatBoard, CombatEstimate, CombatPair


FEATURES = ("champ_idx", "star", "items", "trait_vec")
BOARD_CAPACITY = 10
ARCHITECTURE = "tft_goat.CombatNet/d5358e9402569f745bea81b61c5aed0500c57d66"


class CombatFeatures(Protocol):
    n_champ: int
    n_trait: int
    signature: str

    def encode(self, board: CombatBoard) -> tuple: ...


def export_initial_combat_net(path: Path, encoder: CombatFeatures, *, seed: int = 0) -> Path:
    """Export the upstream architecture with independently initialized weights."""
    import numpy as np
    from onnx import TensorProto, checker, helper, numpy_helper, save

    rng = np.random.default_rng(seed)
    nodes = []
    tensors = []

    def parameter(name, arr):
        tensors.append(numpy_helper.from_array(np.asarray(arr), name))
        return name

    def node(kind, output, *inputs, **kwargs):
        nodes.append(helper.make_node(kind, inputs, [output], **kwargs))
        return output

    def linear(input_name, output, layer, fan_in, fan_out):
        limit = fan_in ** -0.5
        if not any(value.name == layer + "_w" for value in tensors):
            parameter(layer + "_w", rng.uniform(-limit, limit, (fan_out, fan_in)).astype(np.float32))
            parameter(layer + "_b", rng.uniform(-limit, limit, fan_out).astype(np.float32))
        return node("Gemm", output, input_name, layer + "_w", layer + "_b", transB=1)

    embedding = parameter("champ_embedding", rng.standard_normal((encoder.n_champ + 1, 16)).astype(np.float32))
    last = parameter("last_axis", np.array([-1], dtype=np.int64))
    minimum = parameter("min_champ", np.array(0, dtype=np.int64))
    maximum = parameter("max_champ", np.array(encoder.n_champ, dtype=np.int64))
    inputs = []
    representations = []
    for side in ("a", "b"):
        names = [f"{side}_{field}" for field in FEATURES]
        for name, dtype, width in zip(names, (TensorProto.INT64,) + (TensorProto.FLOAT,) * 3,
                                      (BOARD_CAPACITY,) * 3 + (encoder.n_trait,), strict=True):
            inputs.append(helper.make_tensor_value_info(name, dtype, ["batch", width]))
        champion, star, items, traits = names
        clipped = node("Clip", side + "_clipped", champion, minimum, maximum)
        embedded = node("Gather", side + "_embedded", embedding, clipped)
        star = node("Unsqueeze", side + "_star3", star, last)
        items = node("Unsqueeze", side + "_items3", items, last)
        joined = node("Concat", side + "_joined", embedded, star, items, axis=2)
        pooled = node("ReduceMean", side + "_pooled", joined, axes=[1], keepdims=0)
        full = node("Concat", side + "_full", pooled, traits, axis=1)
        hidden = node("Relu", side + "_first", linear(full, side + "_lin1", "board1", 18 + encoder.n_trait, 64))
        representations.append(node("Relu", side + "_encoded", linear(hidden, side + "_lin2", "board2", 64, 64)))
    a, b = representations
    difference = node("Sub", "board_difference", a, b)
    combined = node("Concat", "board_pair", a, b, difference, axis=1)
    relu = node("Relu", "head_activation", linear(combined, "head_hidden", "head1", 192, 128))
    logits = node("Squeeze", "logits", linear(relu, "head_output", "head2", 128, 1), last)
    node("Sigmoid", "win_probability", logits)
    output = helper.make_tensor_value_info("win_probability", TensorProto.FLOAT, ["batch"])
    graph = helper.make_graph(nodes, "TFT_GOAT_CombatNet", inputs, [output], initializer=tensors)
    model = helper.make_model(graph, ir_version=8, opset_imports=[helper.make_opsetid("", 13)])
    helper.set_model_props(model, {"architecture": ARCHITECTURE, "encoder": encoder.signature,
                                   "weights": "untrained", "seed": str(seed)})
    checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    save(model, path)
    return path


class OnnxCombatNet:
    def __init__(self, path: Path, encoder: CombatFeatures):
        import numpy as np
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.encoder = encoder
        self._array = np.array
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("architecture") != ARCHITECTURE or meta.get("encoder") != encoder.signature:
            raise ValueError("ONNX CombatNet metadata does not match the pinned architecture and season vocabulary")
        self.weights = meta.get("weights", "unknown")
        self.names = tuple(f"{side}_{field}" for side in ("a", "b") for field in FEATURES)
        self._run = self.session.run
        if tuple(item.name for item in self.session.get_inputs()) != self.names:
            raise ValueError("unexpected CombatNet feature signature")

    def evaluate_batch(self, pairs: Sequence[CombatPair]) -> tuple[CombatEstimate, ...]:
        if not pairs:
            return ()
        encode = self.encoder.encode
        rows_a = [encode(pair.a) for pair in pairs]
        rows_b = [encode(pair.b) for pair in pairs]
        features = (self._array(column) for side in (rows_a, rows_b) for column in zip(*side, strict=True))
        probabilities, = self._run(["win_probability"], dict(zip(self.names, features, strict=True)))
        if probabilities.shape != (len(pairs),):
            raise ValueError("unexpected CombatNet output batch shape")
        return tuple(CombatEstimate(backend=Backend.COMBAT_NET, win_probability=float(p)) for p in probabilities)
