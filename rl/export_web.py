"""Prepares the main network and the megaminx's rules for docs/play.html, which runs in a web browser.

    pip install onnx onnxscript
    python -m rl.export_web             write docs/play/network.onnx and docs/play/rules.js

The weights are stored in half precision, which halves the download.
"""

import argparse
import json

from game.rules import ACTIONS, CIRCLE_DOTS, FACE_DOTS, FACE_NAMES, POSITIONS, STICKERS, TURNS
from game.style import COLOURS
from game.view_circles import CENTRES, HOME, RADII, SIZES, WAY
from game.view_megaminx import DEPTH, LABELS, LAYERS, NORMALS, PLACES, SIDE_FACE, SIDES, WALLS

HALF, FULL = 10, 1      # ONNX's numbers for float16 and float32


def rules_js():
    """The game's tables, and the shapes of both views, as a JavaScript module."""
    def tidy(value):
        """Plain lists, with points rounded: the page doesn't need more."""
        if hasattr(value, "tolist"):
            value = value.tolist()
        if isinstance(value, (set, frozenset)):
            value = sorted(value)
        if isinstance(value, (list, tuple)):
            return [tidy(part) for part in value]
        return round(value, 4) + 0.0 if isinstance(value, float) else value
    tables = {"NAMES": FACE_NAMES, "COLOURS": COLOURS, "ACTIONS": ACTIONS, "STICKERS": STICKERS, "CIRCLE_DOTS": CIRCLE_DOTS,
              "FACE_DOTS": FACE_DOTS, "TURNS": TURNS, "CENTRES": CENTRES, "RADII": RADII, "HOME": HOME, "SIZES": SIZES,
              "WAY": WAY, "NORMALS": NORMALS, "DEPTH": DEPTH, "SIDES": SIDES, "LABELS": LABELS,
              "SIDE_FACE": SIDE_FACE, "PLACES": PLACES, "LAYERS": LAYERS, "WALLS": WALLS}
    tables = {name: tidy(table) for name, table in tables.items()}
    lines = [f"export const {name} = {json.dumps(table, separators=(',', ':'))};" for name, table in tables.items()]
    return "\n".join(["// Written by rl/export_web.py from the game's tables. Don't edit it by hand.", *lines, ""])


def export(network, path):
    import numpy as np
    import onnx
    import torch
    from onnx import helper, numpy_helper

    batch = torch.export.Dim("batch", min=2, max=65536)
    program = torch.onnx.export(network, (torch.zeros(4, POSITIONS, dtype=torch.int32),), dynamo=True, opset_version=18, verbose=False,
                                input_names=["states"], output_names=["scores"],
                                dynamic_shapes=({0: batch},))
    model = program.model_proto         # a new copy each time it's read
    graph = model.graph
    casts = []
    for tensor in graph.initializer:
        if tensor.data_type == FULL and len(tensor.dims) and np.prod(tensor.dims) > 64:
            name, values = tensor.name, numpy_helper.to_array(tensor)
            tensor.CopyFrom(numpy_helper.from_array(values.astype(np.float16), name + "_half"))
            casts.append(helper.make_node("Cast", [name + "_half"], [name], to=FULL))
    nodes = casts + list(graph.node)
    del graph.node[:], graph.value_info[:]
    graph.node.extend(nodes)
    del model.metadata_props[:], graph.metadata_props[:]
    for node in graph.node:             # notes about the source code, including local file paths
        del node.metadata_props[:]
        node.doc_string = ""
    onnx.checker.check_model(model)
    path.write_bytes(model.SerializeToString())


def main():
    from rl.live import MAIN_RUN, ROOT, load_network

    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=MAIN_RUN)
    args = parser.parse_args()
    folder = ROOT / "docs" / "play"
    folder.mkdir(exist_ok=True)
    (folder / "rules.js").write_text(rules_js(), encoding="utf-8", newline="\n")
    network, _ = load_network(args.run)
    export(network, folder / "network.onnx")
    print(f"Wrote {folder / 'network.onnx'} ({(folder / 'network.onnx').stat().st_size / 1e6:.1f} MB) and rules.js")


if __name__ == "__main__":
    main()
