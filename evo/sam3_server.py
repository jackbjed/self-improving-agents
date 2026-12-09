"""The sam3_text service: text-prompted SAM3 segmentation (facebook/sam3 through Hugging Face
transformers) over local HTTP. It runs in the SAM3 environment (envs/sam3.txt), is started by
`python -m evo.services start sam3_text`, and imports nothing of this package.

    GET  /ping      -> "ok"
    POST /segment   np.savez body: image (H, W, 3) uint8, phrase (str) -> np.savez_compressed: masks
                    (K, H, W) bool, scores (K,) float32: the detections scoring at least
                       --conf, best first

Inference is the documented transformers SAM3 pipeline (processor, model,
post_process_instance_segmentation) under bfloat16 autocast, one request at a time.
"""

import argparse
import io
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from transformers import Sam3Model, Sam3Processor

MODEL_ID = "facebook/sam3"
REVISION = "3c879f39826c281e95690f02c7821c4de09afae7"  # the weights the experiments used
MASK_THRESHOLD = 0.5


def load(revision):
    model = Sam3Model.from_pretrained(MODEL_ID, revision=revision).to("cuda").eval()
    return model, Sam3Processor.from_pretrained(MODEL_ID, revision=revision)


def detect(model, processor, image, phrase, conf):
    """-> masks (K, H, W) bool, scores (K,) float32: the detections of `phrase` scoring at least
    conf, best first."""
    inputs = processor(images=Image.fromarray(image), text=phrase, return_tensors="pt").to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        outputs = model(**inputs)
    found = processor.post_process_instance_segmentation(
        outputs,
        threshold=conf,
        mask_threshold=MASK_THRESHOLD,
        target_sizes=inputs["original_sizes"].tolist(),
    )[0]
    scores = found["scores"].float().cpu().numpy().reshape(-1)
    masks = found["masks"].cpu().numpy().astype(bool).reshape(len(scores), *image.shape[:2])
    best = np.argsort(-scores)
    return masks[best], scores[best]


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _reply(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path != "/ping":
            return self.send_error(404)
        self._reply(b"ok")

    def do_POST(self):
        if self.path != "/segment":
            return self.send_error(404)
        try:
            request = np.load(
                io.BytesIO(self.rfile.read(int(self.headers["Content-Length"]))), allow_pickle=False
            )
            masks, scores = self.server.segment(request["image"], str(request["phrase"]))
        except Exception as e:
            return self.send_error(500, f"{type(e).__name__}: {e}")
        out = io.BytesIO()
        np.savez_compressed(out, masks=masks, scores=scores)
        self._reply(out.getvalue())


def main():
    ap = argparse.ArgumentParser(description="the sam3_text service")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--conf", type=float, required=True, help="the lowest detection score returned")
    ap.add_argument(
        "--revision",
        default=REVISION,
        help="the facebook/sam3 revision (default: the experiments')",
    )
    a = ap.parse_args()
    model, processor = load(a.revision)
    lock = threading.Lock()

    def segment(image, phrase):
        with lock:
            return detect(model, processor, image, phrase, a.conf)

    server = ThreadingHTTPServer(("127.0.0.1", a.port), Handler)
    server.segment = segment
    print(f"sam3_text ready on :{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
