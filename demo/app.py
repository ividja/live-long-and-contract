"""Hugging Face Space demo (Gradio, CPU): upload an apical four-chamber echo video, get the optical-flow area change, the Penrose-Noether wedge map and the deviation score.
The Space repository contains this file, requirements.txt, and copies of src/ and inference/ from the code repository. The model is downloaded from the model hub.
Research use only; not for clinical decisions."""
import json
import os
import tempfile

import cv2
import gradio as gr
import numpy as np

from inference.core import Bundle
from inference.predict import draw
from inference.preprocess import find_ed_es, read_video, square112, window

MODEL_REPO = os.environ.get("LLC_MODEL_REPO", "JPM-LAS-2024/live-long-and-contract-camus")
MODEL_FILE = os.environ.get("LLC_MODEL_FILE", "llc_camus.pt")


def load_bundle():
    if os.path.exists(MODEL_FILE):
        return Bundle(MODEL_FILE)
    from huggingface_hub import hf_hub_download
    return Bundle(hf_hub_download(MODEL_REPO, MODEL_FILE, token=os.environ.get("HF_TOKEN")))


BUNDLE = load_bundle()


def run(video, ed, es, outline=None):
    f112 = square112(read_video(video))
    if ed is None or es is None or int(es) <= int(ed):
        ed, es = find_ed_es(f112, BUNDLE.unet_area_curve)
    ed, es = int(ed), min(int(es), len(f112) - 1)
    win = window(f112, ed, es); mask = None
    if outline:  # optional binary ED outline image of the video's frame size
        m = cv2.imread(outline, cv2.IMREAD_GRAYSCALE); mask = square112(m[None].astype(np.float32))[0] > 127
    res = BUNDLE.score(win, mask)
    png = os.path.join(tempfile.mkdtemp(), "result.png"); draw(win, res, png)
    summary = {"ED outline": "given" if outline else "U-Net (automatic)", "ED frame": ed, "ES frame": es, "area change (optical flow)": round(res["area_change_flow"], 3),
               "normal training hearts that contract less (%)": round(res["deficit_percentile_in_normals"], 1),
               "deviation score": round(res["deviation"], 2), "deviation, 95th percentile of normal hearts": round(res["deviation_threshold_95"], 2),
               "wedge scores (z vs normal; higher = less motion)": np.round(res["wedge_z"], 2).tolist()}
    return png, json.dumps(summary, indent=1)


# examples: CAMUS half sequences run from ED (first frame) to ES (last frame); their frame numbers are given in examples/frames.json
FR = json.load(open("examples/frames.json")) if os.path.exists("examples/frames.json") else {}
EXAMPLES = [[os.path.join("examples", f), *FR.get(f, (None, None)), os.path.join("examples", f.replace(".mp4", "_ED_outline.png"))] for f in sorted(os.listdir("examples")) if f.endswith(".mp4")] if os.path.isdir("examples") else None
demo = gr.Interface(
    fn=run, inputs=[gr.Video(label="Apical four-chamber video"), gr.Number(label="ED frame (optional)", precision=0), gr.Number(label="ES frame (optional)", precision=0), gr.Image(label="ED outline (optional binary mask, frame size)", type="filepath")],
    outputs=[gr.Image(label="ED outline and wedge map"), gr.Code(label="Scores", language="json")], examples=EXAMPLES,
    title="Live Long and Contract", description="Training-free optical flow and Penrose-Noether circuits trained on normal CAMUS hearts. "
    "Upload an ED outline, or the U-Net proposes one (less accurate). The examples come with the expert CAMUS outlines. Research use only, not for clinical decisions. Model licence CC BY-NC-SA 4.0 (non-commercial).")

if __name__ == "__main__":
    demo.launch()
