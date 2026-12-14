# In-browser demo

`index.html`, `app.js` and `llc.js` run the whole pipeline in the browser with OpenCV.js and onnxruntime-web; no video leaves the computer.

The page expects the ONNX models in `models/camus/` (`unet.onnx`, `motion.onnx`, `stats.json`) and, optionally, example files in `examples/`. Create the models with

```bash
TPN_ALLOW_TEST=1 PYTHONPATH=. python -m scripts.export_release_models camus   # trained bundle -> release_models/camus/llc_camus.pt
TPN_ALLOW_TEST=1 PYTHONPATH=. python -m scripts.export_onnx camus             # -> release_models/camus/web/
```

or copy them from the Hugging Face Space. Then serve the folder, for example with `python -m http.server`, and open `index.html`. The weights are CC BY-NC-SA 4.0 (see `LICENSE-WEIGHTS.md`); the page code is MIT.
