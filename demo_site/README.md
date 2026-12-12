# HalluciDetect research demo

This is a static front-end demonstration of the project results. It compares the saved SE, SEP, and SE–SEP hybrid evaluation on the full test set and the length-controlled subset. Detector metrics are sourced from `results/fusion/se-sep.json`.

The page is a benchmark explorer, not a live hallucination-detection service. It does not send user text to a model or invent predictions for arbitrary text.

## Run locally

From the repository root:

```powershell
python -m http.server 8000 --directory demo_site
```

Then open <http://localhost:8000>.
