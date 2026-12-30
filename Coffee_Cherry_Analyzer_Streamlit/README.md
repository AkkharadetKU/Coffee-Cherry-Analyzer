# Coffee Cherry Analyzer — Streamlit Web V1

Web interface using the existing Phase 1–6 algorithms, including Phase 6 V4.
No desktop Tkinter dependency. No research images or reference measurement data are included.

## Deploy to Streamlit Community Cloud

1. Extract the ZIP. Open the GitHub repository linked to your existing Streamlit starter app.
2. Check the repository visibility before uploading. A public repository exposes the analysis source code.
3. Upload **all files inside this folder** (not the ZIP) to the repository root.
   Preserve the filename of the active deployed entrypoint: if it differs from
   `streamlit_app.py`, use that exact filename for the provided Streamlit entrypoint
   or deploy with `streamlit_app.py` as the main file.
4. Commit to the branch used by the app (normally main).
5. Streamlit Community Cloud will rebuild using requirements.txt. Watch Manage app / Logs.
6. Try one red cherry photo first, then an optional matching Vernier CSV/XLSX.
   No secrets or API keys are needed.

For a new deployment: https://share.streamlit.io/ → Create app → use your GitHub
repository, correct branch, entrypoint `streamlit_app.py` → Deploy.
If choosing Python at deployment, Python 3.12 is recommended.
See https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## Run locally (optional)

Use a Python 3.12 environment:
```
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

## Usage / limits

- Upload up to 3 photos per run; each image at most 15 MB and 40 megapixels.
- Images should use the same board arrangement and calibration card as the desktop tool.
- Optional Vernier: sample_id = filename stem, cherry_id = actual matching ID,
  length_mm, width_mm. Do not pair by row order.
- Select a suitable maturity color model. Yellow maturity is not implemented.
- View size / maturity / surface overlay, per-fruit table, optional comparison,
  detailed values, and download CSV/ZIP.
- Results use isolated temporary directories removed after each run and session-state
  memory for display; they are not intentionally written to the GitHub repository.
  Cloud processing is not an assurance of confidentiality: only upload data you
  are allowed to process on the hosting service. Download before closing.
- Calibration, color matching and visual defect screening are still provisional.
- Resource usage depends on image count, board size, and Community Cloud limits.
- This package was checked for Python syntax and backend integration on Linux with
  the existing shape-axis calculation; Streamlit and OpenCV are not installed in
  the test environment. The actual UI and Cloud deployment have not been tested.
