# COVID-19 Report Analyser — Inference Backend

FastAPI + PyTorch service that powers the frontend's **Live Demo** tab. It loads
the trained `ResNet_CNN_weights.pth` and `ViT_weights.pth` and returns class
probabilities plus saliency heatmaps (GradCAM for the CNN, attention rollout for
the ViT).

## Endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | Service info + endpoint links |
| GET | `/api/health` | Service & model status (`ok` / `loading` / `degraded`) |
| POST | `/api/predict` | Multipart form: `file` (X-ray image), `model` (`both` \| `cnn` \| `vit`) |

Interactive docs at `/docs` (Swagger UI) once running.

## Run locally

```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --reload   # http://127.0.0.1:8000
```

> Use `python -m uvicorn` (not a bare `uvicorn`) so the server runs with the
> same interpreter you installed the requirements into.

Weights are resolved from `../outputs/` by default. You can override both the
**local path** and the **download URL** with env vars:

```text
CNN_WEIGHTS_PATH = C:\path\to\ResNet_CNN_weights.pth
VIT_WEIGHTS_PATH = C:\path\to\ViT_weights.pth
CNN_WEIGHTS_URL  = https://...   # used only if the local file is missing
VIT_WEIGHTS_URL  = https://...
```

The downloader (`app/weights.py`) supports direct URLs **and** Google Drive
share links (it performs Google's two-step "confirm" handshake for large files).
It uses only the Python standard library.

## Deploy to Render (free tier)

1. Push the latest `backend/` code to GitHub.
2. Go to https://render.com → **New → Blueprint**, connect the
   `er-ishita/Covid19_Report_Analyser` repo.
3. Render reads [`render.yaml`](render.yaml) and creates a **web service** that:
   - builds the Docker image (CPU PyTorch),
   - downloads the two `.pth` files from Google Drive at startup,
   - listens on `0.0.0.0:$PORT` (Render's port),
   - reports readiness at `/api/health`.
4. Once live, note the service URL (e.g.
   `https://covid19-report-analyser-api.onrender.com`).

Then point the hosted frontend at it — set the repository variable
`VITE_API_BASE_URL` to that URL (GitHub → repo **Settings → Secrets and
variables → Actions → Variables**) and re-run the Pages workflow.

### Notes

- **Free tier = 512 MB RAM.** PyTorch + the two small models fit, but it's
  tight; the service **spins down after ~15 min of inactivity** and cold-starts
  on the next request (first request may take 30–60 s while it downloads the
  weights and imports torch).
- The Google Drive URLs are share links, not secrets. For a more robust setup,
  upload the `.pth` files as **GitHub Release assets** and set
  `CNN_WEIGHTS_URL` / `VIT_WEIGHTS_URL` to those direct links instead.

## Deploy elsewhere

The `Dockerfile` is self-contained — any host that runs Docker works
(Railway, Fly.io, Hugging Face Spaces, GCP Cloud Run). Just set the four
`CNN_*` / `VIT_*` env vars and ensure the app can reach the weight URLs.

### Docker

```bash
cd backend
docker build -t covid19-report-analyser-api .
docker run -p 8000:8000 \
  -e CNN_WEIGHTS_URL="https://drive.google.com/file/d/1uQpDRe3bBrfgzEfrOfHGVRnRXQGs2z9N/view?usp=drive_link" \
  -e VIT_WEIGHTS_URL="https://drive.google.com/file/d/1jt2cQIBK6niAOIGoPV8BztsqHBYpFcB0/view?usp=drive_link" \
  covid19-report-analyser-api
```

### CPU vs GPU

The `Dockerfile` installs CPU-only PyTorch. For a GPU deployment, replace the
torch install step with the CUDA wheels and the service will use the GPU
automatically.

## CORS

CORS is open (`allow_origins=["*"]`) so the static frontend on any origin can
call it. Tighten this in `app/main.py` if you need to restrict origins.
