# AI Firewall

A Machine Learning project for detecting prompt injection. Enter a prompt in the web interface and see its predicted label, injection probability, confidence and decision.

## One-command startup (Bash)

After cloning the repository, run:

```bash
./run.sh
```

This installs locked dependencies, trains the models, registers and exports the champion, then starts the web API (8000) and Jupyter Lab (8888) concurrently. Both listen on the local network by default; use `HOST=127.0.0.1 ./run.sh` for local-only access. Jupyter retains its normal token/password protection. Press Ctrl+C to stop both services. Stop any existing services on these ports before starting the script. Each run retrains the models; use the manual commands below if you only need to start the applications.

## Cloudflare Quick Tunnel (optional)

Install [cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/) and curl, then run:

```bash
./run.sh --tunnel
```

Both applications bind to loopback in this mode. Once the API health check succeeds, the script starts a temporary HTTPS Quick Tunnel for port 8000. Copy the `trycloudflare.com` URL printed by cloudflared. No Cloudflare account or domain is required for this demo. Anyone with the URL can reach the API and web interface, so do not submit sensitive data. The URL changes on restart, and Ctrl+C closes the tunnel and stops both applications.

Jupyter on port 8888 is **not** exposed through the Quick Tunnel. Keep its authentication enabled; for remote notebook access, use a separately configured authenticated tunnel with Cloudflare Access. Do not expose an unauthenticated notebook.

See [Quick Tunnel documentation](https://developers.cloudflare.com/tunnel/get-started/quick-tunnels/) for limitations.

## Quick start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```bash
git clone https://github.com/0PeterAdel/AI_Firewall.git
cd AI_Firewall
uv sync --python 3.13
uv run train
uv run register
uv run export
uv run fastapi run src/ai_firewall/api.py --host 127.0.0.1 --port 8000
```

Open http://127.0.0.1:8000/ for the demo, or /docs for Swagger. Try the built-in test scenarios.

## Notebook

```bash
uv run jupyter lab
```

Open AI_Firewall.ipynb. The notebook covers all five course sections and includes executed results. Use the notebook or CLI training workflow to avoid duplicate runs.

## LAN demo

Use a trusted local network only. Start FastAPI with --host 0.0.0.0 and Jupyter with:

```bash
uv run jupyter lab --ip=0.0.0.0 --port=8888 --no-browser
```

Keep Jupyter authentication enabled. Do not expose Jupyter to the public internet without authentication. Use the optional Quick Tunnel only for temporary AI Firewall demos.

## Results

| Split | Rows |
|---|---:|
| Training | 12,104 |
| Validation | 3,027 |
| External test | 662 |

Nine configurations across Logistic Regression, Decision Tree and Random Forest were compared. The champion was Logistic Regression (C=1): validation accuracy 96.07%, F1 95.56%; external accuracy 75.08%. External abstention rate: 13.44%.

Labels: 0 = benign, 1 = injection. The classifier predicts at probability 0.5; below 60% confidence it abstains (REJECT), otherwise ALLOW or BLOCK. Confidence is not a calibrated security guarantee. The long multiline demo intentionally illustrates a false positive.

## Docker

After training, registering and exporting:

```bash
docker build -t ai-firewall .
docker run --rm -p 127.0.0.1:8000:8000 ai-firewall
```

## Project structure

- AI_Firewall.ipynb: course notebook with results
- src/ai_firewall/: data, training, registry, export, inference, API and HTML UI
- tests/: unit tests (uv run pytest -q)
- scripts/: Docker integration test
- pyproject.toml and uv.lock: reproducible dependencies

## Data sources

- [S-Labs prompt injection dataset](https://huggingface.co/datasets/S-Labs/prompt-injection-dataset): train and validation.
- [Deepset prompt injections](https://huggingface.co/datasets/deepset/prompt-injections): independent external evaluation.

The training command downloads data and generates local artifacts; raw data, environments, model binaries and MLflow databases are not committed. This is an educational classifier, not a complete AI security system.
