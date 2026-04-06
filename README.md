# TRIBE Videos

Neural virality prediction for video content using Meta's TRIBE v2 fMRI brain activation model.

Upload a video → get a virality score + 3D brain activation map + Claude interpretation.

## How it works

1. Video is uploaded and transcoded to H264
2. Meta TRIBE v2 runs inference — predicts fMRI brain activations across 20,484 cortical vertices
3. Activations are mapped to brain regions (visual, limbic, prefrontal, etc.) and scored
4. Claude generates a human-readable interpretation
5. Three.js renders a real-time 3D brain activation map

## Stack

- **Backend**: FastAPI + Python 3.11
- **Model**: Meta TRIBE v2 (676MB, runs on CPU or GPU)
- **Frontend**: Vanilla JS + Three.js
- **AI**: Anthropic Claude API

## Local setup

```bash
python3.11 -m venv backend/venv
source backend/venv/bin/activate
pip install -r backend/requirements.txt
pip install git+https://github.com/facebookresearch/tribev2.git

cp .env.example .env
# Add your ANTHROPIC_API_KEY to .env

cd backend
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Cloud setup (recommended)

On a GPU instance (Lambda Labs A10 recommended):

```bash
git clone https://github.com/Cosmhyccc/tribeprod
cd tribeprod
bash setup.sh
cp .env.example .env && nano .env
cd backend && source venv/bin/activate
uvicorn main:app --host 0.0.0.0 --port 8000
```

## Environment variables

```
ANTHROPIC_API_KEY=your_key_here
TRIBE_MOCK=1  # optional: skip model loading for UI dev
```
