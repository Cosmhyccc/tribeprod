"""
TribeVideos FastAPI Backend
Neural virality prediction using TRIBE v2 + Claude interpretation.
"""

import os
import subprocess
import tempfile
import shutil
from pathlib import Path

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Load .env from project root if present
_env_path = Path(__file__).parent.parent / ".env"
if _env_path.exists():
    with open(_env_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, _, value = line.partition("=")
                os.environ.setdefault(key.strip(), value.strip())

from tribe_analyzer import TribeAnalyzer
from claude_interpreter import interpret

app = FastAPI(title="TribeVideos", description="Neural virality prediction")

analyzer = TribeAnalyzer()

# Cache brain mesh so we only load it once
_mesh_cache = None

# Mount static files
_static_dir = Path(__file__).parent.parent / "static"
if _static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(_static_dir)), name="static")


@app.get("/", response_class=HTMLResponse)
async def serve_index():
    """Serve the main SPA."""
    index_path = Path(__file__).parent.parent / "static" / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="index.html not found")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {
        "status": "ok",
        "tribe_model_loaded": not analyzer.mock_mode,
        "mock_mode": analyzer.mock_mode,
    }


@app.get("/mesh")
async def get_brain_mesh():
    """Return fsaverage5 brain surface mesh for 3D visualization."""
    global _mesh_cache
    if _mesh_cache is not None:
        return JSONResponse(_mesh_cache)
    try:
        from nilearn.datasets import load_fsaverage

        fs5 = load_fsaverage("fsaverage5")

        def load_surf(mesh):
            verts = mesh.coordinates   # (N, 3) float32
            faces = mesh.faces         # (M, 3) int32
            return {
                "vertices": [[round(float(v), 1) for v in row] for row in verts],
                "faces":    [list(map(int, row)) for row in faces],
            }

        _mesh_cache = {
            "left":  load_surf(fs5.pial.parts["left"]),
            "right": load_surf(fs5.pial.parts["right"]),
        }
        return JSONResponse(_mesh_cache)
    except ImportError:
        raise HTTPException(status_code=503, detail="Install nilearn: pip install nilearn")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Mesh load failed: {e}")


@app.post("/analyze")
async def analyze_video(file: UploadFile = File(...)):
    """
    Analyze a video file using TRIBE v2 and Claude.

    Accepts any video file upload, runs brain activation prediction,
    and returns neurological analysis with virality score.
    """
    # Validate file type loosely
    content_type = file.content_type or ""
    filename = file.filename or "video"
    if not (
        content_type.startswith("video/")
        or filename.lower().endswith((".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"))
    ):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid video file (mp4, mov, avi, mkv, webm)."
        )

    # Save to temp file
    suffix = Path(filename).suffix or ".mp4"
    tmp_file = None
    mp4_file = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp_file = tmp.name
            shutil.copyfileobj(file.file, tmp)

        # Transcode to clean H264 MP4 so imageio-ffmpeg can always probe metadata
        mp4_file = tmp_file.rsplit(".", 1)[0] + "_tc.mp4"
        try:
            tc = subprocess.run(
                ["/opt/homebrew/bin/ffmpeg", "-y", "-i", tmp_file,
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                 "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart",
                 mp4_file],
                capture_output=True, timeout=180,
            )
            tc_ok = tc.returncode == 0 and os.path.exists(mp4_file) and os.path.getsize(mp4_file) > 1000
            if tc_ok:
                print(f"[transcode] OK → {mp4_file} ({os.path.getsize(mp4_file)//1024}KB)")
                analyze_path = mp4_file
            else:
                stderr_tail = tc.stderr.decode("utf-8", errors="replace")[-800:]
                print(f"[transcode] FAILED rc={tc.returncode} stderr: {stderr_tail}")
                analyze_path = tmp_file
        except Exception as tc_err:
            print(f"[transcode] Exception: {tc_err}")
            analyze_path = tmp_file

        # Run TRIBE v2 analysis
        analysis = analyzer.analyze(analyze_path)

        # Get Claude interpretation
        interpretation = interpret(
            activation_summary=analysis["activation_summary"],
            virality_score=analysis["virality_score"],
            regions=analysis["regions"],
        )

        response = {
            "regions": analysis["regions"],
            "virality_score": analysis["virality_score"],
            "activation_summary": analysis["activation_summary"],
            "interpretation": interpretation,
            "mock_mode": analysis.get("mock_mode", False),
        }

        if "mock_message" in analysis:
            response["mock_message"] = analysis["mock_message"]
        if "warning" in analysis:
            response["warning"] = analysis["warning"]

        return JSONResponse(content=response)

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Analysis failed: {str(e)}")
    finally:
        if tmp_file and os.path.exists(tmp_file):
            os.unlink(tmp_file)
        if mp4_file and os.path.exists(mp4_file):
            os.unlink(mp4_file)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
