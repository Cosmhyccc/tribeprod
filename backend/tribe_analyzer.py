"""
TRIBE v2 Analyzer
Wraps Facebook's TRIBE v2 model for brain activation prediction from video.
Falls back to mock data if model is unavailable.
"""

import os
import shutil
import numpy as np
import random
from dataclasses import dataclass
from typing import Dict, Optional

# Use imageio-ffmpeg's bundled binary (compatible version)
# Don't override with system ffmpeg — version mismatches break the parser
if not os.environ.get("IMAGEIO_FFMPEG_EXE"):
    try:
        import imageio_ffmpeg
        os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass

# Vertex ranges for fsaverage5 (~20k vertices total)
# These are simplified approximations of functional brain regions
BRAIN_REGIONS = {
    "Visual Cortex": {
        "range": (0, 3000),
        "description": "attention, visual processing",
        "icon": "👁"
    },
    "Auditory Cortex": {
        "range": (3001, 5000),
        "description": "audio engagement",
        "icon": "👂"
    },
    "Prefrontal Cortex": {
        "range": (5001, 8000),
        "description": "decision making, cognitive load",
        "icon": "🧠"
    },
    "Temporal Cortex": {
        "range": (8001, 11000),
        "description": "language, memory, narrative",
        "icon": "💬"
    },
    "Parietal Cortex": {
        "range": (11001, 14000),
        "description": "spatial attention, multisensory",
        "icon": "🔀"
    },
    "Motor Cortex": {
        "range": (14001, 16000),
        "description": "embodied response, action tendency",
        "icon": "⚡"
    },
    "Limbic/Reward": {
        "range": (16001, 18000),
        "description": "emotion, reward, dopamine",
        "icon": "❤️"
    },
    "Default Mode Network": {
        "range": (18001, 20483),
        "description": "self-referential, story absorption",
        "icon": "🌀"
    },
}


@dataclass
class RegionActivation:
    name: str
    description: str
    mean_activation: float
    peak_activation: float
    std_activation: float
    normalized: float  # 0-1 for virality scoring


def compute_virality_score(regions: Dict[str, RegionActivation]) -> int:
    """
    Virality score formula (0-100):
    - Visual Cortex: 0.20 (visual hook strength)
    - Limbic/Reward: 0.25 (emotional response - highest weight)
    - Prefrontal Cortex: 0.15 (cognitive engagement)
    - Temporal Cortex: 0.20 (narrative/story processing)
    - Default Mode Network used as proxy for reward when limbic is mapped separately
    """
    visual = regions.get("Visual Cortex", None)
    limbic = regions.get("Limbic/Reward", None)
    prefrontal = regions.get("Prefrontal Cortex", None)
    temporal = regions.get("Temporal Cortex", None)
    dmn = regions.get("Default Mode Network", None)

    v = visual.normalized if visual else 0.5
    l = limbic.normalized if limbic else 0.5
    p = prefrontal.normalized if prefrontal else 0.5
    t = temporal.normalized if temporal else 0.5
    d = dmn.normalized if dmn else 0.5

    raw = (
        v * 0.20 +
        l * 0.25 +
        p * 0.15 +
        t * 0.20 +
        d * 0.20
    )
    # raw is 0.0–1.0 weighted average, scale to 0-100
    score = int(round(raw * 100))
    return max(0, min(100, score))


def _map_activations_to_regions(activations: np.ndarray) -> Dict[str, RegionActivation]:
    """Map raw vertex activations to brain regions."""
    regions = {}
    all_values = []

    # Collect all values for global normalization
    for region_name, info in BRAIN_REGIONS.items():
        start, end = info["range"]
        end = min(end, len(activations) - 1)
        if start >= len(activations):
            region_vals = np.array([0.0])
        else:
            region_vals = activations[start:end + 1]
        all_values.append(region_vals)

    # Global min/max for normalization
    global_all = np.concatenate(all_values)
    global_min = float(global_all.min())
    global_max = float(global_all.max())
    global_range = global_max - global_min if global_max != global_min else 1.0

    for region_name, info in BRAIN_REGIONS.items():
        start, end = info["range"]
        end = min(end, len(activations) - 1)
        if start >= len(activations):
            region_vals = np.array([0.0])
        else:
            region_vals = activations[start:end + 1]

        mean_act = float(region_vals.mean())
        peak_act = float(region_vals.max())
        std_act = float(region_vals.std())
        normalized = (mean_act - global_min) / global_range

        regions[region_name] = RegionActivation(
            name=region_name,
            description=info["description"],
            mean_activation=round(mean_act, 4),
            peak_activation=round(peak_act, 4),
            std_activation=round(std_act, 4),
            normalized=round(normalized, 4),
        )

    return regions


def _generate_mock_activations(seed: Optional[int] = None) -> np.ndarray:
    """Generate realistic-looking mock fMRI activations for development/testing."""
    rng = np.random.RandomState(seed if seed is not None else random.randint(0, 99999))

    # Base noise
    n_vertices = 20484
    activations = rng.randn(n_vertices) * 0.3

    # Simulate region-specific boosts to make it interesting
    region_boosts = {
        (0, 3000): rng.uniform(0.4, 1.2),       # Visual - usually high
        (3001, 5000): rng.uniform(0.2, 0.9),     # Auditory
        (5001, 8000): rng.uniform(0.1, 0.7),     # Prefrontal
        (8001, 11000): rng.uniform(0.2, 0.8),    # Temporal
        (11001, 14000): rng.uniform(0.1, 0.6),   # Parietal
        (14001, 16000): rng.uniform(0.05, 0.5),  # Motor
        (16001, 18000): rng.uniform(0.3, 1.1),   # Limbic/Reward - often high
        (18001, 20483): rng.uniform(0.1, 0.7),   # DMN
    }

    for (start, end), boost in region_boosts.items():
        end = min(end, n_vertices - 1)
        activations[start:end + 1] += boost + rng.randn(end - start + 1) * 0.1

    return activations.astype(np.float32)


class TribeAnalyzer:
    def __init__(self):
        self.model = None
        self.mock_mode = False
        self._load_model()

    def _load_model(self):
        """Try to load TRIBE v2 model. Falls back to mock mode if unavailable."""
        if os.environ.get("TRIBE_MOCK") == "1":
            print("[TribeAnalyzer] TRIBE_MOCK=1 — running in mock mode.")
            self.mock_mode = True
            return
        try:
            from tribev2 import TribeModel  # noqa
            cache_dir = os.path.join(os.path.dirname(__file__), ".tribe_cache")
            self.model = TribeModel.from_pretrained("facebook/tribev2", cache_folder=cache_dir)
            self.mock_mode = False
            print("[TribeAnalyzer] TRIBE v2 model loaded successfully.")
        except ImportError:
            print("[TribeAnalyzer] tribev2 package not installed. Running in mock mode.")
            self.mock_mode = True
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[TribeAnalyzer] Could not load TRIBE v2 model: {e}. Running in mock mode.")
            self.mock_mode = True

    def analyze(self, video_path: str) -> dict:
        """
        Analyze a video file and return brain activation data.

        Returns:
            dict with keys: regions, virality_score, activation_summary, mock_mode
        """
        if self.mock_mode:
            return self._mock_analyze(video_path)

        try:
            return self._real_analyze(video_path)
        except Exception as e:
            print(f"[TribeAnalyzer] Real analysis failed: {e}. Falling back to mock.")
            result = self._mock_analyze(video_path)
            result["warning"] = f"TRIBE v2 inference failed ({str(e)}). Showing mock data."
            return result

    def _real_analyze(self, video_path: str) -> dict:
        """Run actual TRIBE v2 inference."""
        import subprocess as _sp, json as _json, pandas as _pd
        from tribev2.demo_utils import get_audio_and_text_events as _get_events

        # Use system ffprobe to get duration+fps — bypasses moviepy/imageio-ffmpeg probe
        probe = _sp.run(
            ["/opt/homebrew/bin/ffprobe", "-v", "quiet", "-print_format", "json",
             "-show_streams", "-select_streams", "v:0", video_path],
            capture_output=True, timeout=30,
        )
        if probe.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {probe.stderr.decode('utf-8', errors='replace')[-500:]}")
        info = _json.loads(probe.stdout)
        streams = info.get("streams", [])
        if not streams:
            raise RuntimeError("ffprobe found no video stream")
        s = streams[0]
        duration = float(s.get("duration", 0) or s.get("tags", {}).get("DURATION", 0))
        fps_str = s.get("r_frame_rate", "30/1")
        num, den = fps_str.split("/")
        fps = float(num) / float(den)
        print(f"[TribeAnalyzer] ffprobe: duration={duration:.2f}s fps={fps:.2f}")

        # Build events dataframe with pre-known duration+fps → skips VideoFileClip probe
        event = {
            "type": "Video",
            "filepath": video_path,
            "start": 0,
            "timeline": "default",
            "duration": duration,
            "frequency": fps,
            "subject": "default",
        }
        events = _get_events(_pd.DataFrame([event]))
        preds, _segments = self.model.predict(events)

        # preds is (n_segments, n_vertices) — average across time to get per-vertex activations
        activations = np.array(preds).mean(axis=0).flatten()

        regions = _map_activations_to_regions(activations)
        virality_score = compute_virality_score(regions)
        activation_summary = _build_activation_summary(regions)

        return {
            "regions": _regions_to_list(regions),
            "virality_score": virality_score,
            "activation_summary": activation_summary,
            "vertex_activations": _normalize_vertex_activations(activations),
            "mock_mode": False,
        }

    def _mock_analyze(self, video_path: str) -> dict:
        """Return realistic mock data for development/testing."""
        # Use video path as seed for reproducible results per file
        seed = abs(hash(video_path)) % 100000
        activations = _generate_mock_activations(seed=seed)

        regions = _map_activations_to_regions(activations)
        virality_score = compute_virality_score(regions)
        activation_summary = _build_activation_summary(regions)

        return {
            "regions": _regions_to_list(regions),
            "virality_score": virality_score,
            "activation_summary": activation_summary,
            "vertex_activations": _normalize_vertex_activations(activations),
            "mock_mode": True,
            "mock_message": "TRIBE v2 model not loaded. Showing simulated brain activation data for demo purposes.",
        }


def _normalize_vertex_activations(activations: np.ndarray) -> list:
    """Normalize per-vertex activations to [0, 1] using robust percentile scaling."""
    p5  = float(np.percentile(activations, 5))
    p95 = float(np.percentile(activations, 95))
    r = p95 - p5 if p95 != p5 else 1.0
    normalized = np.clip((activations - p5) / r, 0.0, 1.0)
    return [round(float(v), 3) for v in normalized]


def _build_activation_summary(regions: Dict[str, RegionActivation]) -> str:
    """Build a concise text summary of activations for Claude."""
    lines = []
    sorted_regions = sorted(regions.items(), key=lambda x: x[1].normalized, reverse=True)
    for name, r in sorted_regions:
        pct = int(r.normalized * 100)
        lines.append(f"- {name} ({r.description}): {pct}% activation (mean={r.mean_activation:.3f}, peak={r.peak_activation:.3f})")
    return "\n".join(lines)


def _regions_to_list(regions: Dict[str, RegionActivation]) -> list:
    """Convert region dict to JSON-serializable list."""
    result = []
    for name, r in regions.items():
        result.append({
            "name": r.name,
            "description": r.description,
            "mean_activation": r.mean_activation,
            "peak_activation": r.peak_activation,
            "std_activation": r.std_activation,
            "normalized": r.normalized,
            "percent": int(r.normalized * 100),
        })
    return result
