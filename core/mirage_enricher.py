import importlib.util
import json
import os
from pathlib import Path
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from core.model_registry import VisionEnricher, model_registry

MIRAGE_MODEL_ID = "cactus-compute/mirage-22m"
MIRAGE_ENV_MODEL_PATH = "VISION_TRANSFER_MIRAGE_MODEL_PATH"
MIRAGE_SINGLE_PASS_PROMPT = (
    "Return JSON with keys: objects (list of detected object labels), "
    "ocr_text (visible text string), scene_description (concise scene description)."
)


def _parse_raw_payload(raw_output: Any) -> Dict[str, Any]:
    if isinstance(raw_output, dict):
        return raw_output
    if not isinstance(raw_output, str):
        return {}
    text = raw_output.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _first_present(payload: Dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in payload and payload[key] is not None:
            return payload[key]
    return None


def _normalize_objects(raw_objects: Any) -> List[str]:
    if not isinstance(raw_objects, (list, tuple)):
        return []
    seen = set()
    normalized: List[str] = []
    for item in raw_objects:
        if not isinstance(item, str):
            continue
        label = item.strip().lower()
        if label and label not in seen:
            seen.add(label)
            normalized.append(label)
    return normalized


def _normalize_text(raw_value: Any) -> str:
    if not isinstance(raw_value, str):
        return ""
    return raw_value.strip()


def normalize_mirage_output(raw_output: Any) -> Dict[str, Any]:
    """Normalizes single-pass Mirage perception outputs into Item Metadata."""
    payload = _parse_raw_payload(raw_output)
    return {
        "objects": _normalize_objects(_first_present(payload, ("objects", "detected_objects", "labels", "tags"))),
        "ocr_text": _normalize_text(_first_present(payload, ("ocr_text", "ocr", "text"))),
        "scene_description": _normalize_text(
            _first_present(payload, ("scene_description", "caption", "description"))
        ),
    }


class MirageVisionEnricher(VisionEnricher):
    """VisionEnricher adapter for Cactus Compute's 22 MB Mirage edge VLM."""

    def __init__(
        self,
        model_id: str = MIRAGE_MODEL_ID,
        runtime_loader: Optional[Callable[[], Any]] = None,
        model_path: Optional[str] = None,
        trust_remote_code: bool = False,
    ):
        self.model_id = model_id
        self.trust_remote_code = bool(trust_remote_code)
        self._runtime_loader = runtime_loader
        self._model_path = model_path
        self._runtime: Any = None

    def _resolved_model_path(self) -> Optional[str]:
        return self._model_path or os.getenv(MIRAGE_ENV_MODEL_PATH)

    def check_availability(self) -> Tuple[bool, Optional[str]]:
        """Checks whether Mirage runtime and weights are available without loading them."""
        if self._runtime is not None or self._runtime_loader is not None:
            return True, None
        if importlib.util.find_spec("cactus") is None:
            return False, "Optional Mirage runtime package 'cactus' is not installed."
        weights_path = self._resolved_model_path()
        if not weights_path or not Path(weights_path).exists():
            return (
                False,
                f"Mirage model weights not found; set {MIRAGE_ENV_MODEL_PATH} to a valid weights path.",
            )
        return True, None

    @property
    def is_loaded(self) -> bool:
        return self._runtime is not None

    def load(self) -> None:
        if self.is_loaded:
            return
        if self._runtime_loader is not None:
            self._runtime = self._runtime_loader()
            return
        available, reason = self.check_availability()
        if not available:
            raise RuntimeError(reason or "Mirage runtime is unavailable.")
        import cactus  # type: ignore[import-not-found]

        self._runtime = _CactusMirageRuntime(cactus, self._resolved_model_path())

    def unload(self) -> None:
        self._runtime = None

    def enrich_image(self, image: Any) -> Dict[str, Any]:
        if not self.is_loaded:
            self.load()
        raw_output = self._runtime.infer(image, MIRAGE_SINGLE_PASS_PROMPT)
        return normalize_mirage_output(raw_output)


class _CactusMirageRuntime:
    """Thin adapter around the optional cactus runtime for single-pass VLM inference."""

    def __init__(self, cactus_module: Any, weights_path: Optional[str]):
        self._cactus = cactus_module
        self._handle = cactus_module.cactus_init(weights_path)

    def infer(self, image: Any, prompt: str) -> Any:
        return self._cactus.cactus_complete(self._handle, prompt, image=image)


model_registry.register_vision_enricher(MirageVisionEnricher())
