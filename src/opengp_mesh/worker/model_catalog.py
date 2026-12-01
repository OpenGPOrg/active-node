"""Local GGUF model catalog indexed by model ID for ActiveWorkerServer."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional


class ModelCatalog:
    """Discovers and resolves local .gguf model files without hardcoding paths."""

    def __init__(
        self,
        models_dirs: Optional[Iterable[str | Path]] = None,
        model_paths: Optional[Iterable[str | Path]] = None,
    ) -> None:
        self._by_name: Dict[str, Path] = {}
        self._by_stem: Dict[str, Optional[Path]] = {}

        if models_dirs:
            for d in models_dirs:
                self.add_directory(d)
        if model_paths:
            for p in model_paths:
                self.add_file(p)

    def add_directory(self, directory: str | Path) -> None:
        dir_path = Path(directory).expanduser().resolve()
        if dir_path.is_file() and dir_path.suffix.lower() == ".gguf":
            self.add_file(dir_path)
            return
        if not dir_path.is_dir():
            return
        for gguf_path in sorted(dir_path.glob("*.gguf")):
            if gguf_path.is_file():
                self.add_file(gguf_path)

    def add_file(self, filepath: str | Path) -> None:
        resolved = Path(filepath).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Model file not found: {resolved}")
        name = resolved.name
        stem = resolved.stem
        self._by_name[name] = resolved
        if stem not in self._by_stem:
            self._by_stem[stem] = resolved
        elif self._by_stem[stem] != resolved:
            # Ambiguous stem across multiple directories/quantizations -> disable stem fallback
            self._by_stem[stem] = None

    def available_models(self) -> List[str]:
        return sorted(self._by_name.keys())

    def resolve(self, model_id: str) -> Optional[Path]:
        if model_id in self._by_name:
            return self._by_name[model_id]
        stem_hit = self._by_stem.get(model_id)
        if stem_hit is not None:
            return stem_hit
        basename = Path(model_id).name
        if basename in self._by_name:
            return self._by_name[basename]
        return None
