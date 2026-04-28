from pathlib import Path
from typing import Iterable


def ensure_directory(path: str | Path) -> Path:
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def list_pdf_files(directory: str | Path) -> list[Path]:
    return list(Path(directory).glob('**/*.pdf'))


def unique_sources(results: Iterable[dict]) -> list[dict]:
    seen = set()
    output = []
    for item in results:
        key = (item.get('metadata', {}).get('source_file'), item.get('metadata', {}).get('page'))
        if key not in seen:
            seen.add(key)
            output.append(item)
    return output
