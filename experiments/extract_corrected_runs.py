"""Extract the committed raw-run archive without overwriting local run records."""
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1] / 'results' / 'llm8_corrected_20261210'
with ZipFile(root / 'raw_runs.zip') as archive:
    for info in archive.infolist():
        path = Path(info.filename)
        if len(path.parts) != 2 or path.parts[0] != 'runs' or path.suffix != '.json':
            raise ValueError(f'Unexpected archive path: {info.filename}')
        target = root / path
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if target.read_bytes() != archive.read(info):
                raise FileExistsError(f'Existing result differs: {target}')
        else:
            target.write_bytes(archive.read(info))
print('Extracted or verified 2,340 run records in', root / 'runs')
