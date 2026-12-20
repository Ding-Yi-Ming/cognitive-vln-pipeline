"""Bundle JSON/Markdown reports and logs; weights/embeddings stay on the server."""
import argparse
from pathlib import Path
import zipfile
p = argparse.ArgumentParser()
p.add_argument('--runs', type=Path, default=Path('runs'))
p.add_argument('--output', type=Path, default=Path('static_map_results.zip'))
a = p.parse_args()
a.output.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(a.output, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for path in a.runs.rglob('*'):
        if path.is_file() and path.suffix in ('.json', '.md', '.log', '.txt', '.csv'):
            z.write(path, path.relative_to(a.runs))
print(a.output.resolve())
