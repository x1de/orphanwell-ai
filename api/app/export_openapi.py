"""Write the OpenAPI schema; web/ generates its TypeScript types from it.
Usage: uv run python -m app.export_openapi ../web/openapi.json"""

import json
import sys

from app.main import app

with open(sys.argv[1], "w") as f:
    json.dump(app.openapi(), f, indent=2, sort_keys=True)
    f.write("\n")
