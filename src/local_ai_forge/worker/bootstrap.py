"""Entry point of every worker process.

Started with `python -I`: the current folder, the script folder, PYTHONPATH and user
site-packages are all ignored, so a file named json.py or h2.py lying in some folder
cannot be imported by accident or on purpose. This package is then loaded from its own
location without adding anything to the import path.
"""

import importlib.util
import sys
from pathlib import Path


def load_package() -> None:
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("local_ai_forge", root / "__init__.py", submodule_search_locations=[str(root)])
    module = importlib.util.module_from_spec(spec)
    sys.modules["local_ai_forge"] = module
    spec.loader.exec_module(module)


if __name__ == "__main__":
    load_package()
    from local_ai_forge.worker.main import main

    raise SystemExit(main(sys.argv[1:]))
