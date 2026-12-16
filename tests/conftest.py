"""Test environment: set before any lacuna import so config reads these and
never the developer's real .env (admin token, Upstash credentials)."""

import os
import tempfile

_tmp = tempfile.mkdtemp(prefix="lacuna-test-")
os.environ["LACUNA_ORG_DIR"] = os.path.join(_tmp, "orgdata")
os.environ["LACUNA_STORAGE"] = "local"
os.environ["LACUNA_TELEMETRY"] = "0"
os.environ["LACUNA_ADMIN_TOKEN"] = "test-admin-token"
os.environ["LACUNA_AZURE_API_KEY"] = "test-key"
os.environ["LACUNA_CORPUS"] = "0"
