import subprocess
from pathlib import Path

import pytest

from app.config import ROOT, Settings
from app.core.secret_scan import env_secrets, files_to_scan, scan

KEY = "a1b2c3d4" * 4  # 32 hex, written so this file passes key scanners
HOST = "my-res." + "openai.azure" + ".com"  # built at runtime so this file passes the scan
ENV = f"AZURE_GPT4O_API_KEY={KEY}\nAZURE_GPT4O_BASE_URL=https://{HOST}/openai/v1\n"
ENV += "AZURE_GPT4O_DEPLOYMENT=gpt-4o\n"


@pytest.mark.unit
def test_finds_keys_and_hosts_and_reports_only_paths(tmp_path: Path) -> None:
    (tmp_path / ".env.azure").write_text(ENV)
    secrets = env_secrets(tmp_path / ".env.azure")
    assert b"gpt-4o" not in secrets  # deployment names are not secrets
    clean = tmp_path / "clean.log"
    clean.write_text('{"deployment": "gpt-4o", "host": "<redacted>"}')
    leaky = tmp_path / "leaky.jsonl"
    leaky.write_text(f'{{"auth": "{KEY}"}}')
    host = tmp_path / "host.txt"
    host.write_text(f"calling {HOST}")
    findings = scan([clean, leaky, host], secrets, tmp_path)
    assert {(f.path, f.kind) for f in findings} == {
        ("leaky.jsonl", "azure-env-value"),
        ("host.txt", "azure-env-value"),
        ("host.txt", "azure-host"),
    }
    assert KEY not in repr(findings)


@pytest.mark.integration
def test_canary_real_azure_values_appear_nowhere() -> None:
    """Loads the real `.env.azure` values in memory and checks every tracked file, log, result
    and the database; prints only file paths if it fails."""
    settings = Settings()
    secrets = env_secrets(settings.azure_env_file)
    if not secrets:
        pytest.skip("no real Azure endpoints file here")
    if subprocess.run(["git", "rev-parse"], cwd=ROOT, capture_output=True).returncode:
        pytest.skip("not a git checkout")
    extra = [ROOT / "results", ROOT / "runs", settings.data_dir / "traces"]
    extra += [settings.ledger_path, settings.data_dir / "dra.db"]
    findings = scan(files_to_scan(ROOT, extra), secrets, ROOT)
    assert [f"{f.kind}: {f.path}" for f in findings] == []
