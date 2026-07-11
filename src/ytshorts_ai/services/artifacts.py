from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import boto3
from botocore.client import Config

from ytshorts_ai.config import settings


def idea_root_dir(idea_id: str) -> Path:
    root = settings.factory_root_path() / idea_id
    root.mkdir(parents=True, exist_ok=True)
    return root


def artifact_path(idea_id: str, *parts: str) -> Path:
    path = idea_root_dir(idea_id).joinpath(*parts)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def write_json_artifact(idea_id: str, relative_path: str, payload: Any) -> Path:
    path = artifact_path(idea_id, relative_path)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def read_json_artifact(idea_id: str, relative_path: str) -> Any:
    path = artifact_path(idea_id, relative_path)
    return json.loads(path.read_text(encoding="utf-8"))


def r2_enabled() -> bool:
    return all(
        [
            settings.cloudflare_account_id,
            settings.cloudflare_r2_access_key_id,
            settings.cloudflare_r2_secret_access_key,
            settings.cloudflare_r2_bucket_name,
            settings.cloudflare_public_base_url,
        ]
    )


def _r2_client():
    endpoint_url = f"https://{settings.cloudflare_account_id}.r2.cloudflarestorage.com"
    return boto3.client(
        "s3",
        endpoint_url=endpoint_url,
        aws_access_key_id=settings.cloudflare_r2_access_key_id,
        aws_secret_access_key=settings.cloudflare_r2_secret_access_key,
        config=Config(signature_version="s3v4"),
        region_name="auto",
    )


def upload_artifact(idea_id: str, path: Path, key_prefix: str = "shorts-factory") -> str:
    if not path.exists():
        raise FileNotFoundError(path)

    if not r2_enabled():
        return path.resolve().as_uri()

    try:
        rel_path = path.relative_to(idea_root_dir(idea_id)).as_posix()
    except ValueError:
        rel_path = f"external/{path.parent.name}/{path.name}"
    key = f"{key_prefix}/{idea_id}/{rel_path}"
    client = _r2_client()
    client.upload_file(str(path), settings.cloudflare_r2_bucket_name, key)
    return f"{settings.cloudflare_public_base_url.rstrip('/')}/{key}"
