"""Storage service: private Supabase Storage in production + local instance/uploads fallback in dev."""

from __future__ import annotations

import logging
import os
import uuid
from pathlib import Path
from typing import Any

from flask import current_app, url_for
from supabase import Client, create_client

logger = logging.getLogger(__name__)


class StorageError(Exception):
    """Raised when an image upload, signed URL generation, or deletion fails."""


class StorageService:
    """Wrapper around Supabase Storage with automatic local-disk fallback when Supabase is unconfigured."""

    _client: Client | None = None

    @classmethod
    def is_supabase_configured(cls) -> bool:
        url = current_app.config.get("SUPABASE_URL", "").strip()
        key = current_app.config.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        return bool(url and key and "<project-ref>" not in url and "replace-with" not in key)

    @classmethod
    def _get_client(cls) -> Client:
        if cls._client is not None:
            return cls._client

        url = current_app.config.get("SUPABASE_URL", "").strip()
        key = current_app.config.get("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        if not url or not key:
            raise StorageError(
                "Supabase Storage is not configured. Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY."
            )

        cls._client = create_client(url, key)
        return cls._client

    @classmethod
    def _bucket_name(cls) -> str:
        return current_app.config.get("SUPABASE_STORAGE_BUCKET", "visiting-cards")

    @classmethod
    def _local_upload_root(cls) -> Path:
        root = Path(current_app.instance_path) / "uploads"
        root.mkdir(parents=True, exist_ok=True)
        return root

    @classmethod
    def upload_scan_image(
        cls,
        scan_id: str,
        file_bytes: bytes,
        extension: str,
        mime_type: str,
        side: str,
    ) -> str:
        """Upload/stage validated card image during scan under scans/<scan_id>/."""
        return cls._upload_bytes(
            rel_prefix=f"scans/{scan_id}",
            file_bytes=file_bytes,
            extension=extension,
            mime_type=mime_type,
            side=side,
        )

    @classmethod
    def upload_card_image(
        cls,
        contact_id: str,
        file_bytes: bytes,
        extension: str,
        mime_type: str,
        side: str,
    ) -> str:
        """Upload validated image bytes to Supabase Storage or local dev disk."""
        return cls._upload_bytes(
            rel_prefix=f"cards/{contact_id}",
            file_bytes=file_bytes,
            extension=extension,
            mime_type=mime_type,
            side=side,
        )

    @classmethod
    def _upload_bytes(
        cls,
        rel_prefix: str,
        file_bytes: bytes,
        extension: str,
        mime_type: str,
        side: str,
    ) -> str:
        safe_ext = extension.lower().lstrip(".")
        if safe_ext == "jpeg":
            safe_ext = "jpg"
        safe_side = "front" if side == "front" else "back"
        rel_path = f"{rel_prefix}/{uuid.uuid4().hex}_{safe_side}.{safe_ext}"

        if not cls.is_supabase_configured():
            dest = cls._local_upload_root() / rel_path
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(file_bytes)
            local_ref = f"local://{rel_path}"
            logger.info("Saved %s card image locally at %s", safe_side, local_ref)
            return local_ref

        try:
            client = cls._get_client()
            bucket = cls._bucket_name()
            client.storage.from_(bucket).upload(
                path=rel_path,
                file=file_bytes,
                file_options={
                    "content-type": mime_type,
                    "cache-control": "3600",
                    "upsert": "false",
                },
            )
            logger.info("Uploaded %s card image to %s/%s", safe_side, bucket, rel_path)
            return rel_path
        except StorageError:
            raise
        except Exception as exc:
            logger.exception("Failed to upload %s card image to Supabase Storage", safe_side)
            raise StorageError(f"Failed to upload {safe_side} card image.") from exc

    @classmethod
    def get_signed_url(cls, storage_path: str, expires_in: int | None = None) -> str | None:
        """Return a short-lived Supabase signed URL or authenticated local image route URL."""
        if not storage_path:
            return None

        if storage_path.startswith("local://"):
            rel = storage_path[len("local://") :]
            try:
                return url_for("contacts.local_image", rel_path=rel)
            except RuntimeError:
                return f"/contacts/local-image/{rel}"

        ttl = expires_in or int(current_app.config.get("SUPABASE_SIGNED_URL_EXPIRY", 300))
        try:
            client = cls._get_client()
            bucket = cls._bucket_name()
            response: Any = client.storage.from_(bucket).create_signed_url(storage_path, ttl)
            if isinstance(response, dict):
                return response.get("signedURL") or response.get("signedUrl")
            return getattr(response, "signed_url", None)
        except Exception:
            logger.exception("Failed to generate signed URL for %s", storage_path)
            return None

    @classmethod
    def resolve_local_path(cls, rel_path: str) -> Path | None:
        """Resolve a local storage relative path safely inside instance/uploads."""
        root = cls._local_upload_root().resolve()
        candidate = (root / rel_path).resolve()
        if not str(candidate).startswith(str(root) + os.sep) or not candidate.is_file():
            return None
        return candidate

    @classmethod
    def delete_objects(cls, storage_paths: list[str]) -> None:
        """Delete one or more objects from local disk or Supabase Storage."""
        local_paths = [p[len("local://") :] for p in storage_paths if p and p.startswith("local://")]
        remote_paths = [p for p in storage_paths if p and not p.startswith("local://")]

        for rel in local_paths:
            resolved = cls.resolve_local_path(rel)
            if resolved:
                try:
                    resolved.unlink(missing_ok=True)
                except OSError:
                    logger.exception("Failed to delete local image %s", resolved)

        if not remote_paths or not cls.is_supabase_configured():
            return

        try:
            client = cls._get_client()
            bucket = cls._bucket_name()
            client.storage.from_(bucket).remove(remote_paths)
            logger.info("Removed %d object(s) from %s", len(remote_paths), bucket)
        except Exception:
            logger.exception("Failed to delete Supabase storage objects %s", remote_paths)
