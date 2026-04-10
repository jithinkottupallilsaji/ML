"""
Cloud storage integration — AWS S3.

Provides upload / download helpers with automatic local fallback when
AWS credentials are not configured (useful for offline development).

Cloud ML CA — National College of Ireland
"""
import os
import logging

logger = logging.getLogger(__name__)

try:
    import boto3
    from botocore.exceptions import NoCredentialsError, ClientError
    from boto3.exceptions import S3UploadFailedError
    BOTO3_AVAILABLE = True
except ImportError:
    BOTO3_AVAILABLE = False
    S3UploadFailedError = Exception


# ── Helpers ────────────────────────────────────────────────────────────────────

def _get_client(region: str):
    return boto3.client("s3", region_name=region)


def upload_file(local_path: str, bucket: str, s3_key: str,
                region: str = "eu-west-1") -> bool:
    """
    Upload *local_path* to s3://<bucket>/<s3_key>.
    Returns True on success, False on failure (credentials missing, etc.).
    """
    if not BOTO3_AVAILABLE:
        logger.warning("boto3 not installed — skipping S3 upload.")
        return False
    try:
        client = _get_client(region)
        client.upload_file(local_path, bucket, s3_key)
        logger.info("Uploaded %s → s3://%s/%s", local_path, bucket, s3_key)
        return True
    except NoCredentialsError:
        logger.warning("AWS credentials not found — skipping upload of %s.", local_path)
        return False
    except S3UploadFailedError as exc:
        logger.warning("S3 upload failed (invalid credentials or bucket) — skipping: %s", exc)
        return False
    except ClientError as exc:
        logger.warning("S3 ClientError — skipping upload: %s", exc)
        return False


def download_file(bucket: str, s3_key: str, local_path: str,
                  region: str = "eu-west-1") -> bool:
    """
    Download s3://<bucket>/<s3_key> to *local_path*.
    Returns True on success, False on failure.
    """
    if not BOTO3_AVAILABLE:
        logger.warning("boto3 not installed — skipping S3 download.")
        return False
    try:
        os.makedirs(os.path.dirname(local_path) or ".", exist_ok=True)
        client = _get_client(region)
        client.download_file(bucket, s3_key, local_path)
        logger.info("Downloaded s3://%s/%s → %s", bucket, s3_key, local_path)
        return True
    except NoCredentialsError:
        logger.warning("AWS credentials not found — using local file %s.", local_path)
        return False
    except ClientError as exc:
        logger.error("S3 ClientError: %s", exc)
        return False


def ensure_bucket(bucket: str, region: str = "eu-west-1") -> bool:
    """Create the S3 bucket if it does not already exist."""
    if not BOTO3_AVAILABLE:
        return False
    try:
        client = _get_client(region)
        client.head_bucket(Bucket=bucket)
        logger.info("Bucket %s already exists.", bucket)
        return True
    except NoCredentialsError:
        logger.warning("AWS credentials not found — cannot create bucket.")
        return False
    except ClientError as exc:
        error_code = int(exc.response["Error"]["Code"])
        if error_code == 404:
            client.create_bucket(
                Bucket=bucket,
                CreateBucketConfiguration={"LocationConstraint": region},
            )
            logger.info("Created bucket: %s", bucket)
            return True
        logger.error("S3 ClientError: %s", exc)
        return False


def list_objects(bucket: str, prefix: str = "",
                 region: str = "eu-west-1") -> list:
    """List keys in *bucket* under *prefix*."""
    if not BOTO3_AVAILABLE:
        return []
    try:
        client = _get_client(region)
        resp = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
        return [obj["Key"] for obj in resp.get("Contents", [])]
    except (NoCredentialsError, ClientError) as exc:
        logger.warning("Could not list S3 objects: %s", exc)
        return []


# ── Pipeline helper ────────────────────────────────────────────────────────────

def sync_raw_data(raw_local: str, bucket: str, s3_key: str,
                  region: str = "eu-west-1") -> str:
    """
    Ensure raw data is available locally.

    Strategy:
      1. If the local file exists → upload to S3 (make cloud copy).
      2. If local file is missing → try downloading from S3.
      3. If both fail → raise FileNotFoundError.

    Returns the local path of the raw data file.
    """
    if os.path.exists(raw_local):
        logger.info("Raw data found locally at %s.", raw_local)
        upload_file(raw_local, bucket, s3_key, region)   # best-effort, never raises
        return raw_local

    logger.info("Raw data not found locally — attempting S3 download.")
    success = download_file(bucket, s3_key, raw_local, region)
    if success and os.path.exists(raw_local):
        return raw_local

    raise FileNotFoundError(
        f"Raw data not found locally ({raw_local}) and could not be "
        f"downloaded from s3://{bucket}/{s3_key}."
    )
