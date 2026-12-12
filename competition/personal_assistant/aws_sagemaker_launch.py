#!/usr/bin/env python3
"""AWS Staging SageMaker Blackwell launcher, CodeBuild ECR mirror, and output retriever."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Mapping, Sequence
import hashlib
import io
import json
import os
from pathlib import Path
import re
import tarfile
import time
from typing import Any

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

import sys

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.eval_api_model import resolve_optional_env_key
from competition.personal_assistant.lora_merge import MODEL_PROFILES

DEFAULT_PROFILE = "staging"
DEFAULT_REGION = "us-east-1"
DEFAULT_CONFIG_PATH = Path.home() / ".config" / "halo-aws-staging.json"

PUBLIC_BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
PUBLIC_VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
ECR_BLACKWELL_REPO = "halo-blackwell"
ECR_BLACKWELL_TAG = "1.3.0"
ECR_VLLM_REPO = "halo-vllm"
ECR_VLLM_TAG = "pa-eval-1.3.0"
ECR_ENV_GRPO_REPO = "halo-env-grpo"
ECR_ENV_GRPO_TAG = "1.3.0"

SM_EXEC_ROLE_NAME = "halo-sagemaker-exec-role"
CB_ROLE_NAME = "halo-codebuild-role"
CB_PROJECT_NAME = "halo-ecr-mirror"
CODE_S3_KEY = "code/repo.tar.gz"

BOOTSTRAP_CMD = (
    "set -euo pipefail; "
    "mkdir -p /opt/ml/scratch/repo; "
    "tar -xzf /opt/ml/input/data/code/repo.tar.gz -C /opt/ml/scratch/repo; "
    "cd /opt/ml/scratch/repo; "
    "exec python3 -u -m competition.personal_assistant.sagemaker_runner"
)
assert len(BOOTSTRAP_CMD) <= 256

_BUNDLE_TOP_LEVELS: tuple[str, ...] = (
    "halo",
    "competition",
    "configs",
    "scripts",
    "jinja-templates",
    "examples",
    "pyproject.toml",
)
_EXCLUDED_DIR_NAMES = frozenset(
    {"__pycache__", ".git", ".pytest_cache", "tmp", "logs", "wandb", "outputs", "artifacts",
     "private-data-v2", "showcase", "node_modules", "dist"}
)
_EXCLUDED_FILE_SUFFIXES = (".pyc", ".pyo", ".DS_Store", ".jsonl", ".pt", ".safetensors", ".tar.gz", ".tar", ".zip", ".mp4")
_REDACTED = "<REDACTED>"


def sanitize_job_name(name: str, *, append_timestamp: bool = True, now_utc: float | None = None) -> str:
    """Return a valid SageMaker ``TrainingJobName`` matching ``^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$``."""
    cleaned = re.sub(r"[^a-zA-Z0-9-]+", "-", name.strip()).strip("-")
    cleaned = re.sub(r"-{2,}", "-", cleaned) or "job"
    if not cleaned[0].isalnum():
        cleaned = f"h-{cleaned}"
    if not cleaned.startswith("halo-"):
        cleaned = f"halo-{cleaned}"
    if append_timestamp:
        stamp = time.strftime("%m%d-%H%M%S", time.gmtime(now_utc if now_utc is not None else time.time()))
        max_stem = 63 - len(stamp) - 1
        cleaned = f"{cleaned[:max_stem].rstrip('-')}-{stamp}"
    return cleaned[:63].rstrip("-")


def should_skip_tar_path(rel_parts: tuple[str, ...], name: str) -> bool:
    """Return True when a repo file or directory must be excluded from S3 code bundles."""
    if any(part in _EXCLUDED_DIR_NAMES or part.startswith(".env") for part in rel_parts):
        return True
    if name.startswith(".env") or name.endswith(_EXCLUDED_FILE_SUFFIXES):
        return True
    return False


def build_checkout_tarball(repo_root: Path, out_path: Path) -> dict[str, Any]:
    """Archive Halo source, scripts, templates, and competition code without secrets or large artifacts."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    added_files = 0
    t0 = time.monotonic()
    with tarfile.open(out_path, "w:gz") as tf:
        for entry_name in _BUNDLE_TOP_LEVELS:
            target = repo_root / entry_name
            if not target.exists():
                continue
            if target.is_file():
                if not should_skip_tar_path((entry_name,), target.name):
                    tf.add(target, arcname=entry_name)
                    added_files += 1
                continue
            for root_str, dir_names, file_names in os.walk(target):
                root_path = Path(root_str)
                rel_dir = root_path.relative_to(repo_root)
                dir_names[:] = sorted(
                    d for d in dir_names if not should_skip_tar_path((*rel_dir.parts, d), d)
                )
                for fname in sorted(file_names):
                    fpath = root_path / fname
                    rel_path = fpath.relative_to(repo_root)
                    if should_skip_tar_path(rel_path.parts, fname):
                        continue
                    tf.add(fpath, arcname=rel_path.as_posix())
                    added_files += 1
    return {
        "archive": str(out_path),
        "files": added_files,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "wall_s": round(time.monotonic() - t0, 2),
    }


def derive_bucket_name(account_id: str, region: str = DEFAULT_REGION) -> str:
    """Derive a globally unique bucket name from a SHA-256 prefix without exposing the raw account ID."""
    digest = hashlib.sha256(account_id.encode("utf-8")).hexdigest()[:8]
    if region == DEFAULT_REGION:
        return f"halo-comp-staging-{digest}"
    return f"halo-comp-staging-{digest}-{region}"


def build_mirror_buildspec(
    *,
    region: str,
    blackwell_uri: str,
    vllm_uri: str,
) -> str:
    """Build inline CodeBuild buildspec mirroring halo:blackwell-1.3.0 and layering halo-vllm."""
    return "\n".join(
        [
            "version: 0.2",
            "phases:",
            "  pre_build:",
            "    commands:",
            "      - df -h",
            f"      - REGISTRY=\"${{AWS_ACCOUNT_ID}}.dkr.ecr.{region}.amazonaws.com\"",
            f"      - aws ecr get-login-password --region {region} | docker login --username AWS --password-stdin \"${{REGISTRY}}\"",
            "      - (aws ecr-public get-login-password --region us-east-1 | docker login --username AWS --password-stdin public.ecr.aws) || true",
            "  build:",
            "    commands:",
            f"      - echo \"Mirroring {PUBLIC_BLACKWELL_IMAGE} to {blackwell_uri}\"",
            f"      - docker pull {PUBLIC_BLACKWELL_IMAGE}",
            f"      - docker tag {PUBLIC_BLACKWELL_IMAGE} {blackwell_uri}",
            f"      - docker push {blackwell_uri}",
            "      - docker system prune -af",
            "      - df -h",
            "      - |",
            "        cat <<'EOF' > /tmp/Dockerfile.vllm",
            f"        FROM {PUBLIC_VLLM_IMAGE}",
            "        RUN ln -sf \"$(command -v python3)\" /usr/local/bin/python && \\",
            "            python3 -m pip install --no-cache-dir \\",
            "            'datasets>=3.0' 'whitecircle>=0.1.0,<0.2.0' 'grpclib>=0.4.7,<0.4.10' \\",
            "            'cbor2>=5.6' 'protobuf>=3.19,<7.0,!=4.24.0' 'aiohttp>=3.10' \\",
            "            'certifi' 'toml' 'pyarrow' 'huggingface_hub>=0.28'",
            "        ENTRYPOINT []",
            "        EOF",
            f"      - echo \"Building {vllm_uri}\"",
            f"      - docker build -f /tmp/Dockerfile.vllm -t {vllm_uri} /tmp",
            f"      - docker push {vllm_uri}",
            "      - df -h",
        ]
    )


_HALO_VLLM_SERVE_SCRIPT = """#!/usr/bin/env python3
\"\"\"Isolated launcher running Halo-patched vLLM 0.32.0 inside halo-env-grpo without colliding with trainer deps.\"\"\"

import os
import sys

VLLM_PYTHON = "/opt/vllm-venv/bin/python3"
os.environ["PYTHONPATH"] = "/opt/vllm_patches:/opt/nccl_compat"
os.environ["VLLM_NCCL_SO_PATH"] = "/opt/vllm-site/nvidia/nccl/lib/libnccl.so.2"
os.environ["VLLM_SERVER_DEV_MODE"] = "1"
os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"
os.environ["VLLM_ENFORCE_STRICT_TOOL_CALLING"] = "0"

_SELF_CHECK_CODE = \"\"\"
import os, subprocess, sys
bad = [p for p in sys.path if '/usr/local/lib/python3.12/dist-packages' in p]
assert not bad, f'NGC system dist-packages leaked into vllm-venv sys.path: {bad}'
import torch, transformers, vllm, vllm.envs as envs
assert vllm.__version__.startswith('0.32.0'), vllm.__version__
assert transformers.__version__.startswith('5.19'), transformers.__version__
assert 'VLLM_HALO_PATCHES' in envs.environment_variables, 'missing VLLM_HALO_PATCHES'
assert os.path.isfile(os.environ['VLLM_NCCL_SO_PATH']), os.environ['VLLM_NCCL_SO_PATH']
from vllm.entrypoints.cli.main import main
child_code = (
    "import sys, transformers, vllm.envs as envs; "
    "assert all('/usr/local/lib/python3.12/dist-packages' not in p for p in sys.path); "
    "assert transformers.__version__.startswith('5.19'); "
    "assert 'VLLM_HALO_PATCHES' in envs.environment_variables"
)
subprocess.check_call([sys.executable, '-c', child_code])
print('HALO_VLLM_SELF_CHECK_OK', vllm.__version__, transformers.__version__, envs.VLLM_HALO_PATCHES)
\"\"\"

if len(sys.argv) == 2 and sys.argv[1] == "--self-check":
    os.execv(VLLM_PYTHON, [VLLM_PYTHON, "-c", _SELF_CHECK_CODE])

os.execv(
    VLLM_PYTHON,
    [
        VLLM_PYTHON,
        "-c",
        "import sys; from vllm.entrypoints.cli.main import main; sys.argv = ['vllm', 'serve', *sys.argv[1:]]; main()",
        *sys.argv[1:],
    ],
)
"""


def build_env_grpo_buildspec(
    *,
    region: str,
    env_grpo_uri: str,
) -> str:
    """Build inline CodeBuild buildspec layering isolated vLLM 0.32.0 onto Halo Blackwell 1.3.0."""
    serve_b64 = base64.b64encode(_HALO_VLLM_SERVE_SCRIPT.encode("utf-8")).decode("ascii")
    dockerfile_text = "\n".join(
        [
            f"FROM {PUBLIC_VLLM_IMAGE} AS vllm_stage",
            "COPY halo-vllm-serve /bundle/usr/local/bin/halo-vllm-serve",
            "RUN mkdir -p /bundle/opt /bundle/usr/local/bin && \\",
            "    cp -a /usr/local/lib/python3.12/dist-packages /bundle/opt/vllm-site && \\",
            "    cp -a /opt/vllm_patches /bundle/opt/vllm_patches && \\",
            "    cp -a /opt/nccl_compat /bundle/opt/nccl_compat && \\",
            "    cp -a /opt/halo /bundle/opt/halo && \\",
            "    cp -a /opt/gpt_oss_text_tool_parser.py /bundle/opt/gpt_oss_text_tool_parser.py && \\",
            "    cp -a /opt/gpt_oss_reasoning_parser.py /bundle/opt/gpt_oss_reasoning_parser.py && \\",
            "    chmod +x /bundle/usr/local/bin/halo-vllm-serve",
            f"FROM {PUBLIC_BLACKWELL_IMAGE}",
            "COPY --from=vllm_stage /bundle/ /",
            "RUN PY_BIN=\"$(readlink -f \"$(command -v python3)\")\" && \\",
            "    PY_HOME=\"$(dirname \"${PY_BIN}\")\" && \\",
            "    PY_VER=\"$(\"${PY_BIN}\" -c 'import sys; print(f\"{sys.version_info[0]}.{sys.version_info[1]}.{sys.version_info[2]}\")')\" && \\",
            "    mkdir -p /opt/vllm-venv/bin /opt/vllm-venv/lib/python3.12 && \\",
            "    ln -sf \"${PY_BIN}\" /opt/vllm-venv/bin/python3 && \\",
            "    ln -sf /opt/vllm-venv/bin/python3 /opt/vllm-venv/bin/python && \\",
            "    ln -sfn /opt/vllm-site /opt/vllm-venv/lib/python3.12/site-packages && \\",
            "    printf 'home = %s\\ninclude-system-site-packages = false\\nversion = %s\\n' \"${PY_HOME}\" \"${PY_VER}\" > /opt/vllm-venv/pyvenv.cfg && \\",
            "    /usr/local/bin/halo-vllm-serve --self-check && \\",
            "    python3 -c \"import halo, transformers, torch; assert transformers.__version__.startswith('5.24'), transformers.__version__; print('HALO_OK', transformers.__version__)\"",
            "",
        ]
    )
    df_b64 = base64.b64encode(dockerfile_text.encode("utf-8")).decode("ascii")
    write_cmd = (
        f"python3 -c \"import base64, pathlib; "
        f"pathlib.Path('/tmp/halo-vllm-serve').write_bytes(base64.b64decode('{serve_b64}')); "
        f"pathlib.Path('/tmp/Dockerfile.env-grpo').write_bytes(base64.b64decode('{df_b64}'))\""
    )
    return "\n".join(
        [
            "version: 0.2",
            "phases:",
            "  pre_build:",
            "    commands:",
            "      - docker system prune -af || true",
            "      - df -h",
            f"      - REGISTRY=\"${{AWS_ACCOUNT_ID}}.dkr.ecr.{region}.amazonaws.com\"",
            f"      - aws ecr get-login-password --region {region} | docker login --username AWS --password-stdin \"${{REGISTRY}}\"",
            "      - (aws ecr-public get-login-password --region us-east-1 | docker login --username AWS --password-stdin public.ecr.aws) || true",
            "  build:",
            "    commands:",
            f"      - {write_cmd}",
            f"      - echo \"Building {env_grpo_uri}\"",
            f"      - docker build -f /tmp/Dockerfile.env-grpo -t {env_grpo_uri} /tmp",
            f"      - LAYERS=\"$(docker inspect --format '{{{{len .RootFS.Layers}}}}' {env_grpo_uri})\" && echo \"IMAGE_LAYERS=${{LAYERS}}\" && test \"${{LAYERS}}\" -le 122",
            f"      - docker push {env_grpo_uri}",
            "      - df -h",
        ]
    )


def _codebuild_inline_policy(*, region: str, account_id: str) -> dict[str, Any]:
    return {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:GetAuthorizationToken",
                    "ecr-public:GetAuthorizationToken",
                    "sts:GetServiceBearerToken",
                ],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                    "ecr:InitiateLayerUpload",
                    "ecr:UploadLayerPart",
                    "ecr:CompleteLayerUpload",
                    "ecr:PutImage",
                    "ecr:DescribeRepositories",
                    "ecr:ListImages",
                ],
                "Resource": [
                    f"arn:aws:ecr:{region}:{account_id}:repository/{ECR_BLACKWELL_REPO}",
                    f"arn:aws:ecr:{region}:{account_id}:repository/{ECR_VLLM_REPO}",
                    f"arn:aws:ecr:{region}:{account_id}:repository/{ECR_ENV_GRPO_REPO}",
                ],
            },
        ],
    }


def _run_codebuild_spec(
    cb: Any,
    *,
    cb_role_arn: str,
    account_id: str,
    description: str,
    spec: str,
    wait: bool = True,
) -> tuple[str, str]:
    proj_kwargs = {
        "name": CB_PROJECT_NAME,
        "description": description,
        "source": {"type": "NO_SOURCE", "buildspec": spec},
        "artifacts": {"type": "NO_ARTIFACTS"},
        "environment": {
            "type": "LINUX_CONTAINER",
            "computeType": "BUILD_GENERAL1_2XLARGE",
            "image": "aws/codebuild/standard:7.0",
            "privilegedMode": True,
            "environmentVariables": [
                {"name": "AWS_ACCOUNT_ID", "value": account_id, "type": "PLAINTEXT"},
            ],
        },
        "serviceRole": cb_role_arn,
        "timeoutInMinutes": 60,
    }
    existing = cb.batch_get_projects(names=[CB_PROJECT_NAME]).get("projects") or []
    if existing:
        cb.update_project(**proj_kwargs)
    else:
        cb.create_project(**proj_kwargs)

    b_id = str(cb.start_build(projectName=CB_PROJECT_NAME)["build"]["id"])
    print(f"[codebuild] Started build {b_id}", flush=True)
    if not wait:
        return b_id, "IN_PROGRESS"

    last_phase = ""
    while True:
        b = cb.batch_get_builds(ids=[b_id])["builds"][0]
        phase = str(b.get("currentPhase") or "")
        status = str(b.get("buildStatus") or "")
        if phase != last_phase:
            print(f"[codebuild] phase={phase} status={status}", flush=True)
            last_phase = phase
        if status != "IN_PROGRESS":
            if status != "SUCCEEDED":
                masked = re.sub(r"\b\d{12}\b", "<acct>", str(b.get("phases")))
                raise RuntimeError(f"CodeBuild {b_id} finished with status={status}: {masked}")
            return b_id, status
        time.sleep(15.0)


def build_training_job_request(
    *,
    job_name: str,
    image_uri: str,
    role_arn: str,
    bucket: str,
    instance_type: str,
    volume_gb: int,
    max_runtime_s: int,
    spot: bool,
    env: Mapping[str, str],
) -> dict[str, Any]:
    """Build a SageMaker ``CreateTrainingJob`` request dict conforming to botocore length constraints."""
    for key, val in env.items():
        if len(str(val)) > 512:
            raise ValueError(f"Environment value for {key!r} exceeds 512-char SageMaker limit")

    stopping: dict[str, Any] = {"MaxRuntimeInSeconds": int(max_runtime_s)}
    if spot:
        stopping["MaxWaitTimeInSeconds"] = int(max_runtime_s) + 3600

    req: dict[str, Any] = {
        "TrainingJobName": job_name,
        "RoleArn": role_arn,
        "AlgorithmSpecification": {
            "TrainingImage": image_uri,
            "TrainingInputMode": "File",
            "ContainerEntrypoint": ["/bin/bash", "-lc"],
            "ContainerArguments": [BOOTSTRAP_CMD],
        },
        "InputDataConfig": [
            {
                "ChannelName": "code",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{bucket}/code/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "InputMode": "File",
            },
            {
                "ChannelName": "task",
                "DataSource": {
                    "S3DataSource": {
                        "S3DataType": "S3Prefix",
                        "S3Uri": f"s3://{bucket}/tasks/{job_name}/",
                        "S3DataDistributionType": "FullyReplicated",
                    }
                },
                "InputMode": "File",
            },
        ],
        "OutputDataConfig": {
            "S3OutputPath": f"s3://{bucket}/outputs/",
        },
        "ResourceConfig": {
            "InstanceType": instance_type,
            "InstanceCount": 1,
            "VolumeSizeInGB": int(volume_gb),
        },
        "StoppingCondition": stopping,
        "EnableManagedSpotTraining": bool(spot),
        "Environment": {str(k): str(v) for k, v in sorted(env.items()) if str(v)},
    }
    return req


def redact_training_request(req: Mapping[str, Any]) -> dict[str, Any]:
    """Return a deep copy of a training request with secret values and raw account IDs masked."""
    raw = json.dumps(req)
    raw = re.sub(r"\b\d{12}\b", "<acct>", raw)
    redacted = json.loads(raw)
    env = dict(redacted.get("Environment") or {})
    for key in list(env):
        if any(tok in key.upper() for tok in ("TOKEN", "KEY", "SECRET", "PASSWORD")):
            env[key] = _REDACTED
    redacted["Environment"] = env
    return redacted


def _boto_session(profile: str, region: str) -> Any:
    import boto3

    return boto3.Session(profile_name=profile, region_name=region)


def _load_or_save_state(config_path: Path, data: dict[str, Any] | None = None) -> dict[str, Any]:
    if data is not None:
        config_path.parent.mkdir(parents=True, exist_ok=True)
        config_path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return data
    if not config_path.is_file():
        return {}
    return json.loads(config_path.read_text(encoding="utf-8"))


def _resolve_bucket(args: argparse.Namespace, account_id: str) -> str:
    if getattr(args, "bucket", ""):
        return str(args.bucket)
    saved = _load_or_save_state(Path(args.aws_state_file))
    if saved.get("bucket") and saved.get("region", DEFAULT_REGION) == args.region:
        return str(saved["bucket"])
    return derive_bucket_name(account_id, args.region)


def _ensure_private_bucket(s3: Any, *, bucket: str, region: str) -> None:
    from botocore.exceptions import ClientError

    exists = True
    try:
        s3.head_bucket(Bucket=bucket)
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchBucket"):
            exists = False
        else:
            raise
    if not exists:
        kwargs: dict[str, Any] = {"Bucket": bucket}
        if region != "us-east-1":
            kwargs["CreateBucketConfiguration"] = {"LocationConstraint": region}
        s3.create_bucket(**kwargs)
    s3.put_public_access_block(
        Bucket=bucket,
        PublicAccessBlockConfiguration={
            "BlockPublicAcls": True,
            "IgnorePublicAcls": True,
            "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True,
        },
    )


def _ensure_iam_role(
    iam: Any,
    *,
    role_name: str,
    trust_service: str,
    managed_arns: Sequence[str],
    inline_name: str,
    inline_doc: dict[str, Any],
) -> tuple[str, bool]:
    from botocore.exceptions import ClientError

    trust = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Principal": {"Service": trust_service},
                "Action": "sts:AssumeRole",
            }
        ],
    }
    created = False
    try:
        role_arn = str(iam.get_role(RoleName=role_name)["Role"]["Arn"])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "NoSuchEntity":
            raise
        resp = iam.create_role(
            RoleName=role_name,
            AssumeRolePolicyDocument=json.dumps(trust),
            Description=f"Halo competition automated role ({role_name})",
        )
        role_arn = str(resp["Role"]["Arn"])
        created = True

    for arn in managed_arns:
        iam.attach_role_policy(RoleName=role_name, PolicyArn=arn)
    iam.put_role_policy(
        RoleName=role_name,
        PolicyName=inline_name,
        PolicyDocument=json.dumps(inline_doc),
    )
    return role_arn, created


def _ensure_ecr_repo(ecr: Any, *, repo_name: str) -> None:
    from botocore.exceptions import ClientError

    try:
        ecr.describe_repositories(repositoryNames=[repo_name])
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") != "RepositoryNotFoundException":
            raise
        ecr.create_repository(
            repositoryName=repo_name,
            imageScanningConfiguration={"scanOnPush": False},
        )


def _ecr_image_exists(ecr: Any, *, repo_name: str, tag: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        resp = ecr.describe_images(repositoryName=repo_name, imageIds=[{"imageTag": tag}])
        return bool(resp.get("imageDetails"))
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        if code in ("ImageNotFoundException", "RepositoryNotFoundException"):
            return False
        raise


def cmd_bootstrap(args: argparse.Namespace) -> None:
    """Create private S3 bucket, IAM roles, private ECR repos, and mirror container images."""
    sess = _boto_session(args.profile, args.region)
    account_id = str(sess.client("sts").get_caller_identity()["Account"])
    bucket = _resolve_bucket(args, account_id)

    s3 = sess.client("s3")
    iam = sess.client("iam")
    ecr = sess.client("ecr")
    cb = sess.client("codebuild")

    _ensure_private_bucket(s3, bucket=bucket, region=args.region)
    _load_or_save_state(
        Path(args.aws_state_file),
        {"bucket": bucket, "region": args.region, "profile": args.profile},
    )

    sm_inline = {
        "Version": "2012-10-17",
        "Statement": [
            {
                "Effect": "Allow",
                "Action": ["s3:GetObject", "s3:PutObject", "s3:DeleteObject", "s3:ListBucket", "s3:GetBucketLocation"],
                "Resource": [f"arn:aws:s3:::{bucket}", f"arn:aws:s3:::{bucket}/*"],
            },
            {
                "Effect": "Allow",
                "Action": [
                    "ecr:GetAuthorizationToken",
                    "ecr:BatchCheckLayerAvailability",
                    "ecr:GetDownloadUrlForLayer",
                    "ecr:BatchGetImage",
                ],
                "Resource": "*",
            },
            {
                "Effect": "Allow",
                "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
                "Resource": "*",
            },
        ],
    }
    sm_role_arn, sm_created = _ensure_iam_role(
        iam,
        role_name=SM_EXEC_ROLE_NAME,
        trust_service="sagemaker.amazonaws.com",
        managed_arns=("arn:aws:iam::aws:policy/AmazonSageMakerFullAccess",),
        inline_name=f"halo-sagemaker-io-{args.region}" if args.region != DEFAULT_REGION else "halo-sagemaker-io",
        inline_doc=sm_inline,
    )

    cb_inline = _codebuild_inline_policy(region=args.region, account_id=account_id)
    cb_role_arn, cb_created = _ensure_iam_role(
        iam,
        role_name=CB_ROLE_NAME,
        trust_service="codebuild.amazonaws.com",
        managed_arns=(),
        inline_name=f"halo-codebuild-ecr-{args.region}" if args.region != DEFAULT_REGION else "halo-codebuild-ecr",
        inline_doc=cb_inline,
    )
    if sm_created or cb_created:
        print("[bootstrap] Waiting 10s for IAM role propagation...", flush=True)
        time.sleep(10.0)

    _ensure_ecr_repo(ecr, repo_name=ECR_BLACKWELL_REPO)
    _ensure_ecr_repo(ecr, repo_name=ECR_VLLM_REPO)
    _ensure_ecr_repo(ecr, repo_name=ECR_ENV_GRPO_REPO)

    blackwell_uri = f"{account_id}.dkr.ecr.{args.region}.amazonaws.com/{ECR_BLACKWELL_REPO}:{ECR_BLACKWELL_TAG}"
    vllm_uri = f"{account_id}.dkr.ecr.{args.region}.amazonaws.com/{ECR_VLLM_REPO}:{ECR_VLLM_TAG}"

    has_bw = _ecr_image_exists(ecr, repo_name=ECR_BLACKWELL_REPO, tag=ECR_BLACKWELL_TAG)
    has_vl = _ecr_image_exists(ecr, repo_name=ECR_VLLM_REPO, tag=ECR_VLLM_TAG)

    build_status = "SKIPPED_ALREADY_PRESENT"
    if args.rebuild_images or not (has_bw and has_vl):
        spec = build_mirror_buildspec(
            region=args.region,
            blackwell_uri=blackwell_uri,
            vllm_uri=vllm_uri,
        )
        _, build_status = _run_codebuild_spec(
            cb,
            cb_role_arn=cb_role_arn,
            account_id=account_id,
            description="Mirror Halo Blackwell & custom PA vLLM images to private staging ECR",
            spec=spec,
            wait=True,
        )

        has_bw = _ecr_image_exists(ecr, repo_name=ECR_BLACKWELL_REPO, tag=ECR_BLACKWELL_TAG)
        has_vl = _ecr_image_exists(ecr, repo_name=ECR_VLLM_REPO, tag=ECR_VLLM_TAG)
        if not (has_bw and has_vl):
            raise RuntimeError(f"Missing ECR image(s) after CodeBuild: blackwell={has_bw}, vllm={has_vl}")

    print(
        json.dumps(
            {
                "profile": args.profile,
                "region": args.region,
                "bucket": bucket,
                "sagemaker_role": SM_EXEC_ROLE_NAME,
                "codebuild_status": build_status,
                "blackwell_image_present": has_bw,
                "vllm_image_present": has_vl,
            },
            indent=2,
            sort_keys=True,
        )
    )


def cmd_build_env_grpo_image(args: argparse.Namespace) -> None:
    """Ensure ECR repo + CodeBuild IAM permission and build ``halo-env-grpo:1.3.0``."""
    if getattr(args, "dry_run", False):
        spec = build_env_grpo_buildspec(
            region=args.region,
            env_grpo_uri=f"<acct>.dkr.ecr.{args.region}.amazonaws.com/{ECR_ENV_GRPO_REPO}:{ECR_ENV_GRPO_TAG}",
        )
        print(json.dumps({"dry_run": True, "repo": f"{ECR_ENV_GRPO_REPO}:{ECR_ENV_GRPO_TAG}", "buildspec": spec}, indent=2))
        return

    sess = _boto_session(args.profile, args.region)
    account_id = str(sess.client("sts").get_caller_identity()["Account"])
    iam = sess.client("iam")
    ecr = sess.client("ecr")
    cb = sess.client("codebuild")

    cb_role_arn, cb_created = _ensure_iam_role(
        iam,
        role_name=CB_ROLE_NAME,
        trust_service="codebuild.amazonaws.com",
        managed_arns=(),
        inline_name=f"halo-codebuild-ecr-{args.region}" if args.region != DEFAULT_REGION else "halo-codebuild-ecr",
        inline_doc=_codebuild_inline_policy(region=args.region, account_id=account_id),
    )
    if cb_created:
        time.sleep(10.0)
    _ensure_ecr_repo(ecr, repo_name=ECR_ENV_GRPO_REPO)
    env_grpo_uri = f"{account_id}.dkr.ecr.{args.region}.amazonaws.com/{ECR_ENV_GRPO_REPO}:{ECR_ENV_GRPO_TAG}"
    has_img = _ecr_image_exists(ecr, repo_name=ECR_ENV_GRPO_REPO, tag=ECR_ENV_GRPO_TAG)

    if has_img and not getattr(args, "rebuild_images", False):
        print(json.dumps({"status": "SKIPPED_ALREADY_PRESENT", "image_present": True}, indent=2))
        return

    spec = build_env_grpo_buildspec(region=args.region, env_grpo_uri=env_grpo_uri)
    b_id, status = _run_codebuild_spec(
        cb,
        cb_role_arn=cb_role_arn,
        account_id=account_id,
        description="Build isolated dual-stack Halo 1.3.0 + vLLM 0.32.0 environmental GRPO image",
        spec=spec,
        wait=not getattr(args, "no_wait", False),
    )
    print(json.dumps({"build_id": b_id, "status": status, "repo": f"{ECR_ENV_GRPO_REPO}:{ECR_ENV_GRPO_TAG}"}, indent=2))


def cmd_sync_code(args: argparse.Namespace) -> None:
    """Tar repo code without secrets/caches and upload to ``s3://<bucket>/code/repo.tar.gz``."""
    sess = _boto_session(args.profile, args.region)
    account_id = str(sess.client("sts").get_caller_identity()["Account"])
    bucket = _resolve_bucket(args, account_id)
    tar_path = Path(args.tar_path)
    stats = build_checkout_tarball(_REPO_ROOT, tar_path)
    sess.client("s3").upload_file(str(tar_path), bucket, CODE_S3_KEY)
    stats["s3_uri"] = f"s3://{bucket}/{CODE_S3_KEY}"
    print(json.dumps(stats, indent=2, sort_keys=True))


def _submit_sagemaker_task(
    *,
    args: argparse.Namespace,
    mode: str,
    task_payload: dict[str, Any],
    repo_name: str,
    repo_tag: str,
    default_volume_gb: int,
    needs_wc: bool = False,
) -> None:
    env_file = Path(args.env_file) if args.env_file else None
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file) if needs_wc else ""
    if not args.dry_run and not hf_token:
        raise RuntimeError("HF_TOKEN is required in environment or .env")
    if needs_wc and not args.dry_run and not wc_key:
        raise RuntimeError("WHITECIRCLE_API_KEY is required in environment or .env")

    job_name = sanitize_job_name(args.name, append_timestamp=not getattr(args, "exact_name", False))
    volume_gb = int(getattr(args, "volume_gb", 0) or default_volume_gb)
    env_map: dict[str, str] = {"PYTHONUNBUFFERED": "1"}
    for item in getattr(args, "env", None) or ():
        if "=" not in item:
            raise ValueError(f"Expected --env KEY=VAL, got: {item!r}")
        ekey, eval_ = item.split("=", 1)
        ekey = ekey.strip()
        if not ekey:
            raise ValueError(f"Empty env key in --env argument: {item!r}")
        env_map[ekey] = eval_
    if hf_token:
        env_map["HF_TOKEN"] = hf_token
    if wc_key:
        env_map["WHITECIRCLE_API_KEY"] = wc_key

    if args.dry_run:
        bucket = _resolve_bucket(args, "000000000000")
        acct = "<acct>"
        req = build_training_job_request(
            job_name=job_name,
            image_uri=f"{acct}.dkr.ecr.{args.region}.amazonaws.com/{repo_name}:{repo_tag}",
            role_arn=f"arn:aws:iam::{acct}:role/{SM_EXEC_ROLE_NAME}",
            bucket=bucket,
            instance_type=args.instance_type,
            volume_gb=volume_gb,
            max_runtime_s=args.max_runtime_s,
            spot=args.spot,
            env=env_map,
        )
        print(json.dumps({"task": task_payload, "request": redact_training_request(req)}, indent=2, sort_keys=True))
        return

    sess = _boto_session(args.profile, args.region)
    account_id = str(sess.client("sts").get_caller_identity()["Account"])
    bucket = _resolve_bucket(args, account_id)
    s3 = sess.client("s3")
    sm = sess.client("sagemaker")
    iam = sess.client("iam")

    s3.head_object(Bucket=bucket, Key=CODE_S3_KEY)
    task_key = f"tasks/{job_name}/task.json"
    s3.put_object(
        Bucket=bucket,
        Key=task_key,
        Body=(json.dumps(task_payload, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        ContentType="application/json",
    )

    role_arn = str(iam.get_role(RoleName=SM_EXEC_ROLE_NAME)["Role"]["Arn"])
    image_uri = f"{account_id}.dkr.ecr.{args.region}.amazonaws.com/{repo_name}:{repo_tag}"
    req = build_training_job_request(
        job_name=job_name,
        image_uri=image_uri,
        role_arn=role_arn,
        bucket=bucket,
        instance_type=args.instance_type,
        volume_gb=volume_gb,
        max_runtime_s=args.max_runtime_s,
        spot=args.spot,
        env=env_map,
    )
    resp = sm.create_training_job(**req)
    arn_masked = re.sub(r"\b\d{12}\b", "<acct>", str(resp.get("TrainingJobArn") or ""))
    print(
        json.dumps(
            {
                "job_name": job_name,
                "mode": mode,
                "instance_type": args.instance_type,
                "spot": bool(args.spot),
                "volume_gb": volume_gb,
                "training_job_arn": arn_masked,
            },
            indent=2,
            sort_keys=True,
        )
    )


def cmd_status(args: argparse.Namespace) -> None:
    """List recent Halo SageMaker training jobs."""
    sess = _boto_session(args.profile, args.region)
    sm = sess.client("sagemaker")
    summaries = sm.list_training_jobs(
        NameContains=args.contains,
        SortBy="CreationTime",
        SortOrder="Descending",
        MaxResults=args.limit,
    ).get("TrainingJobSummaries") or []

    rows = []
    for item in summaries:
        jname = item["TrainingJobName"]
        d = sm.describe_training_job(TrainingJobName=jname)
        rows.append(
            {
                "name": jname,
                "status": d.get("TrainingJobStatus"),
                "secondary": d.get("SecondaryStatus"),
                "instance": (d.get("ResourceConfig") or {}).get("InstanceType"),
                "spot": bool(d.get("EnableManagedSpotTraining")),
                "training_s": d.get("TrainingTimeInSeconds"),
                "billable_s": d.get("BillableTimeInSeconds"),
                "failure": re.sub(r"\b\d{12}\b", "<acct>", str(d.get("FailureReason") or "")) or None,
            }
        )
    print(json.dumps(rows, indent=2))


def cmd_stop(args: argparse.Namespace) -> None:
    """Stop an in-progress SageMaker training job."""
    sess = _boto_session(args.profile, args.region)
    sess.client("sagemaker").stop_training_job(TrainingJobName=args.job_name)
    print(json.dumps({"stopped": args.job_name}, indent=2))


def cmd_logs(args: argparse.Namespace) -> None:
    """Print recent CloudWatch logs for a SageMaker training job."""
    from botocore.exceptions import ClientError

    sess = _boto_session(args.profile, args.region)
    logs = sess.client("logs")
    group = "/aws/sagemaker/TrainingJobs"
    try:
        streams = logs.describe_log_streams(
            logGroupName=group,
            logStreamNamePrefix=f"{args.job_name}/",
            orderBy="LogStreamName",
            limit=10,
        ).get("logStreams") or []
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == "ResourceNotFoundException":
            print(f"No log streams yet for {args.job_name}")
            return
        raise
    if not streams:
        print(f"No log streams yet for {args.job_name}")
        return
    for st in streams:
        sname = st["logStreamName"]
        print(f"=== {sname} ===")
        ev_resp = logs.get_log_events(
            logGroupName=group,
            logStreamName=sname,
            limit=args.tail,
            startFromHead=False,
        )
        for ev in ev_resp.get("events") or []:
            msg = str(ev.get("message") or "").rstrip("\n")
            msg = re.sub(r"\b\d{12}\b", "<acct>", msg)
            print(msg)


def _safe_extract_tar_gz(blob: bytes, dest_dir: Path) -> list[str]:
    extracted: list[str] = []
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            rel = Path(member.name)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            target = (dest_dir / rel).resolve()
            if dest_resolved not in target.parents and target != dest_resolved:
                raise ValueError(f"Escaping tar member path: {member.name!r}")
            target.parent.mkdir(parents=True, exist_ok=True)
            fsrc = tf.extractfile(member)
            if fsrc is None:
                continue
            with fsrc:
                target.write_bytes(fsrc.read())
            extracted.append(rel.as_posix())
    return extracted


def cmd_pull_outputs(args: argparse.Namespace) -> None:
    """Download and extract SageMaker ``output.tar.gz`` artifacts into local ``/tmp/halo-evals``."""
    sess = _boto_session(args.profile, args.region)
    account_id = str(sess.client("sts").get_caller_identity()["Account"])
    bucket = _resolve_bucket(args, account_id)
    sm = sess.client("sagemaker")
    s3 = sess.client("s3")
    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    if args.job_name:
        job_names = [args.job_name]
    else:
        summaries = sm.list_training_jobs(
            NameContains=args.contains,
            StatusEquals="Completed",
            SortBy="CreationTime",
            SortOrder="Descending",
            MaxResults=args.limit,
        ).get("TrainingJobSummaries") or []
        job_names = [s["TrainingJobName"] for s in summaries]

    state_file = local_dir / ".sagemaker_pulled.json"
    pulled_map = json.loads(state_file.read_text(encoding="utf-8")) if state_file.is_file() else {}
    pulled_now: dict[str, list[str]] = {}
    for jname in job_names:
        if not args.force and not args.job_name and jname in pulled_map:
            continue
        key = f"outputs/{jname}/output/output.tar.gz"
        try:
            obj = s3.get_object(Bucket=bucket, Key=key)
            blob = obj["Body"].read()
        except Exception:
            continue
        files = _safe_extract_tar_gz(blob, local_dir)
        pulled_now[jname] = files
        pulled_map[jname] = files

    state_file.write_text(json.dumps(pulled_map, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"local_dir": str(local_dir), "newly_pulled": pulled_now}, indent=2, sort_keys=True))


def _delete_iam_role_if_exists(iam: Any, role_name: str) -> bool:
    from botocore.exceptions import ClientError

    try:
        iam.get_role(RoleName=role_name)
    except ClientError as exc:
        if exc.response.get("Error", {}).get("Code") == "NoSuchEntity":
            return False
        raise
    for pol in iam.list_attached_role_policies(RoleName=role_name).get("AttachedPolicies") or []:
        iam.detach_role_policy(RoleName=role_name, PolicyArn=pol["PolicyArn"])
    for pname in iam.list_role_policies(RoleName=role_name).get("PolicyNames") or []:
        iam.delete_role_policy(RoleName=role_name, PolicyName=pname)
    iam.delete_role(RoleName=role_name)
    return True


def cmd_teardown(args: argparse.Namespace) -> None:
    """Verify zero InProgress Halo jobs in ``args.region`` and delete Halo-created AWS resources."""
    from botocore.exceptions import ClientError

    if not args.yes:
        raise RuntimeError("Refusing teardown without explicit --yes confirmation flag")

    sess = _boto_session(args.profile, args.region)
    account_id = str(sess.client("sts").get_caller_identity()["Account"])
    bucket = _resolve_bucket(args, account_id)
    sm = sess.client("sagemaker")
    s3 = sess.client("s3")
    ecr = sess.client("ecr")
    cb = sess.client("codebuild")
    iam = sess.client("iam")

    in_prog = [
        j["TrainingJobName"]
        for j in (sm.list_training_jobs(StatusEquals="InProgress", MaxResults=100).get("TrainingJobSummaries") or [])
        if str(j.get("TrainingJobName", "")).startswith("halo-")
    ]
    if in_prog:
        raise RuntimeError(f"Refusing teardown with active InProgress Halo jobs in {args.region}: {in_prog}")

    report: dict[str, Any] = {"region": args.region, "bucket": bucket, "deleted": {}}

    deleted_objects = 0
    try:
        s3.head_bucket(Bucket=bucket)
        paginator = s3.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=bucket):
            objs = [{"Key": o["Key"]} for o in (page.get("Contents") or [])]
            if objs:
                s3.delete_objects(Bucket=bucket, Delete={"Objects": objs})
                deleted_objects += len(objs)
        s3.delete_bucket(Bucket=bucket)
        report["deleted"]["s3_bucket"] = True
        report["deleted"]["s3_objects"] = deleted_objects
    except ClientError as exc:
        code = str(exc.response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchBucket"):
            report["deleted"]["s3_bucket"] = False
        else:
            raise

    deleted_repos: list[str] = []
    for repo in (ECR_BLACKWELL_REPO, ECR_VLLM_REPO, ECR_ENV_GRPO_REPO):
        try:
            ecr.delete_repository(repositoryName=repo, force=True)
            deleted_repos.append(repo)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") != "RepositoryNotFoundException":
                raise
    report["deleted"]["ecr_repos"] = deleted_repos

    cb_projs = cb.batch_get_projects(names=[CB_PROJECT_NAME]).get("projects") or []
    if cb_projs:
        cb.delete_project(name=CB_PROJECT_NAME)
        report["deleted"]["codebuild_project"] = True
    else:
        report["deleted"]["codebuild_project"] = False

    if args.include_iam:
        deleted_roles = [r for r in (SM_EXEC_ROLE_NAME, CB_ROLE_NAME) if _delete_iam_role_if_exists(iam, r)]
        report["deleted"]["iam_roles"] = deleted_roles

    state_file = Path(args.aws_state_file)
    if state_file.is_file():
        state_file.unlink()
        report["deleted"]["state_file"] = str(state_file)

    print(json.dumps(report, indent=2, sort_keys=True))


def _add_common_launch_args(p: argparse.ArgumentParser, *, default_instance: str, default_volume: int) -> None:
    p.add_argument("--name", required=True)
    p.add_argument("--instance-type", default=default_instance)
    p.add_argument("--spot", action="store_true")
    p.add_argument("--volume-gb", type=int, default=default_volume)
    p.add_argument("--max-runtime-s", type=int, default=14400)
    p.add_argument("--env", action="append", default=[], help="Extra container env var KEY=VAL (repeatable).")
    p.add_argument("--exact-name", action="store_true")
    p.add_argument("--dry-run", action="store_true")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for AWS SageMaker orchestration."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default=DEFAULT_PROFILE)
    p.add_argument("--region", default=DEFAULT_REGION)
    p.add_argument("--bucket", default="")
    p.add_argument("--aws-state-file", default=str(DEFAULT_CONFIG_PATH))
    p.add_argument("--env-file", default=".env")

    sub = p.add_subparsers(dest="cmd", required=True)

    p_boot = sub.add_parser("bootstrap", help="Create bucket, IAM roles, ECR repos, and mirror images.")
    p_boot.add_argument("--rebuild-images", action="store_true")

    p_benv = sub.add_parser("build-env-grpo-image", help="Build dual-stack halo-env-grpo:1.3.0 ECR image via CodeBuild.")
    p_benv.add_argument("--rebuild-images", action="store_true")
    p_benv.add_argument("--no-wait", action="store_true")
    p_benv.add_argument("--dry-run", action="store_true")

    p_sync = sub.add_parser("sync-code", help="Upload repo tarball to staging S3 bucket.")
    p_sync.add_argument("--tar-path", default="/tmp/halo-sm-repo.tar.gz")

    p_sft = sub.add_parser("sft", help="Launch Halo SFT SageMaker TrainingJob.")
    _add_common_launch_args(p_sft, default_instance="ml.g7e.4xlarge", default_volume=250)
    p_sft.add_argument("--config", required=True)
    p_sft.add_argument("--nproc", type=int, default=1)
    p_sft.add_argument("extra_args", nargs="*")

    p_grpo = sub.add_parser("grpo", help="Launch LoRA merge + Halo Offline GRPO SageMaker TrainingJob.")
    _add_common_launch_args(p_grpo, default_instance="ml.g7e.4xlarge", default_volume=300)
    p_grpo.add_argument("--config", required=True)
    p_grpo.add_argument("--base-id", required=True)
    p_grpo.add_argument("--lora-id", default="")
    p_grpo.add_argument("--nproc", type=int, default=1)
    p_grpo.add_argument("extra_args", nargs="*")

    p_egrpo = sub.add_parser("env-grpo", help="Launch multi-GPU Online Environmental GRPO on halo-env-grpo:1.3.0.")
    _add_common_launch_args(p_egrpo, default_instance="ml.g7e.12xlarge", default_volume=350)
    p_egrpo.add_argument("--config", required=True)
    p_egrpo.add_argument("--base-id", required=True)
    p_egrpo.add_argument("--lora-id", default="")
    p_egrpo.add_argument("--profile", dest="model_profile", default="ministral3", choices=sorted(MODEL_PROFILES))
    p_egrpo.add_argument("--enable-thinking", action="store_true")
    p_egrpo.add_argument("--vllm-cuda-devices", default="3")
    p_egrpo.add_argument("--trainer-cuda-devices", default="0,1,2")
    p_egrpo.add_argument("--max-model-len", type=int, default=16384)
    p_egrpo.add_argument("--gpu-memory-utilization", type=float, default=0.85)
    p_egrpo.add_argument("extra_args", nargs="*")

    p_roll = sub.add_parser("rollout", help="Launch tree-branching PA GRPO rollout collector on vLLM.")
    _add_common_launch_args(p_roll, default_instance="ml.g7e.4xlarge", default_volume=250)
    p_roll.add_argument("--profile", dest="model_profile", default="qwen3_5", choices=sorted(MODEL_PROFILES))
    p_roll.add_argument("--model-id", required=True)
    p_roll.add_argument("--lora-id", default="")
    p_roll.add_argument("--output-dataset-repo", required=True)
    p_roll.add_argument("--rl-dataset-repo", default="bberenberg/personal-assistant-rl-v2")
    p_roll.add_argument("--report-name", required=True)
    p_roll.add_argument("--tp", type=int, default=1)
    p_roll.add_argument("--num-generations", type=int, default=8)
    p_roll.add_argument("--temperature", type=float, default=0.85)
    p_roll.add_argument("--max-workers", type=int, default=32)
    p_roll.add_argument("--max-branch-prompts", type=int, default=300)
    p_roll.add_argument("--validation-chat-template", default="")
    p_roll.add_argument("--prompt-preset", default="v2", choices=("v2", "v2_wide", "v2_targeted", "v2_polish"))

    p_eval = sub.add_parser("eval", help="Launch single-boot vLLM multi-suite eval.")
    _add_common_launch_args(p_eval, default_instance="ml.g7e.4xlarge", default_volume=250)
    p_eval.add_argument("--profile", dest="model_profile", default="qwen3_5", choices=sorted(MODEL_PROFILES))
    p_eval.add_argument("--model-id", required=True)
    p_eval.add_argument("--lora-id", default="")
    p_eval.add_argument("--run-prefix", required=True)
    p_eval.add_argument("--tp", type=int, default=1)
    p_eval.add_argument("--concurrency", type=int, default=24)
    p_eval.add_argument("--bfcl-workers", type=int, default=16)
    p_eval.add_argument("--enable-thinking", action="store_true")
    p_eval.add_argument("--run-pa720", action="store_true")
    p_eval.add_argument("--run-ood160", action="store_true")
    p_eval.add_argument("--run-external", action="store_true")
    p_eval.add_argument("--mmlu-count", type=int, default=200)
    p_eval.add_argument("--wc-audit-count", type=int, default=80)
    p_eval.add_argument("--max-model-len", type=int, default=16384)

    p_ink = sub.add_parser("eval-inkling", help="Launch single-boot Inkling-2-Mini eval on Blackwell GPU.")
    _add_common_launch_args(p_ink, default_instance="ml.g7e.4xlarge", default_volume=250)
    p_ink.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini")
    p_ink.add_argument("--lora-id", default="")
    p_ink.add_argument("--run-prefix", required=True)
    p_ink.add_argument("--batch-size", type=int, default=16)
    p_ink.add_argument("--bfcl-workers", type=int, default=8)
    p_ink.add_argument("--run-pa720", action="store_true")
    p_ink.add_argument("--run-ood160", action="store_true")
    p_ink.add_argument("--run-external", action="store_true")
    p_ink.add_argument("--mmlu-count", type=int, default=200)
    p_ink.add_argument("--wc-audit-count", type=int, default=80)

    p_es = sub.add_parser("eval-standalone", help="Run standalone evaluator inside Halo Blackwell training container.")
    _add_common_launch_args(p_es, default_instance="ml.g6e.2xlarge", default_volume=200)
    p_es.add_argument("--profile", dest="model_profile", default="qwen3_5", choices=sorted(MODEL_PROFILES))
    p_es.add_argument("--model-id", required=True)
    p_es.add_argument("--lora-id", default="")
    p_es.add_argument("--backend", default="auto", choices=["auto", "vllm", "transformers"])
    p_es.add_argument("--seed", type=int, default=None)
    p_es.add_argument("--seeds", default="")
    p_es.add_argument("--count", type=int, default=160)
    p_es.add_argument("--max-episodes", type=int, default=0)
    p_es.add_argument("--run-label", default="standalone-smoke")
    p_es.add_argument("--out-name", default="standalone-eval.json")
    p_es.add_argument("--no-tokens", action="store_true")

    p_st = sub.add_parser("status", help="List recent Halo SageMaker jobs.")
    p_st.add_argument("--contains", default="halo-")
    p_st.add_argument("--limit", type=int, default=30)

    p_lg = sub.add_parser("logs", help="Show CloudWatch logs for a SageMaker training job.")
    p_lg.add_argument("--job-name", required=True)
    p_lg.add_argument("--tail", type=int, default=120)

    p_stop = sub.add_parser("stop", help="Stop an in-progress SageMaker training job.")
    p_stop.add_argument("--job-name", required=True)

    p_pull = sub.add_parser("pull-outputs", help="Extract completed SageMaker output tarballs locally.")
    p_pull.add_argument("--job-name", default="")
    p_pull.add_argument("--contains", default="halo-")
    p_pull.add_argument("--limit", type=int, default=40)
    p_pull.add_argument("--local-dir", default="/tmp/halo-evals")
    p_pull.add_argument("--force", action="store_true")

    p_tear = sub.add_parser("teardown", help="Delete Halo-created S3 bucket, ECR repos, CodeBuild, and optional IAM roles.")
    p_tear.add_argument("--yes", action="store_true")
    p_tear.add_argument("--include-iam", action="store_true")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Dispatch AWS SageMaker orchestration subcommands."""
    args = parse_args(argv)
    if args.cmd == "bootstrap":
        cmd_bootstrap(args)
    elif args.cmd == "build-env-grpo-image":
        cmd_build_env_grpo_image(args)
    elif args.cmd == "sync-code":
        cmd_sync_code(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "logs":
        cmd_logs(args)
    elif args.cmd == "stop":
        cmd_stop(args)
    elif args.cmd == "pull-outputs":
        cmd_pull_outputs(args)
    elif args.cmd == "teardown":
        cmd_teardown(args)
    elif args.cmd == "sft":
        _submit_sagemaker_task(
            args=args,
            mode="sft",
            task_payload={
                "mode": "sft",
                "config": args.config,
                "nproc": args.nproc,
                "extra_args": list(args.extra_args),
            },
            repo_name=ECR_BLACKWELL_REPO,
            repo_tag=ECR_BLACKWELL_TAG,
            default_volume_gb=250,
            needs_wc=False,
        )
    elif args.cmd == "grpo":
        _submit_sagemaker_task(
            args=args,
            mode="grpo",
            task_payload={
                "mode": "grpo",
                "config": args.config,
                "base_id": args.base_id,
                "lora_id": args.lora_id,
                "nproc": args.nproc,
                "extra_args": list(args.extra_args),
            },
            repo_name=ECR_BLACKWELL_REPO,
            repo_tag=ECR_BLACKWELL_TAG,
            default_volume_gb=300,
            needs_wc=False,
        )
    elif args.cmd == "env-grpo":
        _submit_sagemaker_task(
            args=args,
            mode="env-grpo",
            task_payload={
                "mode": "env-grpo",
                "config": args.config,
                "base_id": args.base_id,
                "lora_id": args.lora_id,
                "profile": args.model_profile,
                "enable_thinking": bool(args.enable_thinking),
                "vllm_cuda_devices": args.vllm_cuda_devices,
                "trainer_cuda_devices": args.trainer_cuda_devices,
                "max_model_len": int(args.max_model_len),
                "gpu_memory_utilization": float(args.gpu_memory_utilization),
                "extra_args": list(args.extra_args),
            },
            repo_name=ECR_ENV_GRPO_REPO,
            repo_tag=ECR_ENV_GRPO_TAG,
            default_volume_gb=350,
            needs_wc=True,
        )
    elif args.cmd == "rollout":
        cli_args = [
            "--profile",
            args.model_profile,
            "--model-id",
            args.model_id,
            "--output-dataset-repo",
            args.output_dataset_repo,
            "--rl-dataset-repo",
            args.rl_dataset_repo,
            "--report-name",
            args.report_name,
            "--tensor-parallel-size",
            str(args.tp),
            "--num-generations",
            str(args.num_generations),
            "--temperature",
            str(args.temperature),
            "--max-workers",
            str(args.max_workers),
            "--max-branch-prompts",
            str(args.max_branch_prompts),
            "--branch-post-tool",
        ]
        if args.lora_id:
            cli_args.extend(["--lora-id", args.lora_id])
        if args.validation_chat_template:
            cli_args.extend(["--validation-chat-template", args.validation_chat_template])
        if args.prompt_preset != "v2":
            cli_args.extend(["--prompt-preset", args.prompt_preset])
        _submit_sagemaker_task(
            args=args,
            mode="rollout",
            task_payload={"mode": "rollout", "args": cli_args},
            repo_name=ECR_VLLM_REPO,
            repo_tag=ECR_VLLM_TAG,
            default_volume_gb=250,
            needs_wc=True,
        )
    elif args.cmd == "eval":
        cli_args = [
            "--model-id",
            args.model_id,
            "--profile",
            args.model_profile,
            "--run-prefix",
            args.run_prefix,
            "--tensor-parallel-size",
            str(args.tp),
            "--concurrency",
            str(args.concurrency),
            "--bfcl-workers",
            str(args.bfcl_workers),
            "--mmlu-count",
            str(args.mmlu_count),
            "--wc-audit-count",
            str(args.wc_audit_count),
        ]
        if int(args.max_model_len) != 16384:
            cli_args.extend(["--max-model-len", str(int(args.max_model_len))])
        if args.lora_id:
            cli_args.extend(["--lora-id", args.lora_id])
        if args.enable_thinking:
            cli_args.append("--enable-thinking")
        if args.run_pa720:
            cli_args.append("--run-pa720")
        if args.run_ood160:
            cli_args.append("--run-ood160")
        if args.run_external:
            cli_args.append("--run-external")
        _submit_sagemaker_task(
            args=args,
            mode="eval",
            task_payload={"mode": "eval", "args": cli_args},
            repo_name=ECR_VLLM_REPO,
            repo_tag=ECR_VLLM_TAG,
            default_volume_gb=250,
            needs_wc=True,
        )
    elif args.cmd == "eval-inkling":
        cli_args = [
            "--model-id",
            args.model_id,
            "--run-prefix",
            args.run_prefix,
            "--batch-size",
            str(args.batch_size),
            "--bfcl-workers",
            str(args.bfcl_workers),
            "--mmlu-count",
            str(args.mmlu_count),
            "--wc-audit-count",
            str(args.wc_audit_count),
        ]
        if args.lora_id:
            cli_args.extend(["--lora-id", args.lora_id])
        if args.run_pa720:
            cli_args.append("--run-pa720")
        if args.run_ood160:
            cli_args.append("--run-ood160")
        if args.run_external:
            cli_args.append("--run-external")
        _submit_sagemaker_task(
            args=args,
            mode="eval-inkling",
            task_payload={"mode": "eval-inkling", "args": cli_args},
            repo_name=ECR_BLACKWELL_REPO,
            repo_tag=ECR_BLACKWELL_TAG,
            default_volume_gb=250,
            needs_wc=True,
        )
    elif args.cmd == "eval-standalone":
        cli_args = [
            "--model-id",
            args.model_id,
            "--profile",
            args.model_profile,
            "--backend",
            args.backend,
            "--count",
            str(args.count),
            "--run-label",
            args.run_label,
        ]
        if args.lora_id:
            cli_args.extend(["--lora-id", args.lora_id])
        if args.seed is not None:
            cli_args.extend(["--seed", str(args.seed)])
        if args.seeds:
            cli_args.extend(["--seeds", args.seeds])
        if args.max_episodes and args.max_episodes > 0:
            cli_args.extend(["--max-episodes", str(args.max_episodes)])
        _submit_sagemaker_task(
            args=args,
            mode="eval-standalone",
            task_payload={
                "mode": "eval-standalone",
                "args": cli_args,
                "out_name": args.out_name,
                "no_tokens": bool(args.no_tokens),
            },
            repo_name=ECR_BLACKWELL_REPO,
            repo_tag=ECR_BLACKWELL_TAG,
            default_volume_gb=200,
            needs_wc=False,
        )


if __name__ == "__main__":
    main()
