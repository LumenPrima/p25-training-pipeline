"""Load and validate pipeline configuration."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import yaml


def load_config(config_path="config.yaml"):
    """Load config.yaml and resolve paths + env vars.

    Returns a nested SimpleNamespace for dot-access (cfg.sources.api.base_url).
    """
    config_path = Path(config_path)
    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path) as f:
        raw = yaml.safe_load(f)

    # Resolve secrets from environment
    raw["elevenlabs_api_key"] = os.environ.get("ELEVENLABS_API_KEY", "")
    raw.setdefault("sources", {}).setdefault("api", {})["auth_token"] = os.environ.get("TR_ENGINE_TOKEN", "")

    # Resolve relative paths to absolute (relative to config file's directory)
    base_dir = config_path.parent.resolve()
    paths = raw.get("paths", {})
    for key, val in paths.items():
        if val and not Path(val).is_absolute():
            paths[key] = str(base_dir / val)

    # Also resolve other path-like fields
    ds = raw.get("dataset", {})
    for key in ("librispeech_path", "corrections_path", "gold_eval_path"):
        val = ds.get(key, "")
        if val and not Path(val).is_absolute():
            ds[key] = str(base_dir / val)

    norm = raw.get("normalization", {})
    val = norm.get("dispatch_words_path", "")
    if val and not Path(val).is_absolute():
        norm["dispatch_words_path"] = str(base_dir / val)

    eval_cfg = raw.get("evaluation", {})
    for key in ("eval_audio_dir", "selection_json"):
        val = eval_cfg.get(key, "")
        if val and not Path(val).is_absolute():
            eval_cfg[key] = str(base_dir / val)

    return _dict_to_namespace(raw)


# Keys whose values should stay as plain dicts (used as mappings/lookups)
_KEEP_AS_DICT = {
    "duration_buckets", "tag_proportions", "content_type_map",
}


def _dict_to_namespace(d, _key=None):
    """Recursively convert dict to SimpleNamespace for dot-access.

    Dicts under keys listed in _KEEP_AS_DICT are preserved as plain dicts.
    """
    if isinstance(d, dict):
        if _key in _KEEP_AS_DICT:
            return d
        return SimpleNamespace(**{k: _dict_to_namespace(v, _key=k) for k, v in d.items()})
    if isinstance(d, list):
        return [_dict_to_namespace(item, _key=_key) if isinstance(item, dict) else item for item in d]
    return d


def require_api_key(cfg):
    """Fail fast if ELEVENLABS_API_KEY is not set."""
    if not cfg.elevenlabs_api_key:
        print("ERROR: ELEVENLABS_API_KEY environment variable is required.", file=sys.stderr)
        print("  export ELEVENLABS_API_KEY='sk_...'", file=sys.stderr)
        sys.exit(1)
    return cfg.elevenlabs_api_key


def add_config_arg(parser):
    """Add --config argument to an argparse parser."""
    parser.add_argument(
        "--config", default="config.yaml",
        help="Path to config.yaml (default: config.yaml in script directory)",
    )


def resolve_config_path(args):
    """Resolve the config path, checking script directory as fallback."""
    p = Path(args.config)
    if p.exists():
        return str(p)
    # Try relative to this file's directory
    fallback = Path(__file__).parent / args.config
    if fallback.exists():
        return str(fallback)
    return str(p)  # will error in load_config
