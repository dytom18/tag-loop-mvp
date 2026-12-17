"""Read-only checks shared by local model export endpoints."""

from hashlib import sha256
from pathlib import Path
import re

from .services.inference_service import (
    BASE_MODEL, EMBEDDING_DIMENSION, ENCODER_FILES, VERSION_PATTERN, check_modules, read_json,
)


def validate_export_options(domain: str, kind: str, version: str, rule_version: str) -> None:
    if not domain or len(domain) > 100:
        raise ValueError('请选择要导出的知识库')
    if kind not in ('classification', 'reason'):
        raise ValueError('请选择分级模型或理由模型')
    if not re.fullmatch(VERSION_PATTERN, version) or len(version) > 80:
        raise ValueError('模型版本请使用 1.0.0 这样的格式')
    if not rule_version.strip() or len(rule_version) > 200:
        raise ValueError('请填写适用的制度版本（最多 200 字）')


def classification_model_path(model_root: Path, domain: str) -> Path:
    return model_root / sha256(domain.encode('utf-8')).hexdigest()[:16]


def classification_export_status(model_root: Path, domain: str) -> dict:
    unavailable = {'ready': False, 'portable': False, 'reason': '当前知识库还没有可导出的完整分级模型',
                   'message': '当前知识库还没有可导出的完整分级模型'}
    try:
        # Windows may supply an 8.3 temp path. Normalize the root before
        # comparing children, without allowing links to redirect model reads.
        if any(p.is_symlink() or p.is_junction() for p in (model_root, *model_root.parents)):
            return unavailable
        source = classification_model_path(model_root.resolve(strict=True), domain)
        if source.is_symlink() or source.is_junction() or not source.is_dir():
            return unavailable
        required = {'metadata.json', 'head.joblib'} | {f'encoder/{name}' for name in ENCODER_FILES}
        for name in required:
            path = source / name
            if not path.is_file() or path.is_symlink() or path.resolve() != path:
                return unavailable
        metadata = read_json(source / 'metadata.json')
        if (not isinstance(metadata, dict) or metadata.get('domain') != domain
                or metadata.get('base_model') != BASE_MODEL
                or metadata.get('embedding_dim') != EMBEDDING_DIMENSION
                or not isinstance(metadata.get('classes'), list) or len(metadata['classes']) < 2):
            return {**unavailable, 'reason': '现有模型版本不兼容，请检查模型文件',
                    'message': '现有模型版本不兼容，请检查模型文件'}
        check_modules(source / 'encoder/modules.json')
        return {'ready': True, 'portable': True, 'reason': '', 'message': '已有模型可直接导出，无需重新训练',
                'base_model': BASE_MODEL, 'classes': metadata['classes'],
                'sample_count': metadata.get('samples_seen', 0), 'trained_at': metadata.get('updated_at')}
    except (OSError, ValueError, TypeError):
        return unavailable
