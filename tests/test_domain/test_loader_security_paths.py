"""validate_file_path: allowed directories compare whole path components."""

from unittest.mock import patch

import pytest

from beanllm.domain.loaders.advanced import security


def test_sibling_with_same_prefix_is_denied(tmp_path):
    allowed = tmp_path / "app"
    sibling = tmp_path / "app2"
    allowed.mkdir()
    sibling.mkdir()
    (sibling / "secret.txt").write_text("x")
    with patch.object(security, "ALLOWED_DIRECTORIES", [allowed]):
        with pytest.raises(ValueError, match="Access denied"):
            security.validate_file_path(sibling / "secret.txt")


def test_file_inside_allowed_dir_is_accepted(tmp_path):
    allowed = tmp_path / "app"
    allowed.mkdir()
    (allowed / "ok.txt").write_text("x")
    with patch.object(security, "ALLOWED_DIRECTORIES", [allowed]):
        assert security.validate_file_path(allowed / "ok.txt") == (allowed / "ok.txt").resolve()
