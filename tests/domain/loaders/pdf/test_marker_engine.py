"""MarkerEngine tests that do not require Marker model downloads."""

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import fitz
import pytest
from PIL import Image

from beanllm.domain.loaders.pdf import beanPDFLoader
from beanllm.domain.loaders.pdf.engines.marker_engine import MarkerEngine

SEPARATOR = "-" * 48
TABLE = "| Name | Value |\n| --- | --- |\n| Foo | 10 |"


@pytest.fixture
def pdf_path(tmp_path):
    path = tmp_path / "test.pdf"
    with fitz.open() as pdf:
        for text in ("First page", "Second page"):
            pdf.new_page().insert_text((72, 72), text)
        pdf.save(path)
    return path


@pytest.fixture
def marker_api(monkeypatch):
    models = ModuleType("marker.models")
    models.create_model_dict = Mock(return_value={"layout_model": object()})
    models.shutdown_models = Mock()

    image = Image.new("RGB", (40, 20))
    rendered = SimpleNamespace(
        markdown=f"{{0}}{SEPARATOR}\n\nFirst page\n\n{{1}}{SEPARATOR}\n\n{TABLE}",
        images={"_page_1_Picture_0.jpeg": image},
        metadata={"page_stats": [{"page_id": 0}, {"page_id": 1}]},
    )
    convert = Mock(return_value=rendered)
    converter_module = ModuleType("marker.converters.pdf")
    converter_module.PdfConverter = Mock(return_value=convert)

    monkeypatch.setitem(sys.modules, "marker", ModuleType("marker"))
    monkeypatch.setitem(sys.modules, "marker.converters", ModuleType("marker.converters"))
    monkeypatch.setitem(sys.modules, "marker.converters.pdf", converter_module)
    monkeypatch.setitem(sys.modules, "marker.models", models)
    return SimpleNamespace(models=models, converter=converter_module.PdfConverter, convert=convert)


def test_missing_marker_is_optional(monkeypatch, pdf_path):
    monkeypatch.setitem(sys.modules, "marker", None)
    monkeypatch.setitem(sys.modules, "marker.converters.pdf", None)

    with pytest.raises(ImportError, match="MarkerEngine requires marker-pdf"):
        MarkerEngine()

    assert "ml" not in beanPDFLoader(pdf_path)._engines


def test_loader_registers_marker_without_loading_models(pdf_path, marker_api):
    loader = beanPDFLoader(pdf_path, strategy="ml")

    assert isinstance(loader._engines["ml"], MarkerEngine)
    marker_api.models.create_model_dict.assert_not_called()


def test_extract_uses_modern_marker_api(pdf_path, marker_api):
    engine = MarkerEngine()
    result = engine.extract(pdf_path, {})

    marker_api.models.create_model_dict.assert_called_once_with(device="cpu")
    marker_api.converter.assert_called_once_with(
        artifact_dict=marker_api.models.create_model_dict.return_value,
        config={"mode": "fast", "paginate_output": True, "extract_images": True},
    )
    marker_api.convert.assert_called_once_with(str(pdf_path))
    assert [page["text"] for page in result["pages"]] == ["First page", TABLE]
    assert result["markdown"] == f"First page\n\n{TABLE}"
    assert result["metadata"]["total_pages"] == 2
    assert result["metadata"]["marker_metadata"] == marker_api.convert.return_value.metadata
    assert result["tables"][0]["page"] == 1
    assert result["tables"][0]["data"] == [["Name", "Value"], ["Foo", "10"]]
    image = result["images"][0]
    assert (image["page"], image["format"], image["width"], image["height"]) == (1, "jpeg", 40, 20)


@pytest.mark.parametrize(
    ("default_limit", "options", "page_range"),
    [(1, {}, [0]), (1, {"max_pages": 5}, [0, 1]), (1, {"max_pages": None}, None)],
)
def test_max_pages_translates_to_bounded_marker_page_range(
    pdf_path, marker_api, default_limit, options, page_range
):
    MarkerEngine(max_pages=default_limit).extract(pdf_path, options)

    assert marker_api.converter.call_args.kwargs["config"].get("page_range") == page_range


def test_rejects_negative_page_limit(pdf_path, marker_api):
    with pytest.raises(ValueError, match="max_pages must be nonnegative"):
        MarkerEngine().extract(pdf_path, {"max_pages": -1})
    marker_api.converter.assert_not_called()


def test_extraction_flags(pdf_path, marker_api):
    config = {"to_markdown": False, "extract_tables": False, "extract_images": False}
    result = MarkerEngine().extract(pdf_path, config)

    assert marker_api.converter.call_args.kwargs["config"]["extract_images"] is False
    assert result["markdown"] is None
    assert result["tables"] == []
    assert result["images"] == []
    assert result["pages"][0]["text"] == "First page"


def test_preserves_blank_pages(pdf_path, marker_api):
    rendered = marker_api.convert.return_value
    rendered.markdown = f"{{1}}{SEPARATOR}\n\nSecond page"

    result = MarkerEngine().extract(pdf_path, {})

    assert [(p["page"], p["text"]) for p in result["pages"]] == [(0, ""), (1, "Second page")]
    assert result["markdown"] == "Second page"


def test_cache_hit_and_model_reuse(pdf_path, marker_api):
    engine = MarkerEngine()
    first = engine.extract(pdf_path, {})
    cached = engine.extract(pdf_path, {})
    engine.extract(pdf_path, {"extract_images": False})

    assert first["metadata"]["from_cache"] is False
    assert cached["metadata"]["from_cache"] is True
    assert marker_api.convert.call_count == 2
    marker_api.models.create_model_dict.assert_called_once()


def test_clear_cache_shuts_down_marker_models(pdf_path, marker_api):
    engine = MarkerEngine()
    engine.extract(pdf_path, {})
    engine.clear_cache()
    engine.extract(pdf_path, {})

    marker_api.models.shutdown_models.assert_called_once_with(
        marker_api.models.create_model_dict.return_value
    )
    assert marker_api.models.create_model_dict.call_count == 2


def test_gpu_uses_marker_default_mode(pdf_path, marker_api, monkeypatch):
    engine = MarkerEngine(use_gpu=True)
    cleanup = Mock()
    monkeypatch.setattr(engine, "_cleanup_gpu_memory", cleanup)

    engine.extract(pdf_path, {})

    marker_api.models.create_model_dict.assert_called_once_with(device=None)
    assert "mode" not in marker_api.converter.call_args.kwargs["config"]
    cleanup.assert_called_once()


def test_missing_pdf_does_not_load_models(tmp_path, marker_api):
    with pytest.raises(FileNotFoundError):
        MarkerEngine().extract(tmp_path / "missing.pdf", {})
    marker_api.models.create_model_dict.assert_not_called()
