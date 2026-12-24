"""
Surya Engine 테스트 (surya-ocr >= 0.24 API)

- 변환 로직과 호출 방식은 가짜 predictor로 검사하므로 surya-ocr 없이도 돈다.
- 실제 OCR 테스트는 surya-ocr와 추론 서버(llama-server 등)가 있고
  BEANLLM_SURYA_E2E=1일 때만 돈다 (모델 약 1.3GB 다운로드).
"""

import os
import shutil
from types import SimpleNamespace

import numpy as np
import pytest

from beanllm.domain.ocr.models import OCRConfig

try:
    from surya import RecognitionPredictor  # noqa: F401

    HAS_SURYA = True
except (ImportError, AttributeError):
    HAS_SURYA = False


def _block(html, order, label="Text", bbox=(0, 0, 10, 10), confidence=None, **kw):
    x0, y0, x1, y1 = bbox
    return SimpleNamespace(
        html=html,
        reading_order=order,
        label=label,
        bbox=[x0, y0, x1, y1],
        confidence=confidence,
        skipped=kw.get("skipped", False),
        error=kw.get("error", False),
    )


@pytest.fixture
def engine(monkeypatch):
    """surya 설치 여부와 상관없이 만들 수 있는 엔진 (의존성 체크만 건너뜀)."""
    from beanllm.domain.ocr.engines.surya_engine import SuryaEngine

    monkeypatch.setattr(SuryaEngine, "_check_dependencies", lambda self: None)
    return SuryaEngine()


class TestHtmlToText:
    def test_paragraph_and_breaks(self):
        from beanllm.domain.ocr.engines.surya_engine import html_to_text

        assert html_to_text("<p>Hello  <b>world</b></p><p>둘째&nbsp;줄<br>셋째</p>") == (
            "Hello world\n둘째 줄\n셋째"
        )

    def test_table_cells_are_tab_separated(self):
        from beanllm.domain.ocr.engines.surya_engine import html_to_text

        html = (
            "<table><tr><th>품목</th><th>금액</th></tr>"
            "<tr><td>Coffee</td><td>$4.50</td></tr></table>"
        )
        assert html_to_text(html) == "품목\t금액\nCoffee\t$4.50"

    def test_empty(self):
        from beanllm.domain.ocr.engines.surya_engine import html_to_text

        assert html_to_text("") == ""
        assert html_to_text("<p>   </p>") == ""


class TestConvertResult:
    def test_orders_by_reading_order_and_filters(self, engine):
        page = SimpleNamespace(
            blocks=[
                _block("<p>second</p>", 1, bbox=(0, 50, 100, 60), confidence=0.9),
                _block("<h1>Title</h1>", 0, label="SectionHeader", bbox=(0, 0, 100, 20)),
                _block("", 2, label="Picture", skipped=True),
                _block("<p>broken</p>", 3, error=True),
                _block("<p>faint</p>", 4, confidence=0.1),
            ],
            image_bbox=[0, 0, 100, 100],
        )
        result = engine._convert_result(page, OCRConfig(language="en", confidence_threshold=0.5))

        assert result["text"] == "Title\nsecond"
        assert [line.text for line in result["lines"]] == ["Title", "second"]
        assert result["lines"][1].bbox.y0 == 50
        assert result["confidence"] == pytest.approx((1.0 + 0.9) / 2)
        meta = result["metadata"]
        assert meta["engine"] == "Surya"
        assert (meta["total_blocks"], meta["valid_lines"], meta["filtered_lines"]) == (5, 2, 3)
        assert [b["label"] for b in meta["blocks"]][:2] == ["SectionHeader", "Text"]
        assert [b["kept"] for b in meta["blocks"]] == [True, True, False, False, False]

    def test_table_html_kept_in_metadata(self, engine):
        html = "<table><tr><td>a</td><td>b</td></tr></table>"
        page = SimpleNamespace(blocks=[_block(html, 0, label="Table")], image_bbox=[0, 0, 1, 1])
        result = engine._convert_result(page, OCRConfig())
        assert result["text"] == "a\tb"
        assert result["metadata"]["blocks"][0]["html"] == html

    def test_no_blocks(self, engine):
        result = engine._convert_result(SimpleNamespace(blocks=[], image_bbox=[]), OCRConfig())
        assert result["text"] == ""
        assert result["lines"] == []
        assert result["confidence"] == 0.0


class TestRecognize:
    def test_calls_full_page_with_rgb_pil_image(self, engine):
        calls = []

        def fake_predictor(images, **kwargs):
            calls.append((images, kwargs))
            return [SimpleNamespace(blocks=[_block("<p>ok</p>", 0)], image_bbox=[0, 0, 4, 4])]

        engine._model = fake_predictor
        gray = np.zeros((4, 4), dtype=np.uint8)
        result = engine.recognize(gray, OCRConfig())

        assert result["text"] == "ok"
        ((images, kwargs),) = calls
        assert kwargs == {"full_page": True}
        assert images[0].mode == "RGB"

    def test_close_stops_only_own_manager(self, engine):
        stopped = []
        engine._manager = SimpleNamespace(stop=lambda: stopped.append(True))
        engine.close()
        assert stopped == [True]

        from beanllm.domain.ocr.engines.surya_engine import SuryaEngine

        shared = SimpleNamespace(stop=lambda: stopped.append("shared"))
        other = SuryaEngine(manager=shared)
        other.close()
        assert stopped == [True]

    def test_repr(self, engine):
        assert repr(engine) == "SuryaEngine(model=not loaded)"


class TestDependencies:
    @pytest.mark.skipif(HAS_SURYA, reason="surya-ocr installed")
    def test_missing_surya_raises_with_install_hint(self):
        from beanllm.domain.ocr import beanOCR
        from beanllm.domain.ocr.engines.surya_engine import SuryaEngine

        with pytest.raises(ImportError, match=r"surya-ocr>=0\.24"):
            SuryaEngine()
        with pytest.raises(ImportError, match=r"beanllm\[surya\]"):
            beanOCR(engine="surya")

    @pytest.mark.skipif(not HAS_SURYA, reason="surya-ocr not installed")
    def test_bean_ocr_builds_surya_engine(self):
        from beanllm.domain.ocr import beanOCR

        ocr = beanOCR(engine="surya", language="en")
        assert ocr._engine.name == "Surya"


@pytest.mark.slow
@pytest.mark.skipif(
    not (HAS_SURYA and os.environ.get("BEANLLM_SURYA_E2E") == "1"),
    reason="set BEANLLM_SURYA_E2E=1 with surya-ocr and an inference backend installed",
)
@pytest.mark.skipif(
    not (shutil.which("llama-server") or os.environ.get("SURYA_INFERENCE_URL")),
    reason="no llama-server binary or SURYA_INFERENCE_URL",
)
class TestSuryaEngineRealOCR:
    def test_reads_rendered_text(self):
        from PIL import Image, ImageDraw, ImageFont

        from beanllm.domain.ocr.engines.surya_engine import SuryaEngine

        img = Image.new("RGB", (900, 260), "white")
        draw = ImageDraw.Draw(img)
        font = ImageFont.load_default(size=40)
        draw.text((40, 40), "Field Log Receipt", fill="black", font=font)
        draw.text((40, 140), "Total 12.45 USD", fill="black", font=font)

        engine = SuryaEngine()
        try:
            result = engine.recognize(np.array(img), OCRConfig(language="en"))
        finally:
            engine.close()

        text = result["text"].lower()
        assert "receipt" in text
        assert "12.45" in text
        assert result["lines"]
