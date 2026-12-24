"""
Surya Engine

Surya OCR 엔진 - 복잡한 레이아웃 전문.

surya-ocr 0.24 이후 Surya는 레이아웃 분석과 OCR을 하나의 VLM으로 처리하고,
`surya-ocr` 패키지는 추론 서버(vLLM, llama.cpp, MLX)와 통신하는 가벼운 클라이언트가 됐다.
이 엔진은 그 API(`SuryaInferenceManager` + `RecognitionPredictor`)를 사용한다.

Features:
- 복잡한 레이아웃 처리 (다단 컬럼, 표, 이미지 혼합)
- 읽기 순서(reading order)대로 블록 정렬
- 표는 HTML(`<table>`)로 보존 (metadata["blocks"][i]["html"])
- 90+ 언어 지원
"""

from __future__ import annotations

from html.parser import HTMLParser
from typing import Any, Dict, List, Optional

import numpy as np

from beanllm.domain.ocr.models import BoundingBox, OCRConfig, OCRTextLine
from beanllm.utils.logging import get_logger

from .base import BaseOCREngine

logger = get_logger(__name__)

_INSTALL_HINT = (
    "surya-ocr>=0.24 is required for SuryaEngine. "
    "Install it with: pip install 'beanllm[surya]' "
    "(and an inference backend: `brew install llama.cpp` on CPU/Apple Silicon, "
    "or Docker + NVIDIA Container Toolkit for vLLM)"
)

# 블록 HTML 안에서 줄을 바꾸는 태그
_BREAK_TAGS = {"br", "p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "table"}
_CELL_TAGS = {"td", "th"}


class _TextExtractor(HTMLParser):
    """블록 HTML을 평문으로 바꾼다 (표 셀은 탭, 행과 문단은 줄바꿈)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: List[str] = []

    def handle_starttag(self, tag: str, attrs: Any) -> None:
        if tag == "br":
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in _CELL_TAGS:
            self._parts.append("\t")
        elif tag in _BREAK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        self._parts.append(data)

    def text(self) -> str:
        out = []
        for line in "".join(self._parts).split("\n"):
            cells = [" ".join(cell.split()) for cell in line.split("\t")]
            cells = [cell for cell in cells if cell]
            if cells:
                out.append("\t".join(cells))
        return "\n".join(out)


def html_to_text(html: str) -> str:
    """Surya 블록 HTML → 평문."""
    if not html:
        return ""
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return parser.text()


class SuryaEngine(BaseOCREngine):
    """
    Surya 엔진 (복잡한 레이아웃 전문 OCR, surya-ocr >= 0.24)

    추론 서버는 surya가 처음 쓸 때 자동으로 띄운다.
    - NVIDIA GPU: vLLM (Docker/Podman)
    - CPU / Apple Silicon: llama.cpp의 `llama-server`
    - 이미 떠 있는 서버: `SURYA_INFERENCE_URL=http://host:port/v1`
    백엔드 선택은 `SURYA_INFERENCE_BACKEND`(vllm | llamacpp | mlx)로 바꿀 수 있다.

    결과의 한 줄(OCRTextLine)은 Surya의 레이아웃 블록 하나다 (문단, 제목, 표 등).
    블록의 라벨과 원본 HTML은 metadata["blocks"]에 읽기 순서대로 들어 있다.

    Example:
        ```python
        from beanllm.domain.ocr.engines import SuryaEngine
        from beanllm.domain.ocr.models import OCRConfig

        engine = SuryaEngine()
        result = engine.recognize(image, OCRConfig(language="ko"))
        print(result["text"])
        engine.close()  # 자동으로 띄운 추론 서버 종료
        ```
    """

    def __init__(self, manager: Optional[Any] = None):
        """
        Args:
            manager: 공유할 `surya.SuryaInferenceManager` (없으면 처음 인식할 때 만든다)

        Raises:
            ImportError: surya-ocr(>=0.24)가 설치되지 않은 경우
        """
        super().__init__(name="Surya")
        self._check_dependencies()
        self._manager = manager
        self._owns_manager = manager is None
        self._model: Optional[Any] = None  # RecognitionPredictor (lazy)

    def _check_dependencies(self) -> None:
        try:
            from surya import RecognitionPredictor, SuryaInferenceManager  # noqa: F401
        except (ImportError, AttributeError) as e:
            raise ImportError(_INSTALL_HINT) from e

    def _init_model(self) -> Any:
        """RecognitionPredictor 준비 (lazy). 서버는 첫 추론 때 surya가 띄운다."""
        if self._model is not None:
            return self._model

        from surya import RecognitionPredictor, SuryaInferenceManager

        if self._manager is None:
            self._manager = SuryaInferenceManager()
            logger.info(f"Surya inference backend: {self._manager.method}")
        self._model = RecognitionPredictor(self._manager)
        return self._model

    def recognize(self, image: np.ndarray, config: OCRConfig) -> Dict:
        """
        Surya로 텍스트 인식 (전체 페이지 모드: 레이아웃 + OCR을 한 번에)

        Args:
            image: 입력 이미지 (numpy array, RGB 또는 grayscale)
            config: OCR 설정. 추론 장치는 surya 백엔드 설정을 따르므로
                `config.use_gpu`는 쓰지 않는다.

        Returns:
            dict: text, lines, confidence, language, metadata
        """
        from PIL import Image

        predictor = self._init_model()

        pil_image = Image.fromarray(image)
        if pil_image.mode != "RGB":
            pil_image = pil_image.convert("RGB")

        pages = predictor([pil_image], full_page=True)
        return self._convert_result(pages[0], config)

    def _convert_result(self, page: Any, config: OCRConfig) -> Dict:
        """
        Surya `PageOCRResult`를 표준 형식으로 변환

        건너뛴 블록(그림 등), 오류 블록, 빈 블록, 신뢰도 미달 블록은 lines에서 빠진다.
        """
        blocks = sorted(page.blocks, key=lambda b: b.reading_order)

        lines: List[OCRTextLine] = []
        block_meta: List[Dict[str, Any]] = []
        total_confidence = 0.0

        for block in blocks:
            text = html_to_text(block.html)
            confidence = 1.0 if block.confidence is None else float(block.confidence)
            kept = (
                not block.skipped
                and not block.error
                and bool(text)
                and confidence >= config.confidence_threshold
            )
            block_meta.append(
                {
                    "label": block.label,
                    "reading_order": block.reading_order,
                    "html": block.html,
                    "kept": kept,
                }
            )
            if not kept:
                continue

            x0, y0, x1, y1 = block.bbox
            lines.append(
                OCRTextLine(
                    text=text,
                    bbox=BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1, confidence=confidence),
                    confidence=confidence,
                    language=config.language,
                )
            )
            total_confidence += confidence

        return {
            "text": "\n".join(line.text for line in lines),
            "lines": lines,
            "confidence": total_confidence / len(lines) if lines else 0.0,
            "language": config.language,
            "metadata": {
                "engine": self.name,
                "total_blocks": len(blocks),
                "valid_lines": len(lines),
                "filtered_lines": len(blocks) - len(lines),
                "blocks": block_meta,
            },
        }

    def close(self) -> None:
        """이 엔진이 만든 추론 서버를 멈춘다 (넘겨받은 manager는 건드리지 않음)."""
        if self._owns_manager and self._manager is not None:
            self._manager.stop()
            self._manager = None
        self._model = None

    def __repr__(self) -> str:
        model_loaded = "loaded" if self._model is not None else "not loaded"
        return f"SuryaEngine(model={model_loaded})"
