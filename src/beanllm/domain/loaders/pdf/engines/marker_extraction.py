"""
Marker Engine - Core Extraction Mixin

marker-pdf 결과에서 텍스트, 테이블, 이미지를 추출하는 로직을 담당합니다.
"""

import re
from typing import Any, Dict, List

_PAGE_MARKER = re.compile(r"^\{(\d+)\}-{48}[ \t]*$", re.MULTILINE)


class MarkerExtractionMixin:
    """
    marker-pdf 추출 결과를 파싱하는 Mixin.

    - 페이지 분리
    - Markdown 테이블 추출
    - 이미지 형식 변환
    """

    def _split_into_pages(self, full_text: str, metadata: Dict) -> List[Dict]:
        """
        전체 Markdown 텍스트를 페이지별로 분리

        Args:
            full_text: 전체 Markdown 텍스트
            metadata: marker-pdf 메타데이터

        Returns:
            List[Dict]: 페이지 데이터 리스트
        """
        # Marker prefixes each rendered page with its original page ID.
        parts = _PAGE_MARKER.split(full_text)
        page_ids = [page["page_id"] for page in metadata.get("page_stats", [])]
        texts = {int(page_id): text.strip() for page_id, text in zip(parts[1::2], parts[2::2])}
        if not texts:
            texts[page_ids[0] if page_ids else 0] = full_text.strip()
        return [
            {
                "page": page_id,
                "text": texts.get(page_id, ""),
                "width": 612.0,
                "height": 792.0,
                "metadata": {"source": "marker-pdf"},
            }
            for page_id in page_ids or texts
        ]

    def _extract_tables_from_markdown(self, pages: List[Dict]) -> List[Dict]:
        """
        Markdown 텍스트에서 테이블 추출

        Args:
            pages: 페이지 데이터 리스트

        Returns:
            List[Dict]: 테이블 데이터 리스트
        """
        tables: List[Dict[str, Any]] = []

        table_pattern = r"\|[^\n]+\|\n\|[- \t|]+\|\n(?:\|[^\n]+\|(?:\n|$))+"

        for page in pages:
            for index, match in enumerate(re.finditer(table_pattern, page["text"])):
                tables.append(
                    {
                        "page": page["page"],
                        "table_index": index,
                        "data": self._parse_markdown_table(match.group()),
                        "bbox": (0, 0, 612, 100),
                        "confidence": 0.95,
                        "metadata": {"source": "marker-pdf", "format": "markdown"},
                    }
                )

        return tables

    def _parse_markdown_table(self, table_text: str) -> List[List[str]]:
        """
        Markdown 테이블 파싱

        Args:
            table_text: Markdown 테이블 텍스트

        Returns:
            List[List[str]]: 2D 리스트 형식 테이블 데이터
        """
        lines = table_text.strip().split("\n")
        if len(lines) < 3:
            return []

        table_data = []

        for i, line in enumerate(lines):
            if i == 1:
                continue

            cells = [cell.strip() for cell in line.split("|")[1:-1]]
            if cells:
                table_data.append(cells)

        return table_data

    def _convert_images(self, images: Dict) -> List[Dict]:
        """
        marker-pdf 이미지를 ImageData 형식으로 변환

        Args:
            images: marker-pdf 이미지 딕셔너리

        Returns:
            List[Dict]: 이미지 데이터 리스트
        """
        image_list = []

        for idx, (image_name, image_data) in enumerate(images.items()):
            page_match = re.match(r"_page_(\d+)_", image_name)
            width, height = getattr(image_data, "size", (800, 600))
            image_list.append(
                {
                    "page": int(page_match[1]) if page_match else 0,
                    "image_index": idx,
                    "image": image_data,
                    "format": image_name.rsplit(".", 1)[-1].lower(),
                    "width": width,
                    "height": height,
                    "bbox": (0, 0, width, height),
                    "size": len(image_data) if isinstance(image_data, bytes) else 0,
                    "metadata": {"source": "marker-pdf", "name": image_name},
                }
            )

        return image_list
