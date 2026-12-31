"""PDF -> Docling -> (1) Docling JSON, the frozen parse used for chunking, and (2) Markdown with <!--PAGE:n--> markers.
Parse once: an existing JSON is reused unless force=True. Docling and its models load only when a PDF is converted."""
import hashlib
from pathlib import Path

from src.schemas import ParseStats
from src.text_utils import normalize_markdown

PAGE_MARKER = "<!--PAGE:{n}-->"
THIN_CHARS_PER_PAGE = 150          # below this a document is almost certainly a scan parsed without OCR


def docling_to_markdown(doc) -> str:
    """One export per page so page numbers stay exact even when a page has no text."""
    parts = [PAGE_MARKER.format(n=n) + "\n\n" + doc.export_to_markdown(page_no=n).strip()
             for n in sorted(doc.pages.keys())]
    return "\n\n".join(parts)


def build_converter(parse_cfg):
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions, TableFormerMode
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    opts.do_ocr = bool(parse_cfg.get("ocr", False))
    opts.do_table_structure = True
    opts.table_structure_options.mode = TableFormerMode.ACCURATE
    opts.table_structure_options.do_cell_matching = bool(parse_cfg.get("table_cell_matching", False))
    if opts.do_ocr:
        # Docling's default OCR engine/model is not set up for Vietnamese diacritics: name the engine and languages.
        from docling.datamodel.pipeline_options import EasyOcrOptions, OcrMode
        opts.ocr_options = EasyOcrOptions(
            lang=list(parse_cfg.get("ocr_languages", ["vi", "en"])),
            mode=OcrMode.FULL_PAGE if parse_cfg.get("ocr_full_page") else OcrMode.DEFAULT)
    return DocumentConverter(format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)})


def finalize(doc, doc_id, markdown_dir, json_path=None, ocr=False) -> ParseStats:
    """Docling document -> Markdown file + statistics. Pure function: no Docling models needed (used by tests)."""
    md = normalize_markdown(docling_to_markdown(doc))
    Path(markdown_dir).mkdir(parents=True, exist_ok=True)
    (Path(markdown_dir) / f"{doc_id}.md").write_text(md, encoding="utf-8")
    n_pages = len(doc.pages)
    chars = len(md.replace("<!--PAGE:", "").replace("-->", "")) - sum(len(str(n)) for n in doc.pages.keys())
    chars = max(chars, 0)
    stats = ParseStats(n_pages=n_pages, n_tables=len(doc.tables), chars=chars, ocr=ocr)
    if json_path and Path(json_path).exists():
        stats.docling_sha256 = hashlib.sha256(Path(json_path).read_bytes()).hexdigest()
    if n_pages and chars / n_pages < THIN_CHARS_PER_PAGE:
        stats.warnings.append(
            f"thin parse: {chars / n_pages:.0f} characters per page. Probably an image-only PDF parsed without OCR")
    return stats


def parse_document(document, cfg, force=False, converter=None) -> ParseStats:
    from docling_core.types.doc import DoclingDocument

    json_dir, md_dir = Path(cfg["paths"]["docling_json"]), Path(cfg["paths"]["markdown"])
    json_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_dir / f"{document.doc_id}.json"
    ocr = bool(cfg["parse"].get("ocr", False))
    if json_path.exists() and not force:
        doc = DoclingDocument.load_from_json(json_path)
    else:
        converter = converter or build_converter(cfg["parse"])
        doc = converter.convert(document.file_path).document
        doc.save_as_json(json_path)
    return finalize(doc, document.doc_id, md_dir, json_path, ocr)
