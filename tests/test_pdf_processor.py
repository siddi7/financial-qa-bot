from pypdf import PdfWriter

from src.utils.pdf_processor import PDFProcessor


def test_pdf_without_text_returns_empty_dataframe(tmp_path):
    path = tmp_path / "blank.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.write(path)

    assert PDFProcessor().extract_data(str(path)).empty


def test_extract_signed_financial_amounts():
    records = PDFProcessor()._extract_financial_data(
        "Total Revenue: $1,234.56\nOperating Expenses: (789.10)"
    )

    assert [(row["Item"], row["Value"]) for row in records] == [
        ("Total Revenue", 1234.56),
        ("Operating Expenses", -789.10),
    ]
