import pypdf
import pandas as pd
import re
from typing import List, Dict

class PDFProcessor:
    def __init__(self):
        self.patterns = [
            r'([\w\s\-&\.]+(?:Revenues?|Income|Expenses?|Costs?|Profits?|Loss(?:es)?|Margins?|Total|Sales|Assets|Liabilities|Equity))[:\s]+[\$]?([\d,]+(?:\.\d{2})?)',
            r'([\w\s\-&\.]+(?:Q[1-4]|Quarter|Year|Month))[:\s]+[\$]?([\d,]+(?:\.\d{2})?)',
            r'([\w\s\-&\.]+)[:\s]+[\$]?\(([\d,]+(?:\.\d{2})?)\)',
            r'([\w\s\-&\.]+)[:\s]+[\$]?(-[\d,]+(?:\.\d{2})?)'
        ]

    def extract_data(self, file_path: str) -> pd.DataFrame:
        """Extract financial data from PDF"""
        text = self._read_pdf(file_path)
        data = self._extract_financial_data(text)
        return self._create_dataframe(data)

    def _read_pdf(self, file_path: str) -> str:
        """Read PDF file and extract text"""
        with open(file_path, 'rb') as file:
            pdf_reader = pypdf.PdfReader(file)
            return '\n'.join(
                page.extract_text() or '' for page in pdf_reader.pages
            )

    def _extract_financial_data(self, text: str) -> List[Dict]:
        """Extract financial data using regex patterns"""
        data = []
        for line in text.split('\n'):
            for pattern_index, pattern in enumerate(self.patterns):
                matches = re.finditer(pattern, line)
                for match in matches:
                    item = match.group(1).strip()
                    value_str = match.group(2).replace(',', '')
                    try:
                        value = -float(value_str) if pattern_index == 2 else float(value_str)
                        data.append({
                            'Item': item,
                            'Value': value,
                            'Original_Text': line.strip()
                        })
                    except ValueError:
                        continue
        return data

    def _create_dataframe(self, data: List[Dict]) -> pd.DataFrame:
        """Create and clean DataFrame from extracted data"""
        df = pd.DataFrame(data)
        return df.drop_duplicates(subset=['Item', 'Value']) if not df.empty else df
