# OCR Processing System

Automated OCR pipeline to extract structured data from vehicle repair work orders using PaddleOCR (PP-OCRv5).

## Features
- Spatial coordinate-based field extraction
- SQLite persistence with MD5 deduplication
- Multi-sheet Excel and JSON export

## Installation
```bash
pip install paddlepaddle paddleocr pdf2image pillow pandas openpyxl
brew install poppler  # macOS only
```

## Usage
```bash
# Single file
python repair_order_ocr.py -i 维修单据.pdf -o result.xlsx

# Batch processing
python repair_order_ocr.py -i ./单据目录/ -o results.xlsx --batch

# Export from existing database
python repair_order_ocr.py --export-only -o results.xlsx
```
