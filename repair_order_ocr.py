"""
维修单据 OCR 结构化提取脚本 v3
基于 PaddleOCR 3.5，使用坐标匹配提取多列表单字段

依赖:
    pip install paddlepaddle paddleocr pdf2image pillow pandas openpyxl

用法:
    python repair_order_ocr.py -i 维修单据.pdf -o result.xlsx
    python repair_order_ocr.py -i ./单据目录/ -o results.xlsx --batch
    python repair_order_ocr.py --export-only -o results.xlsx
"""

import re
import json
import sqlite3
import hashlib
import argparse
import logging
from pathlib import Path
from dataclasses import dataclass, asdict, field
from typing import Optional

import numpy as np
import pandas as pd
from pdf2image import convert_from_path
from paddleocr import PaddleOCR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

DB_PATH = "repair_orders.db"
CONF_THRESHOLD = 0.6


# ══════════════════════════════════════════════════════════════
#  数据结构
# ══════════════════════════════════════════════════════════════

@dataclass
class ServiceItem:
    seq: str = ""
    code: str = ""
    name: str = ""
    unit_price: float = 0.0
    labor_hours: float = 0.0
    unit: str = ""
    discount: float = 0.0
    amount: float = 0.0
    technician: str = ""
    salesperson: str = ""
    package_balance: str = ""


@dataclass
class PartItem:
    seq: str = ""
    code: str = ""
    name: str = ""
    unit_price: float = 0.0
    quantity: float = 0.0
    unit: str = ""
    discount: float = 0.0
    amount: float = 0.0
    technician: str = ""
    salesperson: str = ""
    package_balance: str = ""


@dataclass
class RepairOrder:
    order_no: str = ""
    customer_name: str = ""
    phone: str = ""
    fuel_level: str = ""
    license_plate: str = ""
    vin: str = ""
    entry_mileage: str = ""
    entry_time: str = ""
    vehicle_type: str = ""
    engine_no: str = ""
    service_advisor: str = ""
    exit_time: str = ""
    description: str = ""
    service_items: list = field(default_factory=list)
    part_items: list = field(default_factory=list)
    labor_fee: float = 0.0
    material_fee: float = 0.0
    surcharge: float = 0.0
    total_amount: float = 0.0
    credit_amount: float = 0.0
    shop_address: str = ""
    bank_card: str = ""
    bank_name: str = ""
    tax_no: str = ""
    service_hotline: str = ""
    rescue_hotline: str = ""
    _source_file: str = field(default="", repr=False)
    _confidence_avg: float = field(default=0.0, repr=False)
    _parse_warnings: list = field(default_factory=list, repr=False)


# ══════════════════════════════════════════════════════════════
#  空间查找工具
# ══════════════════════════════════════════════════════════════

# 字段标签词，不会作为字段值
LABELS = {
    "姓名", "车牌", "车架号", "进厂里程", "进厂时间", "车型",
    "发动机号", "服务顾问", "出厂时间", "电话", "油表数", "备注",
    "描述", "维修项目", "维修配件", "序号", "编码", "单价",
    "工时", "数量", "单位", "折扣", "金额", "施工", "销售", "套餐余数",
    "收银员", "收银员：", "客户签字", "客户签字：", "服务顾问：",
}


def block_y(b: dict) -> float:
    return b["bbox"][0][1]


def block_x(b: dict) -> float:
    return b["bbox"][0][0]


def block_right(b: dict) -> float:
    return b["bbox"][1][0]


def find_label_block(blocks: list[dict], label: str) -> Optional[dict]:
    """找到文字等于 label 的块"""
    for b in blocks:
        if b["text"].strip() == label:
            return b
    return None


def same_row_right(blocks: list[dict], label: str,
                   y_tol: int = 20, value_pattern: str = None) -> str:
    """
    找到 label 块，返回同行（Y坐标差≤y_tol）且在其右侧最近的非标签块文字。
    用于提取表单中与标签同行的字段值（如 油表数 | 0% | 进厂里程 | 334）。
    """
    label_block = find_label_block(blocks, label)
    if not label_block:
        return ""
    ly = block_y(label_block)
    lx = block_right(label_block)  # 标签的右边界

    candidates = [
        b for b in blocks
        if abs(block_y(b) - ly) <= y_tol
        and block_x(b) > lx
        and b["text"].strip() not in LABELS
    ]
    if not candidates:
        return ""

    closest = min(candidates, key=block_x)
    val = closest["text"].strip()
    if value_pattern and not re.fullmatch(value_pattern, val):
        return ""
    return val


def below_label(blocks: list[dict], label: str,
                y_range: int = 60, x_tol: int = 80) -> str:
    """
    找到 label 块，返回在其正下方（X坐标相近、Y坐标在 y_range 内）的块文字。
    用于提取表单中标签在上、值在下的字段（如 姓名↑ / 欣格公司↓）。
    """
    label_block = find_label_block(blocks, label)
    if not label_block:
        return ""
    ly = block_y(label_block)
    lx = block_x(label_block)

    candidates = [
        b for b in blocks
        if block_y(b) > ly
        and block_y(b) - ly <= y_range
        and abs(block_x(b) - lx) <= x_tol
        and b["text"].strip() not in LABELS
    ]
    if not candidates:
        return ""
    return min(candidates, key=block_y)["text"].strip()


# ══════════════════════════════════════════════════════════════
#  OCR 提取器
# ══════════════════════════════════════════════════════════════

class RepairOrderOCR:

    def __init__(self, conf_threshold: float = CONF_THRESHOLD):
        logger.info("初始化 PaddleOCR")
        self.ocr = PaddleOCR(use_textline_orientation=True, lang="ch")
        self.conf_threshold = conf_threshold

    def pdf_to_images(self, pdf_path: str, dpi: int = 200):
        logger.info("转换 PDF → 图片: %s (DPI=%d)", pdf_path, dpi)
        return convert_from_path(pdf_path, dpi=dpi)

    def ocr_image(self, image) -> tuple[list[dict], float]:
        result = self.ocr.predict(np.array(image))
        blocks, scores = [], []

        if result and len(result) > 0:
            r = dict(result[0])
            for text, score, bbox in zip(
                r.get("rec_texts", []),
                r.get("rec_scores", []),
                r.get("rec_polys", [])
            ):
                scores.append(score)
                if score < self.conf_threshold:
                    continue
                text = self._correct(text)
                blocks.append({"text": text, "bbox": bbox, "score": score})

        avg_conf = sum(scores) / len(scores) if scores else 0.0
        logger.info("OCR 完成: %d 块保留 / %d 块总计，平均置信度=%.3f",
                    len(blocks), len(scores), avg_conf)
        return blocks, avg_conf

    @staticmethod
    def _correct(text: str) -> str:
        text = text.translate(str.maketrans("０１２３４５６７８９", "0123456789"))
        return re.sub(r" {2,}", " ", text).strip()

    @staticmethod
    def group_rows(blocks: list[dict], y_tol: int = 15) -> list[list[dict]]:
        if not blocks:
            return []
        sorted_b = sorted(blocks, key=block_y)
        rows, cur = [], [sorted_b[0]]
        for b in sorted_b[1:]:
            if abs(block_y(b) - block_y(cur[-1])) <= y_tol:
                cur.append(b)
            else:
                rows.append(sorted(cur, key=block_x))
                cur = [b]
        rows.append(sorted(cur, key=block_x))
        return rows

    def parse(self, blocks: list[dict], avg_conf: float,
              source_file: str = "") -> RepairOrder:
        order = RepairOrder(_source_file=source_file, _confidence_avg=avg_conf)

        full_text = "\n".join(
            b["text"] for b in sorted(blocks, key=block_y)
        )

        self._parse_header(blocks, full_text, order)
        self._parse_vehicle(blocks, full_text, order)
        self._parse_fees(full_text, order)
        self._parse_shop(full_text, order)

        rows = self.group_rows(blocks)
        row_texts = [" ".join(b["text"] for b in row) for row in rows]
        self._parse_service_items(row_texts, order)
        self._parse_part_items(row_texts, order)

        order._parse_warnings = self._validate(order)
        for w in order._parse_warnings:
            logger.warning("[%s] %s", Path(source_file).name, w)

        return order

    def _parse_header(self, blocks: list[dict], full: str, order: RepairOrder):
        m = re.search(r"单号[：:]\s*(\d{10,})", full)
        if m:
            order.order_no = m.group(1)

    def _parse_vehicle(self, blocks: list[dict], full: str, order: RepairOrder):
        """
        表单字段提取策略：
        - 同行字段（标签和值在同一水平行）→ same_row_right()
        - 上下字段（标签在上、值在下一行）→ below_label()
        - 格式特征明显的字段（VIN、手机号、车牌）→ 正则
        """

        # ── 同行字段（标签左、值右）──────────────────────────
        order.fuel_level     = same_row_right(blocks, "油表数")
        order.entry_mileage  = same_row_right(blocks, "进厂里程", value_pattern=r"\d+")
        order.service_advisor= same_row_right(blocks, "服务顾问", value_pattern=r"[\u4e00-\u9fa5]{2,4}")

        # 进厂时间同行提取，修正 OCR 漏空格 "03-0117:46" → "03-01 17:46"
        entry_time_raw = same_row_right(blocks, "进厂时间",
                                        value_pattern=r"\d{2}-\d{2}\s*\d{2}:\d{2}")
        if entry_time_raw:
            order.entry_time = re.sub(
                r"(\d{2}-\d{2})(\d{2}:\d{2})", r"\1 \2", entry_time_raw)

        order.exit_time = same_row_right(blocks, "出厂时间",
                                          value_pattern=r"\d{2}-\d{2}\s+\d{2}:\d{2}")

        # ── 上下字段（标签上、值下）──────────────────────────
        order.customer_name = below_label(blocks, "姓名", x_tol=300)
        order.vehicle_type  = below_label(blocks, "车型", x_tol=300)
        order.description   = below_label(blocks, "描述")

        # 发动机号在下方，且值需含字母数字（空白时不填）
        eng = below_label(blocks, "发动机号")
        if eng and re.search(r"[A-Za-z0-9]", eng):
            order.engine_no = eng

        # ── 格式特征明显，直接正则 ────────────────────────────
        # 车牌：省份简称 + 字母 + 5-6位
        m = re.search(r"[\u4e00-\u9fa5][A-Z][A-Z0-9]{5,6}", full)
        if m:
            order.license_plate = m.group(0)

        # 手机号：11位
        m = re.search(r"(1[3-9]\d{9})", full)
        if m:
            order.phone = m.group(1)

        # VIN：17位标准格式
        m = re.search(r"([A-HJ-NPR-Z0-9]{17})", full)
        if m:
            order.vin = m.group(1)

    def _parse_fees(self, full: str, order: RepairOrder):
        def get(pat):
            m = re.search(pat, full)
            if not m:
                return 0.0
            try:
                return float(m.group(1).replace(",", ""))
            except:
                return 0.0

        order.labor_fee     = get(r"工时费[：:]\s*([\d,.]+)")
        order.material_fee  = get(r"材料费[：:]\s*([\d,.]+)")
        order.surcharge     = get(r"附加费[：:]\s*([\d,.]+)")
        order.total_amount  = get(r"合计[：:]\s*([\d,.]+)")
        order.credit_amount = get(r"挂账[：:]\s*([\d,.]+)")

    def _parse_shop(self, full: str, order: RepairOrder):
        patterns = {
            "shop_address":   r"地址[：:]\s*(.+)",
            "bank_card":      r"银行卡号[：:]\s*(\d+)",
            "bank_name":      r"开户行[：:]\s*(.+)",
            "tax_no":         r"税号[：:]\s*(\S+)",
            "service_hotline":r"服务热线[：:]\s*(\d+)",
            "rescue_hotline": r"道路救援[：:]\s*(\d+)",
        }
        for attr, pat in patterns.items():
            m = re.search(pat, full)
            if m:
                setattr(order, attr, m.group(1).strip())

    def _parse_service_items(self, row_texts: list[str], order: RepairOrder):
        in_section = False
        for row in row_texts:
            if re.search(r"维修项目", row) and re.search(r"单价|工时", row):
                in_section = True
                continue
            if in_section:
                if re.search(r"维修配件", row):
                    break
                item = self._parse_service_row(row)
                if item:
                    order.service_items.append(asdict(item))

    def _parse_service_row(self, row: str) -> Optional[ServiceItem]:
        m = re.match(
            r"(\d+)\s+(\d{6,}\.?)\s+(.+?)\s+"
            r"([\d.]+)\s+([\d.]+)\s+(\S+)\s+"
            r"([\d.]+)\s+([\d.]+)\s*(\S+)?\s*(\S+)?\s*(\d+)?",
            row.strip()
        )
        if not m:
            return None
        return ServiceItem(
            seq=m.group(1), code=m.group(2).rstrip("."),
            name=m.group(3).strip(),
            unit_price=float(m.group(4)), labor_hours=float(m.group(5)),
            unit=m.group(6), discount=float(m.group(7)), amount=float(m.group(8)),
            technician=m.group(9) or "", salesperson=m.group(10) or "",
            package_balance=m.group(11) or "",
        )

    def _parse_part_items(self, row_texts: list[str], order: RepairOrder):
        in_section = False
        for row in row_texts:
            if re.search(r"维修配件", row) and re.search(r"单价|数量", row):
                in_section = True
                continue
            if in_section:
                if re.search(r"工时费|材料费|合计|单据备注", row):
                    break
                item = self._parse_part_row(row)
                if item:
                    order.part_items.append(asdict(item))

    def _parse_part_row(self, row: str) -> Optional[PartItem]:
        m = re.match(
            r"(\d+)\s+(?:(\d{6,})\s+)?(.+?)\s+"
            r"([\d.]+)\s+([\d.]+)\s+(\S+)\s+"
            r"([\d.]+)\s+([\d.]+)\s*(\S+)?\s*(\S+)?\s*(\d+)?",
            row.strip()
        )
        if not m:
            return None
        return PartItem(
            seq=m.group(1), code=m.group(2) or "",
            name=m.group(3).strip().rstrip("~").strip(),
            unit_price=float(m.group(4)), quantity=float(m.group(5)),
            unit=m.group(6), discount=float(m.group(7)), amount=float(m.group(8)),
            technician=m.group(9) or "", salesperson=m.group(10) or "",
            package_balance=m.group(11) or "",
        )

    @staticmethod
    def _validate(order: RepairOrder) -> list[str]:
        warnings = []
        for f in ["order_no", "license_plate", "customer_name", "total_amount"]:
            v = getattr(order, f, None)
            if not v or (isinstance(v, float) and v == 0.0):
                warnings.append(f"缺失必填字段: {f}")
        computed = round(order.labor_fee + order.material_fee + order.surcharge, 2)
        if order.total_amount and computed and abs(computed - order.total_amount) > 1:
            warnings.append(f"金额不平衡: {computed} ≠ 合计({order.total_amount})")
        return warnings

    def process_pdf(self, pdf_path: str, dpi: int = 200) -> list[RepairOrder]:
        images = self.pdf_to_images(pdf_path, dpi=dpi)
        orders = []
        for i, img in enumerate(images):
            logger.info("处理第 %d/%d 页", i + 1, len(images))
            blocks, avg_conf = self.ocr_image(img)
            order = self.parse(blocks, avg_conf, source_file=str(pdf_path))
            if not order.order_no:
                order.order_no = f"{Path(pdf_path).stem}_p{i+1}"
            orders.append(order)
        return orders


# ══════════════════════════════════════════════════════════════
#  输出管道
# ══════════════════════════════════════════════════════════════

class OutputPipeline:

    def __init__(self, db_path: str = DB_PATH):
        self.db_path = db_path
        self._init_db()

    def _conn(self):
        return sqlite3.connect(self.db_path)

    def _init_db(self):
        with self._conn() as conn:
            conn.executescript("""
            CREATE TABLE IF NOT EXISTS repair_orders (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                order_no        TEXT UNIQUE,
                customer_name   TEXT,
                phone           TEXT,
                fuel_level      TEXT,
                license_plate   TEXT,
                vin             TEXT,
                entry_mileage   TEXT,
                entry_time      TEXT,
                vehicle_type    TEXT,
                engine_no       TEXT,
                service_advisor TEXT,
                exit_time       TEXT,
                description     TEXT,
                labor_fee       REAL,
                material_fee    REAL,
                surcharge       REAL,
                total_amount    REAL,
                credit_amount   REAL,
                shop_address    TEXT,
                bank_card       TEXT,
                bank_name       TEXT,
                tax_no          TEXT,
                service_hotline TEXT,
                rescue_hotline  TEXT,
                confidence_avg  REAL,
                parse_warnings  TEXT,
                source_file     TEXT,
                created_at      TEXT DEFAULT (datetime('now','localtime'))
            );
            CREATE TABLE IF NOT EXISTS service_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_no TEXT,
                seq TEXT, code TEXT, name TEXT,
                unit_price REAL, labor_hours REAL, unit TEXT,
                discount REAL, amount REAL,
                technician TEXT, salesperson TEXT, package_balance TEXT
            );
            CREATE TABLE IF NOT EXISTS part_items (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                order_no TEXT,
                seq TEXT, code TEXT, name TEXT,
                unit_price REAL, quantity REAL, unit TEXT,
                discount REAL, amount REAL,
                technician TEXT, salesperson TEXT, package_balance TEXT
            );
            CREATE TABLE IF NOT EXISTS process_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                file_path    TEXT,
                file_md5     TEXT UNIQUE,
                status       TEXT,
                orders_cnt   INTEGER DEFAULT 0,
                warnings     TEXT,
                error_msg    TEXT,
                processed_at TEXT DEFAULT (datetime('now','localtime'))
            );
            """)
        logger.info("数据库初始化完成: %s", self.db_path)

    @staticmethod
    def _md5(path: str) -> str:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def is_processed(self, file_path: str) -> bool:
        md5 = self._md5(file_path)
        with self._conn() as conn:
            row = conn.execute(
                "SELECT status FROM process_log WHERE file_md5=?", (md5,)
            ).fetchone()
        if row and row[0] == "success":
            logger.info("跳过（已处理）: %s", Path(file_path).name)
            return True
        return False

    def save_order(self, order: RepairOrder):
        d = asdict(order)
        warnings_str = json.dumps(d.pop("_parse_warnings", []), ensure_ascii=False)
        conf = d.pop("_confidence_avg", 0.0)
        src  = d.pop("_source_file", "")
        service_items = d.pop("service_items", [])
        part_items    = d.pop("part_items", [])

        with self._conn() as conn:
            conn.execute("""
                INSERT INTO repair_orders
                    (order_no, customer_name, phone, fuel_level, license_plate,
                     vin, entry_mileage, entry_time, vehicle_type, engine_no,
                     service_advisor, exit_time, description,
                     labor_fee, material_fee, surcharge, total_amount, credit_amount,
                     shop_address, bank_card, bank_name, tax_no,
                     service_hotline, rescue_hotline,
                     confidence_avg, parse_warnings, source_file)
                VALUES
                    (:order_no, :customer_name, :phone, :fuel_level, :license_plate,
                     :vin, :entry_mileage, :entry_time, :vehicle_type, :engine_no,
                     :service_advisor, :exit_time, :description,
                     :labor_fee, :material_fee, :surcharge, :total_amount, :credit_amount,
                     :shop_address, :bank_card, :bank_name, :tax_no,
                     :service_hotline, :rescue_hotline,
                     :conf, :warnings, :src)
                ON CONFLICT(order_no) DO UPDATE SET
                    customer_name=excluded.customer_name,
                    license_plate=excluded.license_plate,
                    total_amount=excluded.total_amount,
                    confidence_avg=excluded.confidence_avg,
                    parse_warnings=excluded.parse_warnings,
                    source_file=excluded.source_file
            """, {**d, "conf": conf, "warnings": warnings_str, "src": src})

            conn.execute("DELETE FROM service_items WHERE order_no=?", (order.order_no,))
            for item in service_items:
                conn.execute("""
                    INSERT INTO service_items
                        (order_no,seq,code,name,unit_price,labor_hours,unit,
                         discount,amount,technician,salesperson,package_balance)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """, (order.order_no, item["seq"], item["code"], item["name"],
                      item["unit_price"], item["labor_hours"], item["unit"],
                      item["discount"], item["amount"],
                      item["technician"], item["salesperson"], item["package_balance"]))

            conn.execute("DELETE FROM part_items WHERE order_no=?", (order.order_no,))
            for item in part_items:
                conn.execute("""
                    INSERT INTO part_items
                        (order_no,seq,code,name,unit_price,quantity,unit,
                         discount,amount,technician,salesperson,package_balance)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                """, (order.order_no, item["seq"], item["code"], item["name"],
                      item["unit_price"], item["quantity"], item["unit"],
                      item["discount"], item["amount"],
                      item["technician"], item["salesperson"], item["package_balance"]))

    def log_file(self, file_path: str, status: str,
                 orders_cnt: int = 0, warnings: list = None, error: str = ""):
        md5 = self._md5(file_path)
        with self._conn() as conn:
            conn.execute("""
                INSERT INTO process_log (file_path, file_md5, status, orders_cnt, warnings, error_msg)
                VALUES (?,?,?,?,?,?)
                ON CONFLICT(file_md5) DO UPDATE SET
                    status=excluded.status, orders_cnt=excluded.orders_cnt,
                    warnings=excluded.warnings, error_msg=excluded.error_msg,
                    processed_at=datetime('now','localtime')
            """, (file_path, md5, status, orders_cnt,
                  json.dumps(warnings or [], ensure_ascii=False), error))

    def run(self, extractor: RepairOrderOCR, file_path: str, dpi: int = 200):
        if self.is_processed(file_path):
            self.log_file(file_path, "skipped")
            return []
        try:
            orders = extractor.process_pdf(file_path, dpi=dpi)
            all_warnings = []
            for order in orders:
                self.save_order(order)
                all_warnings.extend(order._parse_warnings)
            self.log_file(file_path, "success",
                          orders_cnt=len(orders), warnings=all_warnings)
            logger.info("✓ 入库成功: %s → %d 条", Path(file_path).name, len(orders))
            return orders
        except Exception as e:
            logger.error("✗ 处理失败: %s — %s", Path(file_path).name, e)
            self.log_file(file_path, "failed", error=str(e))
            return []

    def run_batch(self, extractor: RepairOrderOCR, folder: str, dpi: int = 200):
        pdf_files = list(Path(folder).glob("**/*.pdf"))
        logger.info("发现 %d 个 PDF，开始批量处理", len(pdf_files))
        all_orders = []
        for pdf in pdf_files:
            orders = self.run(extractor, str(pdf), dpi=dpi)
            all_orders.extend(orders)
        return all_orders

    def export_excel(self, output_path: str):
        with self._conn() as conn:
            df_main = pd.read_sql("SELECT * FROM repair_orders", conn)
            df_svc  = pd.read_sql("SELECT * FROM service_items", conn)
            df_part = pd.read_sql("SELECT * FROM part_items", conn)
            df_log  = pd.read_sql("SELECT * FROM process_log", conn)
        with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
            df_main.to_excel(writer, sheet_name="维修单主表",   index=False)
            df_svc.to_excel(writer,  sheet_name="维修项目明细", index=False)
            df_part.to_excel(writer, sheet_name="配件明细",     index=False)
            df_log.to_excel(writer,  sheet_name="处理日志",     index=False)
        logger.info("Excel 已导出: %s（%d 条记录）", output_path, len(df_main))

    def export_json(self, output_path: str):
        with self._conn() as conn:
            rows = pd.read_sql("SELECT * FROM repair_orders", conn).to_dict(orient="records")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        logger.info("JSON 已导出: %s", output_path)

    def print_stats(self):
        with self._conn() as conn:
            total    = conn.execute("SELECT COUNT(*) FROM repair_orders").fetchone()[0]
            success  = conn.execute("SELECT COUNT(*) FROM process_log WHERE status='success'").fetchone()[0]
            failed   = conn.execute("SELECT COUNT(*) FROM process_log WHERE status='failed'").fetchone()[0]
            skipped  = conn.execute("SELECT COUNT(*) FROM process_log WHERE status='skipped'").fetchone()[0]
            avg_conf = conn.execute("SELECT AVG(confidence_avg) FROM repair_orders").fetchone()[0] or 0
        print("\n─── 处理统计 ──────────────────────────────────")
        print(f"  数据库记录总数  : {total}")
        print(f"  成功            : {success}")
        print(f"  失败            : {failed}")
        print(f"  跳过(已处理)    : {skipped}")
        print(f"  平均 OCR 置信度 : {avg_conf:.3f}")
        print("────────────────────────────────────────────────\n")


# ══════════════════════════════════════════════════════════════
#  CLI
# ══════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="维修单据 OCR 结构化提取 v3")
    parser.add_argument("--input",  "-i", help="PDF 文件路径 或 目录")
    parser.add_argument("--output", "-o", default="result.xlsx")
    parser.add_argument("--batch",  action="store_true")
    parser.add_argument("--dpi",    type=int, default=200)
    parser.add_argument("--db",     default=DB_PATH)
    parser.add_argument("--export-only", action="store_true",
                        help="不跑 OCR，直接从数据库导出")
    args = parser.parse_args()

    pipeline = OutputPipeline(db_path=args.db)

    if not args.export_only:
        if not args.input:
            parser.error("--input 必须提供")
        extractor = RepairOrderOCR()
        if args.batch:
            pipeline.run_batch(extractor, args.input, dpi=args.dpi)
        else:
            pipeline.run(extractor, args.input, dpi=args.dpi)

    if args.output.endswith(".json"):
        pipeline.export_json(args.output)
    else:
        pipeline.export_excel(args.output)

    pipeline.print_stats()


if __name__ == "__main__":
    main()
