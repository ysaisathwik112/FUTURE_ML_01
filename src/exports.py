"""
Export utilities: bundle results into downloadable CSV, Excel, PDF,
and pickled model files.
"""

from __future__ import annotations

import io
import pickle
from datetime import datetime

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import (
    Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

from src.logger import get_logger

logger = get_logger(__name__)


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def df_to_excel_bytes(sheets: dict[str, pd.DataFrame]) -> bytes:
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        for sheet_name, sheet_df in sheets.items():
            safe_name = sheet_name[:31]
            sheet_df.to_excel(writer, sheet_name=safe_name, index=False)
    return buffer.getvalue()


def model_to_pickle_bytes(model) -> bytes:
    return pickle.dumps(model)


def build_evaluation_pdf(
    model_name: str,
    metrics: dict[str, float],
    insights_headline: dict[str, str],
    recommendations: list[str],
) -> bytes:
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=48, bottomMargin=48)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("Sales & Demand Forecasting — Evaluation Report", styles["Title"]))
    story.append(Paragraph(datetime.now().strftime("Generated on %B %d, %Y"), styles["Normal"]))
    story.append(Spacer(1, 16))

    story.append(Paragraph(f"Best Model: {model_name}", styles["Heading2"]))
    metric_rows = [["Metric", "Value"]] + [
        [k, f"{v:.4f}" if isinstance(v, float) else str(v)] for k, v in metrics.items()
    ]
    metric_table = Table(metric_rows, hAlign="LEFT", colWidths=[200, 150])
    metric_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E5EAA")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(metric_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("Executive Summary", styles["Heading2"]))
    headline_rows = [["Metric", "Value"]] + [[k, v] for k, v in insights_headline.items()]
    headline_table = Table(headline_rows, hAlign="LEFT", colWidths=[200, 200])
    headline_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E8743B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(headline_table)
    story.append(Spacer(1, 20))

    story.append(Paragraph("Recommendations", styles["Heading2"]))
    for rec in recommendations:
        story.append(Paragraph(f"• {rec}", styles["Normal"]))
        story.append(Spacer(1, 4))

    doc.build(story)
    return buffer.getvalue()
