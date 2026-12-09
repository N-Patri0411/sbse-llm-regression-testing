"""Set chart workbook fonts and keep cached chart values synchronized."""
from __future__ import annotations

from zipfile import ZIP_DEFLATED, ZipFile
from lxml import etree
import io
import os
import posixpath
import sys

path = sys.argv[1]
ns = {"c": "http://schemas.openxmlformats.org/drawingml/2006/chart"}
with ZipFile(path, "r") as source:
    files = {name: source.read(name) for name in source.namelist()}

for chart_path in [name for name in files if name.startswith("ppt/slides/charts/chart") and name.endswith(".xml")]:
    chart = etree.fromstring(files[chart_path])
    rel_path = posixpath.join(posixpath.dirname(chart_path), "_rels", posixpath.basename(chart_path) + ".rels")
    relationships = etree.fromstring(files[rel_path])
    workbook_rel = next(rel for rel in relationships if rel.get("Type", "").endswith("/package"))
    workbook_path = workbook_rel.get("Target").lstrip("/")
    workbook_files = {}
    with ZipFile(io.BytesIO(files[workbook_path])) as workbook_zip:
        workbook_files = {name: workbook_zip.read(name) for name in workbook_zip.namelist()}
    workbook_ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    worksheet_path = "xl/worksheets/sheet1.xml"
    worksheet = etree.fromstring(workbook_files[worksheet_path])
    cells = {cell.get("r"): cell for cell in worksheet.findall(".//x:sheetData/x:row/x:c", workbook_ns)}

    # The chart's values and its edit worksheet must describe the same data.
    for series in chart.findall(".//c:ser", ns):
        for role in ("cat", "val"):
            reference = series.find(f"./c:{role}/c:strRef", ns)
            if reference is None:
                reference = series.find(f"./c:{role}/c:numRef", ns)
            if reference is None:
                continue
            formula = reference.findtext("c:f", namespaces=ns)
            column = formula.split("!", 1)[1].replace("$", "").split(":", 1)[0].rstrip("0123456789")
            cache = reference.find("./c:numCache", ns)
            if cache is None:
                continue
            for point in cache.findall("c:pt", ns):
                row = int(point.get("idx")) + 2
                value = point.findtext("c:v", namespaces=ns)
                cell = cells.get(f"{column}{row}")
                if cell is not None:
                    cell.find("x:v", workbook_ns).text = value

    style_path = "xl/styles.xml"
    styles = etree.fromstring(workbook_files[style_path])
    fonts = styles.find("x:fonts", workbook_ns)
    for font in fonts.findall("x:font", workbook_ns):
        name = font.find("x:name", workbook_ns)
        if name is None:
            etree.SubElement(font, "{" + workbook_ns["x"] + "}name", val="Arial")
        else:
            name.set("val", "Arial")
    workbook_files[worksheet_path] = etree.tostring(worksheet, xml_declaration=True, encoding="UTF-8", standalone=True)
    workbook_files[style_path] = etree.tostring(styles, xml_declaration=True, encoding="UTF-8", standalone=True)
    output = io.BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as workbook_zip:
        for name, data in workbook_files.items():
            workbook_zip.writestr(name, data)
    files[workbook_path] = output.getvalue()

temporary = path + ".patched"
with ZipFile(temporary, "w", ZIP_DEFLATED) as destination:
    for name, data in files.items():
        destination.writestr(name, data)
os.replace(temporary, path)
