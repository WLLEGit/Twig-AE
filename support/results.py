
import csv
import json
from pathlib import Path
from server import memory_failure, sha256


def read_results(roots, experiment, allow_missing=False):
    rows = {}
    for root in map(Path, roots):
        plan = root / "experiment.json"
        if plan.exists():
            record = json.loads(plan.read_text())
            if (
                record["experiment"] != experiment
                or record["status"] != "completed"
                and not allow_missing
            ):
                raise ValueError("Wrong or incomplete experiment: " + str(root))
            files = [
                (root / row["result"], row.get("sha256"), row.get("failure_kind"))
                for row in record["cases"]
            ]
        else:
            files = [(path, None, None) for path in sorted(root.glob("*/results.json"))]
        for path, expected, failure in files:
            if expected and sha256(path) != expected:
                raise ValueError("Recorded result changed: " + str(path))
            result = json.loads(path.read_text())
            summary = result.get("summary", {})
            if result["status"] == "completed" and "successful_requests" in summary:
                if (
                    summary.get("errors")
                    or summary["successful_requests"] != summary["requests"]
                ):
                    raise ValueError("Incomplete online requests: " + str(path))
            platform = result["configuration"]["platform"]
            key = (platform, path.parent.name)
            if key in rows:
                raise ValueError("Duplicate result: " + str(key))
            failure = failure or (
                memory_failure(path.parent / "server.log")
                if result["status"] == "failed"
                else None
            )
            if (
                result["status"] not in ("completed", "profiled")
                and not failure
                and not allow_missing
            ):
                raise ValueError("Unexpected failed/incomplete result: " + str(path))
            rows[key] = dict(
                path=str(path), result=result, failure_kind=failure, sha256=sha256(path)
            )
    if not rows:
        raise ValueError("No measured results supplied")
    return rows


def metric(rows, platform, label, field, allow_missing=False):
    row = rows.get((platform, label))
    if row and row["result"]["status"] == "completed":
        value = row["result"]["summary"]
        for key in field.split("."):
            value = value[key]
        return value
    if row and row["failure_kind"] in ("cuda_oom", "static_memory_budget_failure"):
        return 0
    if allow_missing and (
        row is None or row["result"]["status"] in ("starting", "interrupted")
    ):
        return 0
    raise ValueError(
        "Missing completed measurement: " + platform + "/" + label + "/" + field
    )


def write_table(out, name, rows):
    if not rows:
        raise ValueError("No measured rows for " + name)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (out / (name + ".csv")).open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (out / (name + ".json")).write_text(json.dumps(rows, indent=2))
    visible = [key for key in fields if not key.endswith("sha256")]

    def escape(value):
        text = (
            f"{value:.6g}"
            if isinstance(value, float)
            else ""
            if value is None
            else str(value)
        )
        return "".join(("\\" + c) if c in "_%&#${}" else c for c in text)

    lines = [
        "\\begin{tabular}{" + "l" * len(visible) + "}",
        "\\hline",
        " & ".join(map(escape, visible)) + r" \\",
        "\\hline",
    ]
    lines += [
        " & ".join(escape(row.get(key)) for key in visible) + r" \\" for row in rows
    ]
    (out / (name + ".tex")).write_text(
        "\n".join(lines + ["\\hline", "\\end{tabular}", ""])
    )


def pooled_acceptance(rows, dataset_for):
    table = []
    for (platform, label), evidence in sorted(rows.items()):
        result = evidence["result"]
        config = result["configuration"]
        if config["method"] == "ar":
            continue
        item = dict(
            platform=platform,
            model=Path(config["model"]).name,
            batch=config["batch"],
            method=config["method"],
            status=result["status"],
        )
        root = Path(evidence["path"]).parent
        provenance = root / "input-provenance.json"
        if provenance.exists():
            item["input_sha256"] = json.loads(provenance.read_text()).get(
                "prompt_sha256"
            )
        if result["status"] != "completed":
            if not evidence["failure_kind"]:
                raise ValueError("Incomplete MAT result: " + label)
            item.update(
                dataset=label,
                pooled_mat=None,
                requests=0,
                completion_tokens=0,
                verify_rounds=0,
            )
        else:
            data = json.loads((root / "measured-requests.json").read_text())
            if not data or any(
                row.get("error") or row.get("spec_verify_ct", 0) <= 0 for row in data
            ):
                raise ValueError("Missing acceptance counts: " + label)
            tokens = sum(row["completion_tokens"] for row in data)
            rounds = sum(row["spec_verify_ct"] for row in data)
            item.update(
                dataset=dataset_for(label),
                requests=len(data),
                completion_tokens=tokens,
                verify_rounds=rounds,
                pooled_mat=tokens / rounds,
            )
        table.append(item)
    return table


def scientific(value):
    import math

    if value == 0:
        return "0"
    exponent = math.floor(math.log10(abs(value)))
    return f"{value / 10**exponent:.2f} × 10<super>{exponent}</super>"


def average_mat(rows, field):
    import statistics

    groups = {}
    for row in rows:
        key = (row["platform"], row["model"], row["batch"])
        values = groups.setdefault(row[field], {}).setdefault(key, {})
        if row["method"] in values:
            raise ValueError("Duplicate MAT configuration")
        values[row["method"]] = row
    result = []
    methods = ("tree", "adaserve", "twig")
    for group, configurations in sorted(groups.items()):
        common = [
            key for key, values in configurations.items()
            if all(method in values and values[method]["status"] == "completed"
                   for method in methods)
        ]
        if not common:
            raise ValueError("No common completed MAT configurations: " + group)
        row = {field: group, "configurations": sorted(common)}
        for method in methods:
            row[method] = statistics.mean(
                configurations[key][method]["pooled_mat"] for key in common
            )
        result.append(row)
    return result


def table_preview(path, headers, rows, groups=(), font_size=8, padding=3, table_width=None, caption=None):
    import re
    import matplotlib
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph, Spacer

    fonts = Path(matplotlib.get_data_path()) / "fonts/ttf"
    for suffix, filename in [
        ("", "STIXGeneral.ttf"), ("-Bold", "STIXGeneralBol.ttf"),
        ("-Italic", "STIXGeneralItalic.ttf"),
        ("-BoldItalic", "STIXGeneralBolIta.ttf"),
    ]:
        name = "PaperTimes" + suffix
        if name not in pdfmetrics.getRegisteredFontNames():
            pdfmetrics.registerFont(TTFont(name, str(fonts / filename)))
    pdfmetrics.registerFontFamily("PaperTimes", normal="PaperTimes",
                                 bold="PaperTimes-Bold", italic="PaperTimes-Italic",
                                 boldItalic="PaperTimes-BoldItalic")
    size = font_size
    styles = {align: ParagraphStyle("paper" + str(align), fontName="PaperTimes",
                                   fontSize=size, leading=size * 1.15, alignment=align)
              for align in [0, 1, 2]}

    def formatted(value):
        return (f"{value:.3g}" if isinstance(value, float)
                else "" if value is None else str(value))

    data = [list(headers)] + [[formatted(value) for value in row] for row in rows]
    spans = []
    if groups:
        first = [""] * len(headers)
        for label, start, end in groups:
            first[start] = label
            spans.append((start, end))
        data.insert(0, first)
    header_count = 2 if groups else 1
    widths = []
    for column in range(len(headers)):
        texts = [re.sub("<[^>]+>", "", text)
                 for row in data[1 if groups else 0:] for text in [str(row[column])]]
        width = max(pdfmetrics.stringWidth(line, "PaperTimes", size)
                    for text in texts for line in text.split("\n"))
        widths.append(width + 2 * padding + 2)
    if table_width and table_width > sum(widths):
        extra = (table_width - sum(widths)) / len(widths)
        widths = [width + extra for width in widths]
    paragraphs = []
    for index, row in enumerate(data):
        paragraphs.append([
            Paragraph(str(value).replace("\n", "<br/>"),
                      styles[0 if column == 0 else 1 if index < header_count else 2])
            for column, value in enumerate(row)
        ])
    commands = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), .8, colors.black),
        ("LINEBELOW", (0, header_count - 1), (-1, header_count - 1), .45, colors.black),
        ("LINEBELOW", (0, -1), (-1, -1), .8, colors.black),
        ("LEFTPADDING", (0, 0), (-1, -1), padding),
        ("RIGHTPADDING", (0, 0), (-1, -1), padding),
        ("TOPPADDING", (0, 0), (-1, -1), 1.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 1.5),
    ]
    for start, end in spans:
        if end > start:
            commands.append(("SPAN", (start, 0), (end, 0)))
    class PaperTable(Table):
        def draw(self):
            super().draw()
            self.canv.setStrokeColor(colors.black)
            self.canv.setLineWidth(.3)
            for start, end in spans:
                if end > start:
                    self.canv.line(self._colpositions[start] + 3, self._rowpositions[1],
                                   self._colpositions[end + 1] - 3, self._rowpositions[1])

    table = PaperTable(paragraphs, colWidths=widths, repeatRows=header_count)
    table.setStyle(TableStyle(commands))
    width, height = table.wrap(0, 0)
    elements = [table]
    if caption:
        title = Paragraph(caption[0] + "<br/>" + caption[1].upper(),
                          ParagraphStyle("caption", fontName="PaperTimes", fontSize=8,
                                         leading=9.5, alignment=1))
        _, title_height = title.wrap(width, 1000)
        height += title_height + 4
        elements = [title, Spacer(1, 4), table]
    document = SimpleDocTemplate(str(path), pagesize=(width + 36, height + 36),
                                 leftMargin=6, rightMargin=6, topMargin=6, bottomMargin=6)
    document.build(elements)


def read_report(rows, platform, label, filename=None):
    row = rows[(platform, label)]
    if row["result"]["status"] not in ("completed", "profiled"):
        raise ValueError("Incomplete measured report: " + label)
    path = Path(row["path"]).parent / (filename or row["result"]["summary"]["report"])
    report = json.loads(path.read_text())
    row.setdefault("reports", []).append(dict(path=str(path), sha256=sha256(path)))
    return report
