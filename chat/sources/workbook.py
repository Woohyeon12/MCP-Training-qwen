"""Local Excel renderer. Text is literal. Only verified source addresses enter formulas."""

import io
import json
import math
import re
import sys
from urllib.parse import urlsplit

import xlsxwriter
from xlsxwriter.utility import xl_rowcol_to_cell


def sheet_name(index, table):
    label = re.sub(r"[^\w가-힣 ·-]", "", table["title"].split(" · ")[0]).strip()
    return f"{index + 1:02d} {label[:24] or '원자료'}"


def point_formula(tables, chart, series, point, value):
    """Only link a point whose source address and original value both agree."""
    refs = chart.get("refs") or []
    if series >= len(refs) or point >= len(refs[series]):
        return None
    ref = refs[series][point]
    if not ref or not isinstance(value, (int, float)):
        return None
    table, row, col = ref
    if tables[table]["rows"][row][col] != value:
        raise ValueError("Chart value does not match its data row")
    cell = xl_rowcol_to_cell(row + 1, col, True, True)
    addr = f"'{sheet_name(table, tables[table])}'!{cell}"
    factor = chart["display"]["factor"]
    scaled = f"{addr}/{factor}" if factor != 1 else addr
    return f'=IF(ISNUMBER({addr}),{scaled},"")'


def series_values(sheet, tables, chart, first, column, series, fmt):
    factor = chart["display"]["factor"]
    for index, value in enumerate(series["values"]):
        if value is None:
            continue
        row = first + index + 1
        formula = point_formula(tables, chart, column - 1, index, value)
        displayed = value / factor
        if formula:
            sheet.write_formula(row, column, formula, fmt, displayed)
        else:
            # Full search totals come from MCP metadata, not the visible list length.
            sheet.write_number(row, column, displayed, fmt)


def summary_table(sheet, info, start, header, label, fmt, percent):
    comparison = info["comparison"]
    end = comparison["end"]
    scale = info["charts"][0]["display"]["factor"]
    as_rate = comparison["unit"] != "%"
    sheet.write_row(start, 0, comparison["columns"], header)
    sheet.set_row(start, 25)
    for col, item in enumerate(comparison["points"], 1):
        row = start + col
        sheet.set_row(row, 24)
        sheet.write_string(row, 0, item["name"], label)

        def period(column, point, value):
            source = "'그래프 수치'!" + xl_rowcol_to_cell(point + 1, col, True, True)
            if value is not None:
                sheet.write_formula(
                    row, column, f'=IF(ISNUMBER({source}),{source},"")', fmt, value / scale
                )
            else:
                sheet.write_string(row, column, "—", label)

        period(1, end - 1, item["prev"])
        period(2, end, item["last"])
        if item["current"] is not None:
            period(5 if as_rate else 4, end + 1, item["current"])
        left, right = xl_rowcol_to_cell(row, 1), xl_rowcol_to_cell(row, 2)
        delta = xl_rowcol_to_cell(row, 3)
        diff = item["diff"]
        sheet.write_formula(
            row,
            3,
            f'=IF(COUNT({left}:{right})=2,{right}-{left},"")',
            fmt,
            diff / scale if diff is not None else "",
        )
        if as_rate:
            rate = item["rate"]
            sheet.write_formula(
                row,
                4,
                f'=IF(AND(COUNT({left}:{right})=2,{left}>0),{delta}/{left},"")',
                percent,
                rate if rate is not None else "",
            )
    return start + len(comparison["points"]) + 1


def workbook(payload):
    out = io.BytesIO()
    book = xlsxwriter.Workbook(
        out, {"in_memory": True, "strings_to_formulas": False, "strings_to_urls": False}
    )
    info = payload["report"]
    tables = payload["tables"]
    ink, green, orange = "#163548", "#08776F", "#B45A26"

    def style(**kw):
        return book.add_format(
            dict(font_name="맑은 고딕", font_size=10, font_color=ink, valign="vcenter") | kw
        )

    head = style(bold=True, bg_color=ink, font_color="white", text_wrap=True)
    title = style(font_size=17, bold=True, bg_color=ink, font_color="white", indent=1, text_wrap=True)
    subtitle = style(font_color=green, bold=True, bg_color="#E5F3EE", indent=1, text_wrap=True)
    lead = style(font_size=12, bold=True, text_wrap=True, indent=1, bg_color="#F1F6F8")
    body = style(text_wrap=True, indent=1, bottom=1, bottom_color="#E4EBEE")
    small = style(text_wrap=True, font_size=9, font_color="#526D78", indent=1)
    warn = style(text_wrap=True, font_color=orange, indent=1, bg_color="#FFF2E8")
    link = style(text_wrap=True, underline=True, font_color=green)
    num = style(num_format="#,##0.######;[Red]-#,##0.######;0", align="right")
    integer = style(num_format="#,##0;[Red]-#,##0;0")
    decimal = style(num_format="#,##0.00;[Red]-#,##0.00;0.00", align="right")
    percent = style(num_format="+0.00%;[Red]-0.00%;0.00%", align="right")
    marked = style(bg_color="#E2F3E9", font_color=green, bold=True)

    def page(name):
        ws = book.add_worksheet(name)
        ws.hide_gridlines(2)
        ws.set_landscape()
        ws.fit_to_pages(1, 0)
        ws.set_margins(0.32, 0.32, 0.45, 0.45)
        ws.set_footer("&LMCP TEST  |  PC 로컬 자료&R&P / &N")
        ws.set_tab_color(green if name in ("핵심 분석", "기간 비교", "그래프", "출처") else "#B9C9D1")
        return ws

    main = page("핵심 분석")
    main.set_column(0, 0, 23)
    main.set_column(1, 6, 18)
    main.merge_range(0, 0, 0, 6, info["title"], title)
    main.set_row(0, 64 if len(info["title"]) > 38 else 44)
    main.merge_range(
        1, 0, 1, 6, info["scope"] + "    |    " + str(info.get("model") or "MCP TEST"), subtitle
    )
    main.set_row(1, 26)
    main.freeze_panes(2, 0)

    def section(i, label, text, fmt=body):
        if not text:
            return i
        main.write(i, 0, label, subtitle)
        main.merge_range(i, 1, i, 6, str(text)[:32000], fmt)
        lines = sum(max(1, math.ceil(len(line) / 48)) for line in str(text).splitlines())
        main.set_row(i, min(395, 15 + 20 * lines))
        return i + 1

    pos = section(2, "조회 시점 요약", info["answer"], lead)
    pos = section(pos, "확인 범위", info.get("warning"), warn)
    comparison = info.get("comparison")
    if comparison:
        chart = info["charts"][0]
        precise = chart["display"]["factor"] > 1 or any(
            isinstance(v, float) and not v.is_integer() for s in chart["series"] for v in s["values"]
        )
        pos = summary_table(main, info, pos + 1, head, body, decimal if precise else integer, percent)
    pos = section(pos, "집계 기준", info.get("basis"), small)
    single_plot = len(info["charts"]) == 1
    chart_start = pos
    if single_plot:
        for r in range(pos, pos + 16):
            main.set_row(r, 16)
        pos += 16
    for k, v in info["metrics"] + info["findings"]:
        pos = section(pos, k, v)
    for t in info["texts"]:
        for n, part in enumerate(t["value"].split("\n\n")):
            pos = section(pos, t["title"] if n == 0 else "근거 " + str(n + 1), part)
    pos = section(pos, "조회 질문", info["question"], small)
    if info["charts"]:
        section(
            pos,
            "수치 확인",
            "그래프 수치 시트에서 연결된 셀을 확인할 수 있습니다. 요약 문장은 조회 시점 기준입니다.",
            small,
        )
    main.print_area(0, 0, pos, 6)

    def table(name, b):
        sheet = page(name)
        cols, rows = b["columns"], b["rows"]
        keys = b.get("keys") or [""] * len(cols)
        sheet.freeze_panes(1, 1)
        sheet.set_row(0, 32)
        for j, col in enumerate(cols):
            width = max(
                [len(str(col)) * 2 + 4, 15]
                + [len(str(r[j])) * 1.7 for r in rows[:50] if r[j] is not None]
            )
            sheet.set_column(j, j, 17 if keys[j] in ("url", "reference") else min(width, 58))
            sheet.write_string(0, j, str(col), head)
        for i, row in enumerate(rows, 1):
            for j, v in enumerate(row):
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    sheet.write_number(
                        i,
                        j,
                        v,
                        None
                        if cols[j] == "연도" or keys[j].endswith("year")
                        else integer
                        if int(v) == v
                        else num,
                    )
                elif (
                    keys[j] in ("url", "reference")
                    and isinstance(v, str)
                    and re.match(r"^https?://[^/@\\\s]+(?:/|$)", v)
                    and len(v) < 2000
                ):
                    sheet.write_url(i, j, v, link, "원문 보기")
                elif v is not None:
                    sheet.write_string(i, j, str(v)[:32767], body)
            widest = max(
                (len(str(x)) for k, x in zip(keys, row) if k not in ("url", "reference")), default=0
            )
            sheet.set_row(i, min(180, 23 + 18 * (widest // 30)))
        sheet.autofilter(0, 0, len(rows), len(cols) - 1)
        sheet.repeat_rows(0)
        return sheet

    if info.get("table"):
        summary = table("기간 비교", info["table"])
        if info["table"]["columns"][-1] == "판정":
            summary.conditional_format(
                1,
                0,
                len(info["table"]["rows"]),
                4,
                {"type": "formula", "criteria": '=$E2="선정"', "format": marked},
            )
    if info["charts"]:
        plots = main if single_plot else page("그래프")
        values = page("그래프 수치")
        if plots is not main:
            plots.set_column(0, 10, 12)
        values.set_column(0, 0, 32)
        values.set_column(1, 10, 22)
        values.freeze_panes(1, 1)
        first = 0
        for n, c in enumerate(info["charts"]):
            is_line = c.get("type") == "line"
            chart = book.add_chart({"type": "line" if is_line else "column"})
            display = c["display"]
            chart.set_size({"width": 816, "height": 320 if single_plot else 368})
            unit = display["unit"]
            caption = c["title"] + (f" ({unit})" if unit else "")
            chart.set_title({"name": caption, "name_font": {"size": 12, "color": ink}})
            labels, series = c["labels"][:], c["series"]
            if c.get("partial"):
                labels[-1] += " 누계"
            chart.set_legend(
                {"none": True}
                if len(series) == 1 and c.get("threshold") is None
                else {"position": "bottom"}
            )
            decimals = display["factor"] > 1 or any(
                isinstance(v, float) and not v.is_integer() for s in series for v in s["values"]
            )
            form = "#,##0.00" if decimals else "#,##0"
            axis = {
                "major_gridlines": {"visible": True, "line": {"color": "#E2EBEE"}},
                "num_format": form,
            }
            chart.set_y_axis(axis)
            chart.set_chartarea({"border": {"none": True}})
            chart.show_blanks_as("gap")
            values.set_row(first, 30)
            values.write_string(first, 0, caption, head)
            values.write_column(first + 1, 0, labels)
            for j, s in enumerate(series, 1):
                color = [
                    green,
                    "#41639C",
                    orange,
                    "#745C96",
                    "#896832",
                    "#4C93AF",
                    "#93427C",
                    "#44794B",
                ][(j - 1) % 8]
                values.write_string(first, j, s["name"], head)
                series_values(values, tables, c, first, j, s, decimal if decimals else integer)
                opts = {
                    "name": ["그래프 수치", first, j],
                    "categories": ["그래프 수치", first + 1, 0, first + len(labels), 0],
                    "values": ["그래프 수치", first + 1, j, first + len(labels), j],
                }
                if is_line:
                    marker = "diamond" if j % 2 == 0 else "circle"
                    opts.update(
                        line={
                            "color": color,
                            "width": 2.25,
                            "dash_type": "dash" if j % 2 == 0 else "solid",
                        },
                        marker={
                            "type": marker if len(labels) < 20 else "none",
                            "size": 5,
                            "fill": {"color": color},
                            "border": {"color": color},
                        },
                    )
                else:
                    opts["fill"] = {"color": color}
                    opts["points"] = [
                        {"fill": {"color": orange}} if x in c.get("highlight", []) else None
                        for x in labels
                    ]
                if len(labels) <= 7 and len(series) <= 2:
                    opts["data_labels"] = {
                        "value": True,
                        "num_format": form,
                        "position": "above" if is_line else "outside_end",
                    }
                chart.add_series(opts)
            if c.get("threshold") is not None and not is_line:
                line = book.add_chart({"type": "line"})
                col = len(series) + 1
                values.write(first, col, "기준선", head)
                values.write_column(first + 1, col, [c["threshold"] / display["factor"]] * len(labels))
                line.add_series(
                    {
                        "name": ["그래프 수치", first, col],
                        "values": ["그래프 수치", first + 1, col, first + len(labels), col],
                        "categories": ["그래프 수치", first + 1, 0, first + len(labels), 0],
                        "line": {"color": orange, "dash_type": "dash"},
                    }
                )
                chart.combine(line)
            plots.insert_chart(chart_start if single_plot else n * 20, 0, chart)
            first += len(labels) + 3
    if info.get("calls"):
        table(
            "조회 조건",
            dict(columns=["단계", "조회 도구", "적용 조건", "일치 수", "자료 기준"], rows=info["calls"]),
        )
    if info.get("notes"):
        table(
            "계산 기준",
            dict(columns=["번호", "계산 기준과 분석 범위"], rows=list(enumerate(info["notes"], 1))),
        )
    if info["sources"]:
        ws = table(
            "출처",
            dict(
                columns=["번호", "자료명", "매체·기간 또는 ID", "근거 발췌"],
                rows=[
                    [d.get("ref", i), d["title"], d["by"], d["excerpt"]]
                    for i, d in enumerate(info["sources"], 1)
                ],
            ),
        )
        for i, d in enumerate(info["sources"], 1):
            u = urlsplit(d["url"])
            if u.scheme in ("https", "http") and u.hostname and not u.username and len(d["url"]) < 2000:
                ws.write_url(i, 1, d["url"], link, d["title"])
    for i, t in enumerate(tables):
        if (
            info["sources"]
            and t.get("citations")
            and (t.get("keys") or []) == ["title", "date", "media", "excerpt", "url"]
        ):
            continue  # Source citations already have a dedicated, linked sheet.
        table(sheet_name(i, t), t)
    book.close()
    return out.getvalue()


if __name__ == "__main__":
    sys.stdout.buffer.write(workbook(json.load(sys.stdin)))
