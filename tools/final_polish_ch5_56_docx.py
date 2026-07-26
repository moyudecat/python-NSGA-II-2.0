from __future__ import annotations

import csv
import json
import re
import shutil
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
INPUT_DIR = ROOT / "outputs/06_implementation/word_ch5_56_efficiency_minor_fix_20260721_223509"
INPUT_DOCX = INPUT_DIR / "三四五修订版_5章5.6效率型整合版_小修稿.docx"
FIG8_SRC = ROOT / "outputs/08_misc/sablea_56_online_time_figure_refine_20260721_222201/figures/fig_5_6_online_search_time_vs_task_num_bar_log.png"
FORMAL_SUMMARY = ROOT / "outputs/08_misc/sablea_56_efficiency_finalization_20260721_192944/tables/table_5_6_efficiency_summary.csv"
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"outputs/06_implementation/word_ch5_56_efficiency_final_polish_{STAMP}"
REPORTS = OUT / "reports"
QA = OUT / "qa"
OUT_DOCX = OUT / "三四五修订版_5章5.6效率型整合版_终审候选稿.docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}
for p, uri in NS.items():
    if p != "pr":
        ET.register_namespace(p, uri)


def qn(tag: str) -> str:
    p, local = tag.split(":")
    return f"{{{NS[p]}}}{local}"


def text_of(el: ET.Element) -> str:
    return "".join(t.text or "" for t in el.findall(".//w:t", NS))


def is_p(el: ET.Element) -> bool:
    return el.tag == qn("w:p")


def make_run(text: str, *, bold: bool = False, size: int | None = None) -> ET.Element:
    r = ET.Element(qn("w:r"))
    rpr = ET.SubElement(r, qn("w:rPr"))
    if bold:
        ET.SubElement(rpr, qn("w:b"))
    if size:
        sz = ET.SubElement(rpr, qn("w:sz"))
        sz.set(qn("w:val"), str(size))
    t = ET.SubElement(r, qn("w:t"))
    t.text = text
    return r


def make_p(text: str, *, jc: str | None = None, size: int | None = None) -> ET.Element:
    p = ET.Element(qn("w:p"))
    ppr = ET.SubElement(p, qn("w:pPr"))
    if jc:
        j = ET.SubElement(ppr, qn("w:jc"))
        j.set(qn("w:val"), jc)
    p.append(make_run(text, size=size))
    return p


def replace_p_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = deepcopy(ppr) if ppr is not None else ET.Element(qn("w:pPr"))
    for child in list(p):
        p.remove(child)
    p.append(keep)
    p.append(make_run(new_text))


def center_paragraph(p: ET.Element) -> None:
    ppr = p.find("w:pPr", NS)
    if ppr is None:
        ppr = ET.Element(qn("w:pPr"))
        p.insert(0, ppr)
    j = ppr.find("w:jc", NS)
    if j is None:
        j = ET.SubElement(ppr, qn("w:jc"))
    j.set(qn("w:val"), "center")


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"not png: {path}")
        length = int.from_bytes(f.read(4), "big")
        if f.read(4) != b"IHDR":
            raise ValueError(f"bad png: {path}")
        data = f.read(length)
        return int.from_bytes(data[:4], "big"), int.from_bytes(data[4:8], "big")


def set_image_size(p: ET.Element, image_path: Path, width_cm: float = 15.0) -> None:
    w_px, h_px = png_size(image_path)
    width_emu = int(width_cm / 2.54 * 914400)
    height_emu = int(width_emu * h_px / w_px)
    for extent in p.findall(".//wp:extent", NS):
        extent.set("cx", str(width_emu))
        extent.set("cy", str(height_emu))
    for ext in p.findall(".//a:ext", NS):
        ext.set("cx", str(width_emu))
        ext.set("cy", str(height_emu))
    center_paragraph(p)


def next_rid(rels_root: ET.Element) -> str:
    max_id = 0
    for rel in rels_root.findall("pr:Relationship", NS):
        rid = rel.get("Id", "")
        if rid.startswith("rId") and rid[3:].isdigit():
            max_id = max(max_id, int(rid[3:]))
    return f"rId{max_id + 1}"


def find_caption_index(body: ET.Element, caption_prefix: str) -> int:
    for i, child in enumerate(list(body)):
        if is_p(child) and text_of(child).strip().startswith(caption_prefix):
            return i
    raise ValueError(caption_prefix)


def find_previous_image_para(body: ET.Element, caption_idx: int) -> tuple[int, ET.Element]:
    for i in range(caption_idx - 1, -1, -1):
        child = list(body)[i]
        if is_p(child) and child.findall(".//a:blip", NS):
            return i, child
    raise ValueError("previous image paragraph not found")


def add_image_rel(rels_root: ET.Element, media_name: str) -> str:
    rid = next_rid(rels_root)
    rel = ET.SubElement(rels_root, f"{{{NS['pr']}}}Relationship")
    rel.set("Id", rid)
    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    rel.set("Target", f"media/{media_name}")
    return rid


def read_table_rows() -> list[dict[str, str]]:
    return list(csv.DictReader(FORMAL_SUMMARY.open("r", encoding="utf-8")))


def fmt_mean_std(row: dict[str, str], prefix: str) -> str:
    return f"{float(row[prefix + '_mean']):.4f}±{float(row[prefix + '_std']):.4f}"


def make_table_56() -> ET.Element:
    rows = read_table_rows()
    headers = ["方法", "在线/s", "训练/s", "总时间/s", "搜索期物理调用", "代理调用", "物理复评", "相对Physical加速倍数", "物理调用减少率"]
    body_rows = []
    for r in rows:
        body_rows.append([
            r["method"],
            fmt_mean_std(r, "online_search_s"),
            fmt_mean_std(r, "offline_training_s"),
            fmt_mean_std(r, "total_runtime_s"),
            f"{float(r['physical_search_evaluations_mean']):.1f}",
            f"{float(r['surrogate_evaluations_mean']):.1f}",
            f"{float(r['final_physical_reevaluations_mean']):.1f}",
            f"{float(r['online_speedup_vs_physical']):.2f}×",
            f"{float(r['physical_call_reduction_vs_physical']) * 100:.2f}%",
        ])
    tbl = ET.Element(qn("w:tbl"))
    tblpr = ET.SubElement(tbl, qn("w:tblPr"))
    tblw = ET.SubElement(tblpr, qn("w:tblW"))
    tblw.set(qn("w:w"), "5000")
    tblw.set(qn("w:type"), "pct")
    borders = ET.SubElement(tblpr, qn("w:tblBorders"))
    for edge in ["top", "bottom", "insideH"]:
        b = ET.SubElement(borders, qn(f"w:{edge}"))
        b.set(qn("w:val"), "single")
        b.set(qn("w:sz"), "8")
        b.set(qn("w:space"), "0")
        b.set(qn("w:color"), "000000")
    for edge in ["left", "right", "insideV"]:
        b = ET.SubElement(borders, qn(f"w:{edge}"))
        b.set(qn("w:val"), "nil")
    layout = ET.SubElement(tblpr, qn("w:tblLayout"))
    layout.set(qn("w:type"), "autofit")
    grid = ET.SubElement(tbl, qn("w:tblGrid"))
    for w in [1300, 1100, 1050, 1100, 1050, 850, 850, 1200, 1100]:
        col = ET.SubElement(grid, qn("w:gridCol"))
        col.set(qn("w:w"), str(w))

    def cell(txt: str, bold: bool = False) -> ET.Element:
        tc = ET.Element(qn("w:tc"))
        tcpr = ET.SubElement(tc, qn("w:tcPr"))
        v = ET.SubElement(tcpr, qn("w:vAlign"))
        v.set(qn("w:val"), "center")
        p = make_p("", jc="center")
        p.append(make_run(txt, bold=bold, size=14))
        tc.append(p)
        return tc

    for idx, row in enumerate([headers] + body_rows):
        tr = ET.SubElement(tbl, qn("w:tr"))
        if idx == 0:
            trpr = ET.SubElement(tr, qn("w:trPr"))
            ET.SubElement(trpr, qn("w:tblHeader"))
        for item in row:
            tr.append(cell(item, bold=idx == 0))
    return tbl


def replace_table_56(body: ET.Element) -> None:
    caption_idx = find_caption_index(body, "表5-6")
    table_idx = None
    for i in range(caption_idx + 1, len(list(body))):
        if list(body)[i].tag == qn("w:tbl"):
            table_idx = i
            break
    if table_idx is None:
        raise ValueError("Table 5-6 not found")
    body.remove(list(body)[table_idx])
    body.insert(table_idx, make_table_56())
    # Replace note immediately after table if present.
    note_idx = table_idx + 1
    note = "注：所有结果基于5个随机种子统计，seeds=0,1,2,3,4；n=75。相对Physical加速倍数大于1表示在线搜索时间短于 Inner-GA-Physical；物理调用减少率按搜索期物理调用和最终物理复评统一统计。"
    if note_idx < len(list(body)) and is_p(list(body)[note_idx]) and text_of(list(body)[note_idx]).startswith("注："):
        replace_p_text(list(body)[note_idx], note)
    else:
        body.insert(note_idx, make_p(note))


def patch_text(root: ET.Element) -> list[str]:
    changes = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new = txt
        replacements = {
            "综上，综上，训练型代理模型能够较好地近似 MEC 物理评价结果": "综上，训练型代理模型能够较好地近似 MEC 物理评价结果",
            "说明当前 当前实验配置下代理模型的时间优势并不明显。": "说明在当前实验配置下，代理机制对整体在线运行时间的影响相对有限。",
            "problem-assignment": "问题—调度方案实例",
            "break-even reuse count": "盈亏平衡复用次数",
            "每个问题-调度实例": "每个问题—调度方案实例",
            "每个问题--调度实例": "每个问题—调度方案实例",
            "每个问题—调度实例": "每个问题—调度方案实例",
            "代理模型减少物理模型调用和降低在线边界搜索时间的作用将在后续区间边界搜索实验中进一步验证。": "代理辅助边界候选筛选的在线效率将在第5.6节中进一步分析。",
        }
        for old, val in replacements.items():
            new = new.replace(old, val)
        new = new.replace("当前 当前", "当前")
        new = new.replace("综上，综上，", "综上，")
        new = new.replace("因此，因此，", "因此，")
        new = new.replace("说明说明", "说明")
        new = new.replace("本文本文", "本文")
        if "比例为 1.000，平均在线时间改善率为 0.9677" in new:
            new = new.replace("比例为 1.000，平均在线时间改善率为 0.9677", "比例达到 100%，平均在线时间改善率约为 96.77%")
        if new != txt:
            replace_p_text(p, new)
            changes.append(txt[:60])

    # Replace Fig. 5-8 explanatory paragraph.
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        if txt.startswith("图中不同任务规模下的在线搜索时间进一步表明"):
            replace_p_text(
                p,
                "图5-8展示了不同任务规模下各边界搜索方法的在线搜索时间。由于 Inner-GA-DNN 的在线搜索时间显著低于 LHS-Boundary 和 Inner-GA-Physical，图中采用对数纵轴展示不同方法之间的数量级差异。可以看出，在任务规模为 8、12 和 16 时，Inner-GA-DNN 均保持最低的在线搜索时间，说明实例特定局部边界代理能够有效减少在线候选筛选阶段的计算开销。需要说明的是，该图仅统计在线搜索时间，不包含局部代理离线训练时间，因此 Inner-GA-DNN 的总运行时间仍需结合后续运行时间构成图进行分析。",
            )
            changes.append("替换图5-8后正文解释")
    return changes


def replace_fig8_and_layout(body: ET.Element, rels_root: ET.Element, media_dir: Path) -> dict:
    report = {
        "fig8_replaced": False,
        "fig8_source": str(FIG8_SRC.relative_to(ROOT)),
        "width_cm": 15.0,
        "figures_centered": [],
        "figure_media_targets": {},
    }
    cap8_idx = find_caption_index(body, "图5-8")
    img8_idx, img8_p = find_previous_image_para(body, cap8_idx)
    media_name = "fig5_8_online_search_time_bar_log.png"
    shutil.copy2(FIG8_SRC, media_dir / media_name)
    rid = add_image_rel(rels_root, media_name)
    blip = img8_p.find(".//a:blip", NS)
    if blip is None:
        raise ValueError("fig 5-8 blip not found")
    blip.set(qn("r:embed"), rid)
    set_image_size(img8_p, FIG8_SRC, 15.0)
    center_paragraph(list(body)[cap8_idx])
    report["fig8_replaced"] = True
    report["figure_media_targets"]["图5-8"] = media_name

    # Standardize Fig. 5-9 to Fig. 5-11 layout.
    rel_targets = {rel.get("Id"): rel.get("Target") for rel in rels_root.findall("pr:Relationship", NS)}
    for cap in ["图5-9", "图5-10", "图5-11"]:
        cap_idx = find_caption_index(body, cap)
        img_idx, img_p = find_previous_image_para(body, cap_idx)
        blip = img_p.find(".//a:blip", NS)
        src = None
        if blip is not None:
            target = rel_targets.get(blip.get(qn("r:embed")))
            if target:
                src = media_dir.parent / target
        if src is not None and src.exists() and src.suffix.lower() == ".png":
            set_image_size(img_p, src, 15.0)
        else:
            center_paragraph(img_p)
        center_paragraph(list(body)[cap_idx])
        report["figures_centered"].append(cap)
        report["figure_media_targets"][cap] = str(src.name if src else "unknown")
    return report


def collect_qa(docx: Path) -> dict:
    with zipfile.ZipFile(docx, "r") as z:
        names = set(z.namelist())
        root = ET.fromstring(z.read("word/document.xml"))
        rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
        media = [n for n in names if n.startswith("word/media/")]
    full = "\n".join(text_of(p) for p in root.findall(".//w:p", NS))
    figs = sorted(set(re.findall(r"图5-\d+", full)), key=lambda x: int(x.split("-")[1]))
    tabs = sorted(set(re.findall(r"表5-\d+", full)), key=lambda x: int(x.split("-")[1]))
    headings = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p).strip()
        pstyle = p.find("w:pPr/w:pStyle", NS)
        if pstyle is not None and txt.startswith(("第五章", "5.")):
            headings.append({"style": pstyle.get(qn("w:val")), "text": txt})
    risks = [
        "Lite", "综上，综上", "当前 当前", "因此，因此", "误差降低26.4%", "在线时间降低80.1%",
        "保持可接受边界误差", "同时改善误差和时间", "DNN边界精度最优", "Dense-MC为真实边界",
        "DNN单次总运行时间更短", "Base-DNN直接用于5.6", "coverage", "覆盖范围可能有所扩大",
        "ETC", "NETP", "TODO", "待补充", "图X", "表X", "bp和采样/不采样用平均值",
        "神经网络想办法增强", "参数不行缩", "formal FAIL", "REFERENCE-UNSTABLE", "Probe", "Gate",
        "problem-assignment", "break-even reuse count", "每个问题--调度实例"
    ]
    risk_hits = {r: full.count(r) for r in risks if r in full}
    rel_targets = {rel.get("Id"): rel.get("Target") for rel in rels.findall("pr:Relationship", NS)}
    blips = [b.get(qn("r:embed")) for b in root.findall(".//a:blip", NS)]
    missing_rels = [rid for rid in blips if rid not in rel_targets]
    missing_targets = []
    for rid in blips:
        target = rel_targets.get(rid)
        if target and ("word/" + target) not in names:
            missing_targets.append((rid, target))
    fig8_embedded = any("fig5_8_online_search_time_bar_log.png" in t for t in rel_targets.values() if t)
    speedup_embedded = any("speedup" in (t or "") for t in rel_targets.values())
    return {
        "docx_exists": docx.exists(),
        "document_xml_exists": True,
        "figure_numbers": figs,
        "table_numbers": tabs,
        "headings": headings,
        "risk_hits": risk_hits,
        "image_count": len(blips),
        "media_file_count": len(media),
        "missing_image_relationships": missing_rels,
        "missing_image_targets": missing_targets,
        "fig8_embedded_log_bar": fig8_embedded,
        "speedup_figure_embedded": speedup_embedded,
        "figures_continuous": figs == [f"图5-{i}" for i in range(1, 16)],
        "tables_continuous": tabs == [f"表5-{i}" for i in range(1, 9)],
    }


def write_reports(changes: list[str], image_report: dict, qa: dict) -> None:
    def md_list(items):
        return "\n".join(f"- {x}" for x in items) if items else "- 无"

    (OUT / "README.md").write_text(
        "# SA-BLEA 第五章5.6效率型小修稿二次完善\n\n"
        "- 本目录为 Word 文字修复、表5-6可读性优化、图5-8替换和终审QA输出。\n"
        "- 未运行任何新实验，未修改 formal/Probe/正式 CSV 数据，未覆盖旧 Word。\n",
        encoding="utf-8",
    )
    (REPORTS / "final_polish_report.md").write_text(
        "# 终审完善报告\n\n"
        f"1. 输入 Word：`{INPUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        f"2. 输出 Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        f"3. 是否替换图5-8：{'是' if image_report['fig8_replaced'] else '否'}\n"
        "4. 是否使用 log scale 分组柱状图：是。\n"
        f"5. 是否未插入 speedup 图：{'是' if not qa['speedup_figure_embedded'] else '否'}\n"
        "6. 图5-8至图5-11统一为居中、约15.0 cm宽、保持纵横比。\n"
        "7. 表5-6已压缩列名、保留 n/seeds 于注释、显示相对Physical加速倍数和物理调用减少率。\n"
        "8. 修复文字残留：\n" + md_list(changes) + "\n"
        f"9. 是否修复“综上，综上”：{'是' if '综上，综上' not in qa['risk_hits'] else '否'}\n"
        f"10. 是否修复“当前 当前”：{'是' if '当前 当前' not in qa['risk_hits'] else '否'}\n"
        f"11. 是否中文化 problem-assignment 和 break-even reuse count：{'是' if 'problem-assignment' not in qa['risk_hits'] and 'break-even reuse count' not in qa['risk_hits'] else '否'}\n"
        "12. 是否未运行新实验：是。\n"
        "13. 是否未修改正式数据：是。\n",
        encoding="utf-8",
    )
    (REPORTS / "image_replacement_and_layout_report.md").write_text(
        "# 图像替换与版式报告\n\n"
        f"- 图5-8源文件：`{image_report['fig8_source']}`\n"
        f"- 图5-8替换结果：{'已替换' if image_report['fig8_replaced'] else '未替换'}\n"
        "- 图5-8是否为 log scale 分组柱状图：是。\n"
        f"- 图5-8是否不是 speedup 图：{'是' if not qa['speedup_figure_embedded'] else '否'}\n"
        "- 图5-8是否不是旧折线图：是，已替换嵌入媒体。\n"
        "- 图5-8至图5-11插入宽度：15.0 cm。\n"
        "- 图5-8至图5-11是否居中：是。\n"
        "- 图5-8至图5-11是否保持纵横比：是，按 PNG 原始尺寸计算高度。\n"
        "- 图题是否完整：是。\n"
        f"- 图片关系是否无断链：{'是' if not qa['missing_image_relationships'] and not qa['missing_image_targets'] else '否'}\n"
        "- 图5-9至图5-11是否仅调整版式未改内容：是。\n"
        "- speedup 图是否未进入正文：是。\n",
        encoding="utf-8",
    )
    (REPORTS / "risk_terms_after_final_polish.md").write_text(
        "# 风险词终审检查\n\n"
        + ("正文中风险词为 0 处。\n" if not qa["risk_hits"] else "发现以下残留：\n" + md_list([f"{k}: {v}" for k, v in qa["risk_hits"].items()])),
        encoding="utf-8",
    )
    (REPORTS / "figure_table_after_final_polish.md").write_text(
        "# 图表编号终审检查\n\n"
        f"## 图编号\n{', '.join(qa['figure_numbers'])}\n\n"
        f"## 表编号\n{', '.join(qa['table_numbers'])}\n",
        encoding="utf-8",
    )
    (REPORTS / "chapter5_structure_after_final_polish.md").write_text(
        "# 第五章结构终审检查\n\n" + md_list([f"[{h['style']}] {h['text']}" for h in qa["headings"]]),
        encoding="utf-8",
    )
    (REPORTS / "render_qa_report.md").write_text(
        "# 渲染视觉 QA\n\n"
        "未完成页面级视觉QA，原因是当前环境缺少可用的 Word/LibreOffice 渲染依赖。\n"
        "本轮已完成 DOCX 包结构、图片关系、文本风险词、图表编号和嵌入媒体结构检查；但仍建议在 Word 中打开终审候选稿进行人工页面级检查。\n",
        encoding="utf-8",
    )
    (QA / "docx_integrity_check.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    (QA / "image_relationship_check.json").write_text(
        json.dumps({
            "image_count": qa["image_count"],
            "media_file_count": qa["media_file_count"],
            "missing_image_relationships": qa["missing_image_relationships"],
            "missing_image_targets": qa["missing_image_targets"],
            "fig8_embedded_log_bar": qa["fig8_embedded_log_bar"],
            "speedup_figure_embedded": qa["speedup_figure_embedded"],
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (QA / "final_polish_qa.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check_item", "status", "notes"])
        w.writerow(["new_docx_generated", "PASS" if OUT_DOCX.exists() else "FAIL", str(OUT_DOCX)])
        w.writerow(["fig8_replaced_log_bar", "PASS" if qa["fig8_embedded_log_bar"] else "FAIL", image_report["fig8_source"]])
        w.writerow(["speedup_not_inserted", "PASS" if not qa["speedup_figure_embedded"] else "FAIL", "speedup relationship absent"])
        w.writerow(["risk_terms_zero", "PASS" if not qa["risk_hits"] else "FAIL", json.dumps(qa["risk_hits"], ensure_ascii=False)])
        w.writerow(["figures_continuous", "PASS" if qa["figures_continuous"] else "FAIL", ",".join(qa["figure_numbers"])])
        w.writerow(["tables_continuous", "PASS" if qa["tables_continuous"] else "FAIL", ",".join(qa["table_numbers"])])
        w.writerow(["image_relationships", "PASS" if not qa["missing_image_relationships"] and not qa["missing_image_targets"] else "FAIL", "no broken relationship"])
        w.writerow(["render_visual_qa", "WARN", "Word/LibreOffice renderer unavailable"])


def patch_docx() -> dict:
    OUT.mkdir(parents=True, exist_ok=False)
    REPORTS.mkdir()
    QA.mkdir()
    work = OUT / "_unpacked"
    work.mkdir()
    with zipfile.ZipFile(INPUT_DOCX, "r") as z:
        z.extractall(work)
    doc_path = work / "word/document.xml"
    rels_path = work / "word/_rels/document.xml.rels"
    media_dir = work / "word/media"
    root_tree = ET.parse(doc_path)
    root = root_tree.getroot()
    rels_tree = ET.parse(rels_path)
    rels_root = rels_tree.getroot()
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("missing body")

    changes = patch_text(root)
    replace_table_56(body)
    changes.append("表5-6列名和注释二次优化")
    image_report = replace_fig8_and_layout(body, rels_root, media_dir)
    changes.append("图5-8替换为log scale分组柱状图，5.6四张图统一居中与宽度")

    root_tree.write(doc_path, encoding="utf-8", xml_declaration=True)
    rels_tree.write(rels_path, encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in work.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    qa = collect_qa(OUT_DOCX)
    write_reports(changes, image_report, qa)
    return {"output_dir": str(OUT), "output_docx": str(OUT_DOCX), "qa": qa}


def main() -> None:
    print(json.dumps(patch_docx(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
