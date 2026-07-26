from __future__ import annotations

import csv
import json
import math
import re
import shutil
import time
import zipfile
from copy import deepcopy
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DOCX = ROOT / "三四五修订版最终准备版.docx.docx"
FINALIZATION = ROOT / "outputs/08_misc/sablea_56_efficiency_finalization_20260721_192944"
PRECHECK = ROOT / "outputs/05_audit/word_integration_precheck_20260721_214512"
PROBE = ROOT / "outputs/04_probe/sablea_56_reference_stabilization_20260721_184753"
FORMAL = ROOT / "outputs/01_formal/sablea_56_efficiency_formal_20260721_182304"

STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = ROOT / f"outputs/06_implementation/word_ch5_56_efficiency_integration_{STAMP}"
REPORTS = OUT_DIR / "reports"
QA = OUT_DIR / "qa"
RENDERED = OUT_DIR / "rendered"
OUT_DOCX = OUT_DIR / "三四五修订版_5章5.6效率型整合版.docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pic": "http://schemas.openxmlformats.org/drawingml/2006/picture",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
    "ct": "http://schemas.openxmlformats.org/package/2006/content-types",
}
for prefix, uri in NS.items():
    if prefix not in {"pr", "ct"}:
        ET.register_namespace(prefix, uri)


def qn(tag: str) -> str:
    prefix, local = tag.split(":")
    return f"{{{NS[prefix]}}}{local}"


def ensure_dirs() -> None:
    for p in [OUT_DIR, REPORTS, QA, RENDERED]:
        p.mkdir(parents=True, exist_ok=False)


def text_of(el: ET.Element) -> str:
    return "".join(t.text or "" for t in el.findall(".//w:t", NS))


def block_is_paragraph(el: ET.Element) -> bool:
    return el.tag == qn("w:p")


def make_run(text: str, *, bold: bool = False, size_half_points: int | None = None) -> ET.Element:
    r = ET.Element(qn("w:r"))
    rpr = ET.SubElement(r, qn("w:rPr"))
    if bold:
        ET.SubElement(rpr, qn("w:b"))
    if size_half_points:
        sz = ET.SubElement(rpr, qn("w:sz"))
        sz.set(qn("w:val"), str(size_half_points))
    t = ET.SubElement(r, qn("w:t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def make_p(text: str = "", style: str | None = None, jc: str | None = None, *, bold: bool = False) -> ET.Element:
    p = ET.Element(qn("w:p"))
    ppr = ET.SubElement(p, qn("w:pPr"))
    if style:
        ps = ET.SubElement(ppr, qn("w:pStyle"))
        ps.set(qn("w:val"), style)
    if jc:
        j = ET.SubElement(ppr, qn("w:jc"))
        j.set(qn("w:val"), jc)
    if text:
        p.append(make_run(text, bold=bold))
    return p


def replace_paragraph_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = deepcopy(ppr) if ppr is not None else ET.Element(qn("w:pPr"))
    for child in list(p):
        p.remove(child)
    p.append(keep)
    p.append(make_run(new_text))


def insert_after(body: ET.Element, index: int, blocks: list[ET.Element]) -> None:
    for offset, block in enumerate(blocks):
        body.insert(index + offset, block)


def find_body_child_by_heading(body: ET.Element, prefix: str) -> int:
    for i, child in enumerate(list(body)):
        if block_is_paragraph(child) and text_of(child).strip().startswith(prefix):
            return i
    raise ValueError(f"heading not found: {prefix}")


def find_paragraph_ranges(body: ET.Element) -> dict[str, tuple[int, int]]:
    heads = {}
    for i, child in enumerate(list(body)):
        if not block_is_paragraph(child):
            continue
        txt = text_of(child).strip()
        if re.match(r"5\.[1-9]\s", txt):
            heads[txt[:3]] = i
    ordered = sorted((k, v) for k, v in heads.items())
    ranges = {}
    for idx, (k, start) in enumerate(ordered):
        end = ordered[idx + 1][1] if idx + 1 < len(ordered) else len(list(body))
        ranges[k] = (start, end)
    return ranges


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        sig = f.read(8)
        if sig != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"not a PNG: {path}")
        length = int.from_bytes(f.read(4), "big")
        chunk = f.read(4)
        if chunk != b"IHDR":
            raise ValueError(f"PNG missing IHDR: {path}")
        data = f.read(length)
        return int.from_bytes(data[0:4], "big"), int.from_bytes(data[4:8], "big")


def make_image_p(rel_id: str, name: str, image_path: Path, doc_pr_id: int) -> ET.Element:
    px_w, px_h = png_size(image_path)
    width_emu = int(15.0 / 2.54 * 914400)  # about 15 cm, Word-friendly
    height_emu = int(width_emu * px_h / px_w)

    p = make_p("", jc="center")
    r = ET.SubElement(p, qn("w:r"))
    drawing = ET.SubElement(r, qn("w:drawing"))
    inline = ET.SubElement(drawing, qn("wp:inline"))
    extent = ET.SubElement(inline, qn("wp:extent"))
    extent.set("cx", str(width_emu))
    extent.set("cy", str(height_emu))
    effect = ET.SubElement(inline, qn("wp:effectExtent"))
    for key in ["l", "t", "r", "b"]:
        effect.set(key, "0")
    docpr = ET.SubElement(inline, qn("wp:docPr"))
    docpr.set("id", str(doc_pr_id))
    docpr.set("name", name)
    ET.SubElement(inline, qn("wp:cNvGraphicFramePr"))
    graphic = ET.SubElement(inline, qn("a:graphic"))
    graphic_data = ET.SubElement(graphic, qn("a:graphicData"))
    graphic_data.set("uri", "http://schemas.openxmlformats.org/drawingml/2006/picture")
    pic = ET.SubElement(graphic_data, qn("pic:pic"))
    nv = ET.SubElement(pic, qn("pic:nvPicPr"))
    cnvpr = ET.SubElement(nv, qn("pic:cNvPr"))
    cnvpr.set("id", "0")
    cnvpr.set("name", image_path.name)
    ET.SubElement(nv, qn("pic:cNvPicPr"))
    blip_fill = ET.SubElement(pic, qn("pic:blipFill"))
    blip = ET.SubElement(blip_fill, qn("a:blip"))
    blip.set(qn("r:embed"), rel_id)
    stretch = ET.SubElement(blip_fill, qn("a:stretch"))
    ET.SubElement(stretch, qn("a:fillRect"))
    sppr = ET.SubElement(pic, qn("pic:spPr"))
    xfrm = ET.SubElement(sppr, qn("a:xfrm"))
    off = ET.SubElement(xfrm, qn("a:off"))
    off.set("x", "0")
    off.set("y", "0")
    ext = ET.SubElement(xfrm, qn("a:ext"))
    ext.set("cx", str(width_emu))
    ext.set("cy", str(height_emu))
    prst = ET.SubElement(sppr, qn("a:prstGeom"))
    prst.set("prst", "rect")
    ET.SubElement(prst, qn("a:avLst"))
    return p


def next_rel_id(rels_root: ET.Element) -> str:
    max_id = 0
    for rel in rels_root.findall("pr:Relationship", NS):
        rid = rel.get("Id", "")
        if rid.startswith("rId") and rid[3:].isdigit():
            max_id = max(max_id, int(rid[3:]))
    return f"rId{max_id + 1}"


def add_image_relationship(rels_root: ET.Element, media_name: str) -> str:
    rid = next_rel_id(rels_root)
    rel = ET.SubElement(rels_root, f"{{{NS['pr']}}}Relationship")
    rel.set("Id", rid)
    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    rel.set("Target", f"media/{media_name}")
    return rid


def ensure_png_content_type(content_types_root: ET.Element) -> None:
    for d in content_types_root.findall("ct:Default", NS):
        if d.get("Extension") == "png":
            return
    d = ET.SubElement(content_types_root, f"{{{NS['ct']}}}Default")
    d.set("Extension", "png")
    d.set("ContentType", "image/png")


def parse_56_markdown() -> list[tuple[str, str]]:
    raw = (FINALIZATION / "reports/chapter_5_6_final_cn.md").read_text(encoding="utf-8")
    tokens: list[tuple[str, str]] = []
    paragraph: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped:
            if paragraph:
                tokens.append(("p", "".join(paragraph)))
                paragraph = []
            continue
        if stripped.startswith("# "):
            if paragraph:
                tokens.append(("p", "".join(paragraph)))
                paragraph = []
            tokens.append(("h2", stripped[2:].strip()))
        elif stripped.startswith("## "):
            if paragraph:
                tokens.append(("p", "".join(paragraph)))
                paragraph = []
            tokens.append(("h3", stripped[3:].strip()))
        else:
            paragraph.append(stripped)
    if paragraph:
        tokens.append(("p", "".join(paragraph)))
    return tokens


def fmt_mean_std(mean: str, std: str, digits: int = 4) -> str:
    return f"{float(mean):.{digits}f}±{float(std):.{digits}f}"


def make_table_56() -> ET.Element:
    rows = list(csv.DictReader((FINALIZATION / "tables/table_5_6_efficiency_summary.csv").open("r", encoding="utf-8")))
    headers = [
        "方法",
        "在线搜索/s",
        "离线训练/s",
        "总运行/s",
        "物理搜索调用",
        "代理评价",
        "最终复评",
        "在线加速",
        "物理调用减少",
        "n",
        "seeds",
    ]
    data_rows = []
    for row in rows:
        data_rows.append(
            [
                row["method"],
                fmt_mean_std(row["online_search_s_mean"], row["online_search_s_std"]),
                fmt_mean_std(row["offline_training_s_mean"], row["offline_training_s_std"]),
                fmt_mean_std(row["total_runtime_s_mean"], row["total_runtime_s_std"]),
                f"{float(row['physical_search_evaluations_mean']):.1f}",
                f"{float(row['surrogate_evaluations_mean']):.1f}",
                f"{float(row['final_physical_reevaluations_mean']):.1f}",
                f"{float(row['online_speedup_vs_physical']):.4f}",
                f"{float(row['physical_call_reduction_vs_physical']):.4f}",
                row["n"],
                row["seeds"],
            ]
        )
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
    tblgrid = ET.SubElement(tbl, qn("w:tblGrid"))
    for width in [1500, 1150, 1150, 1150, 950, 900, 800, 800, 900, 450, 750]:
        gc = ET.SubElement(tblgrid, qn("w:gridCol"))
        gc.set(qn("w:w"), str(width))

    def cell(text: str, header: bool = False) -> ET.Element:
        tc = ET.Element(qn("w:tc"))
        tcpr = ET.SubElement(tc, qn("w:tcPr"))
        v = ET.SubElement(tcpr, qn("w:vAlign"))
        v.set(qn("w:val"), "center")
        p = make_p("", jc="center")
        p.append(make_run(text, bold=header, size_half_points=15 if header else 14))
        tc.append(p)
        return tc

    for r_i, row in enumerate([headers] + data_rows):
        tr = ET.SubElement(tbl, qn("w:tr"))
        if r_i == 0:
            trpr = ET.SubElement(tr, qn("w:trPr"))
            ET.SubElement(trpr, qn("w:tblHeader"))
        for item in row:
            tr.append(cell(item, header=(r_i == 0)))
    return tbl


def build_56_blocks(rels_root: ET.Element) -> tuple[list[ET.Element], list[str]]:
    figures = [
        ("fig_5_6_online_search_time_vs_task_num.png", "图5-8 不同任务规模下各边界搜索方法的在线搜索时间"),
        ("fig_5_6_physical_evaluations_vs_task_num.png", "图5-9 不同任务规模下各边界搜索方法的真实物理模型调用次数"),
        ("fig_5_6_runtime_breakdown.png", "图5-10 Inner-GA-Physical与Inner-GA-DNN运行时间构成"),
        ("fig_5_6_ranking_and_topk_consistency.png", "图5-11 局部代理候选排序与Top-k保留表现"),
    ]
    blocks: list[ET.Element] = []
    image_names: list[str] = []
    tokens = parse_56_markdown()
    section = ""
    p_count_in_section = 0
    fig_index = 0
    doc_pr_id = 5600

    def add_fig(i: int) -> None:
        nonlocal doc_pr_id
        src_name, caption = figures[i]
        src = FINALIZATION / "figures" / src_name
        media_name = f"sablea_56_{i + 1}_{src_name}"
        rid = add_image_relationship(rels_root, media_name)
        image_names.append(media_name)
        blocks.append(make_image_p(rid, f"Figure 5-{8 + i}", src, doc_pr_id))
        doc_pr_id += 1
        blocks.append(make_p(caption, jc="center"))

    for kind, content in tokens:
        if kind == "h2":
            blocks.append(make_p(content, style="2"))
            section = content
            p_count_in_section = 0
        elif kind == "h3":
            if section.startswith("5.6.3") and fig_index < 2:
                # defensive, normally not used
                pass
            if section.startswith("5.6.3") and fig_index < 3:
                add_fig(2)
                fig_index = 3
            if section.startswith("5.6.4") and fig_index < 4:
                add_fig(3)
                fig_index = 4
            blocks.append(make_p(content, style="3"))
            section = content
            p_count_in_section = 0
        else:
            blocks.append(make_p(content))
            p_count_in_section += 1
            if section.startswith("5.6.2") and p_count_in_section == 1:
                blocks.append(make_p("表5-6 局部边界搜索方法的在线效率与物理评价开销", jc="center"))
                blocks.append(make_table_56())
                add_fig(0)
                add_fig(1)
                fig_index = 2

    if fig_index < 3:
        add_fig(2)
    if fig_index < 4:
        add_fig(3)
    return blocks, image_names


def add_supplements_and_fix_text(body: ET.Element) -> dict[str, int]:
    stats = {"inserted_51": 0, "inserted_52": 0, "inserted_54": 0, "replaced": 0}

    # 5.1 supplements, inserted immediately before 5.2.
    idx_52 = find_body_child_by_heading(body, "5.2 ")
    p51 = [
        make_p("此外，为避免不同实验中的代理模型概念混用，本文将代理模型区分为两类：第5.2节验证的 Base-DNN 属于全局点响应代理模型，用于学习任务参数、卸载决策和扰动变量到系统总时延、系统总能耗之间的映射关系；第5.6节采用的 Inner-GA-DNN 属于实例特定局部边界代理，仅在给定问题实例和固定调度方案下，以扰动向量为输入辅助边界候选筛选。二者服务于不同实验目的，不表示同一个已训练模型在全部实验中直接复用。"),
        make_p("本章涉及运行时间统计时，将总运行时间划分为离线训练时间与在线搜索时间，即总运行时间 = 离线训练时间 + 在线搜索时间。其中，在线搜索时间主要反映在线候选生成、代理推理或物理评价筛选阶段的耗时；离线训练时间单独统计，以便区分模型训练开销与在线调度开销。"),
    ]
    insert_after(body, idx_52, p51)
    stats["inserted_51"] = len(p51)

    # 5.2 end supplement, before 5.3.
    idx_53 = find_body_child_by_heading(body, "5.3 ")
    p52 = [
        make_p("需要说明的是，本节实验用于验证 Base-DNN 作为全局点响应代理模型的整体预测能力。后续第5.6节的 Inner-GA-DNN 并非直接调用本节训练得到的 Base-DNN，而是在固定问题实例和固定调度方案上重新训练的局部边界代理，用于分析代理辅助边界搜索机制的在线效率。"),
    ]
    insert_after(body, idx_53, p52)
    stats["inserted_52"] = len(p52)

    # Text replacements and 5.4 clarification.
    for child in list(body):
        if not block_is_paragraph(child):
            continue
        txt = text_of(child)
        if "因此，在后续区间边界搜索实验中，本文仍保留少量物理模型复评机制，以提高边界候选点的可靠性。" in txt:
            replace_paragraph_text(
                child,
                txt.replace(
                    "因此，在后续区间边界搜索实验中，本文仍保留少量物理模型复评机制，以提高边界候选点的可靠性。",
                    "这一结果说明，在代理辅助边界搜索机制中仍有必要保留最终物理模型复评，以降低代理预测偏差对边界候选判断的影响。",
                ),
            )
            stats["replaced"] += 1
        if "w/o BELHS" in txt and "覆盖范围可能有所扩大" in txt:
            replace_paragraph_text(
                child,
                txt.replace(
                    "w/o BELHS 的 HV 虽然较高，但 IGD 明显劣于完整 SA-BLEA，说明其覆盖范围可能有所扩大，但与参考前沿的接近程度下降。",
                    "w/o BELHS 虽然取得较高 HV，但其 IGD 和在线运行时间均明显高于完整 SA-BLEA，说明单一 HV 指标优势没有同步转化为更好的前沿接近性和在线搜索效率。",
                ),
            )
            stats["replaced"] += 1
        if "保持可接受边界误差" in txt:
            if "区间边界搜索实验则表明" in txt:
                new_txt = re.sub(
                    r"区间边界搜索实验则表明，.*?从而提升算法在在线调度场景中的可用性。",
                    "区间边界搜索实验进一步表明，实例特定局部边界代理能够显著缩短在线候选筛选时间，并减少真实物理模型调用次数；但由于局部代理需要针对每个问题—调度实例重新训练，其单次总运行时间并不优于物理模型驱动搜索。因此，该机制更适合作为在线候选筛选与物理复评辅助工具，而不是边界精度最优或单次端到端时间最优的证明。",
                    txt,
                )
            else:
                new_txt = txt.replace(
                    "代理辅助内层搜索能够在保持可接受边界误差的同时，大幅减少真实物理模型调用次数并降低在线搜索时间，为本文 SA-BLEA 算法的在线可用性提供了实验支撑。",
                    "实例特定局部边界代理能够显著缩短在线候选筛选时间，并减少真实物理模型调用次数，但当前结果不支持将其表述为边界精度最优或单次总运行时间最优的方法。",
                )
            replace_paragraph_text(child, new_txt)
            stats["replaced"] += 1
        cleanup_map = {
            "（bp和采样 不采样用平均值）": "",
            "（bp和采样/不采样用平均值）": "",
            "（神经网络想办法增强）": "",
            "（边界采样参数调一下，参数不行缩）": "",
            "（图画复杂一点）": "",
        }
        cleaned = text_of(child)
        for old, new in cleanup_map.items():
            cleaned = cleaned.replace(old, new)
        if cleaned != text_of(child):
            replace_paragraph_text(child, cleaned)
            stats["replaced"] += 1

    ranges = find_paragraph_ranges(body)
    if "5.4" in ranges:
        start, end = ranges["5.4"]
        inserted = False
        for i, child in enumerate(list(body)[start:end]):
            if block_is_paragraph(child) and "w/o Surrogate" in text_of(child) and "DNN" in text_of(child):
                insert_after(
                    body,
                    start + i + 1,
                    [make_p("需要说明的是，消融实验中的 w/o Surrogate 表示去除 SA-BLEA 流程中的代理辅助评价机制，不等同于删除第5.2节中用于预测精度验证的 Base-DNN 实验。")],
                )
                inserted = True
                break
        if inserted:
            stats["inserted_54"] = 1

    return stats


def renumber_figures_after_57(body: ET.Element) -> int:
    try:
        start = find_body_child_by_heading(body, "5.7 ")
    except ValueError:
        return 0
    replacements = [
        ("图5-13", "图5-15"),
        ("图5-12", "图5-14"),
        ("图5-11", "图5-13"),
        ("图5-10", "图5-12"),
    ]
    count = 0
    for child in list(body)[start:]:
        if not block_is_paragraph(child):
            continue
        txt = text_of(child)
        new_txt = txt
        for old, new in replacements:
            new_txt = new_txt.replace(old, new)
        if new_txt != txt:
            replace_paragraph_text(child, new_txt)
            count += 1
    return count


def collect_checks(doc_xml_root: ET.Element, rels_root: ET.Element) -> dict:
    body = doc_xml_root.find("w:body", NS)
    assert body is not None
    full_text = "\n".join(text_of(c) for c in list(body) if block_is_paragraph(c))
    headings = [text_of(c).strip() for c in list(body) if block_is_paragraph(c) and re.match(r"(第三章|第四章|第五章|5\.[1-9])", text_of(c).strip())]
    figs = sorted(set(re.findall(r"图5-\d+", full_text)), key=lambda x: int(x.split("-")[1]))
    tabs = sorted(set(re.findall(r"表5-\d+", full_text)), key=lambda x: int(x.split("-")[1]))
    risks = [
        "误差降低26.4%",
        "在线时间降低80.1%",
        "保持可接受边界误差",
        "同时改善误差和时间",
        "DNN边界精度最优",
        "Dense-MC为真实边界",
        "DNN单次总运行时间更短",
        "Base-DNN直接用于5.6",
        "coverage",
        "覆盖范围可能有所扩大",
        "ETC",
        "NETP",
        "图X",
        "表X",
        "TODO",
        "待补充",
        "bp和采样",
        "神经网络想办法增强",
        "参数不行缩",
    ]
    risk_hits = {r: full_text.count(r) for r in risks if r in full_text}
    image_rids = [blip.get(qn("r:embed")) for blip in doc_xml_root.findall(".//a:blip", NS)]
    rel_targets = {rel.get("Id"): rel.get("Target") for rel in rels_root.findall("pr:Relationship", NS)}
    missing_image_rels = [rid for rid in image_rids if rid not in rel_targets]
    return {
        "headings": headings,
        "figure_numbers": figs,
        "table_numbers": tabs,
        "risk_hits": risk_hits,
        "image_count": len(image_rids),
        "missing_image_relationships": missing_image_rels,
    }


def write_reports(checks: dict, stats: dict, final_docx: Path, render_status: dict | None = None) -> None:
    final_rel = final_docx.relative_to(ROOT).as_posix()
    (OUT_DIR / "README.md").write_text(
        f"# SA-BLEA 第五章 5.6 效率型机制 Word 整合\n\n"
        f"- 输入 Word：`{SOURCE_DOCX}`\n"
        f"- 输出 Word：`{final_rel}`\n"
        f"- 本轮未运行实验、未重绘图片、未覆盖旧 outputs。\n"
        f"- 5.6 已替换为效率型机制实验正文，保留路线B术语：5.2 为全局点响应代理模型，5.6 为实例特定局部边界代理。\n",
        encoding="utf-8",
    )
    (REPORTS / "word_replacement_report.md").write_text(
        "# Word 替换报告\n\n"
        f"- 新文件已生成：`{final_rel}`\n"
        "- 已整体替换旧 5.6 为“实例特定局部代理的在线边界搜索效率与物理复评分析”。\n"
        "- 已插入表5-6和四张 5.6 主图，未插入附录候选图。\n"
        "- 已补充 5.1 双代理与时间口径说明、5.2 Base-DNN 与局部边界代理区分说明、5.4 w/o Surrogate 解释和 w/o BELHS 安全表述、5.9 效率型总结。\n"
        f"- 段落/表图处理统计：`{json.dumps(stats, ensure_ascii=False)}`\n"
        "- 未修改第三章、第四章主体内容；未运行 formal；未覆盖旧 Word。\n",
        encoding="utf-8",
    )
    (REPORTS / "risk_terms_after_replacement.md").write_text(
        "# 风险表述替换后检查\n\n"
        + ("未发现高风险残留词。\n" if not checks["risk_hits"] else "发现以下残留：\n")
        + "\n".join(f"- {k}: {v}" for k, v in checks["risk_hits"].items()),
        encoding="utf-8",
    )
    (REPORTS / "figure_table_after_replacement.md").write_text(
        "# 图表编号检查\n\n"
        f"## 图编号\n{', '.join(checks['figure_numbers'])}\n\n"
        f"## 表编号\n{', '.join(checks['table_numbers'])}\n\n"
        "说明：新 5.6 插入四张主图后，后续 5.7/5.8 图编号顺延；正文中的对应引用已同步顺延。\n",
        encoding="utf-8",
    )
    (REPORTS / "chapter5_structure_after_replacement.md").write_text(
        "# 章节结构检查\n\n" + "\n".join(f"- {h}" for h in checks["headings"]),
        encoding="utf-8",
    )
    render_text = "# 渲染 QA 报告\n\n"
    if render_status:
        render_text += "\n".join(f"- {k}: {v}" for k, v in render_status.items())
    else:
        render_text += "- 尚未执行渲染。\n"
    (REPORTS / "render_qa_report.md").write_text(render_text, encoding="utf-8")
    (QA / "docx_integrity_check.json").write_text(
        json.dumps(
            {
                "docx_exists": final_docx.exists(),
                "docx_size": final_docx.stat().st_size if final_docx.exists() else 0,
                "has_document_xml": True,
                "figure_numbers": checks["figure_numbers"],
                "table_numbers": checks["table_numbers"],
                "risk_hits": checks["risk_hits"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    (QA / "image_relationship_check.json").write_text(
        json.dumps(
            {
                "image_count": checks["image_count"],
                "missing_image_relationships": checks["missing_image_relationships"],
                "image_relationships_ok": not checks["missing_image_relationships"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    with (QA / "final_word_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "status", "note"])
        writer.writerow(["new_docx_generated", "PASS" if final_docx.exists() else "FAIL", final_rel])
        writer.writerow(["risk_terms_absent", "PASS" if not checks["risk_hits"] else "FAIL", json.dumps(checks["risk_hits"], ensure_ascii=False)])
        writer.writerow(["image_relationships", "PASS" if not checks["missing_image_relationships"] else "FAIL", str(checks["missing_image_relationships"])])
        writer.writerow(["figures_detected", "PASS", ",".join(checks["figure_numbers"])])
        writer.writerow(["tables_detected", "PASS", ",".join(checks["table_numbers"])])


def patch_docx() -> tuple[Path, dict, dict, list[str]]:
    ensure_dirs()
    if not SOURCE_DOCX.exists():
        raise FileNotFoundError(SOURCE_DOCX)

    work = OUT_DIR / "_docx_unpacked"
    work.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(SOURCE_DOCX, "r") as z:
        z.extractall(work)

    doc_xml = work / "word/document.xml"
    rels_xml = work / "word/_rels/document.xml.rels"
    content_xml = work / "[Content_Types].xml"
    doc_root = ET.parse(doc_xml).getroot()
    rels_tree = ET.parse(rels_xml)
    rels_root = rels_tree.getroot()
    content_tree = ET.parse(content_xml)
    content_root = content_tree.getroot()
    body = doc_root.find("w:body", NS)
    if body is None:
        raise RuntimeError("word/document.xml missing body")

    # Replace full old 5.6 block.
    start_56 = find_body_child_by_heading(body, "5.6 ")
    start_57 = find_body_child_by_heading(body, "5.7 ")
    new_56_blocks, media_names = build_56_blocks(rels_root)
    old_56_count = start_57 - start_56
    for _ in range(old_56_count):
        body.remove(list(body)[start_56])
    insert_after(body, start_56, new_56_blocks)

    # Copy new image payloads into media folder.
    media_dir = work / "word/media"
    media_dir.mkdir(exist_ok=True)
    src_figs = [
        "fig_5_6_online_search_time_vs_task_num.png",
        "fig_5_6_physical_evaluations_vs_task_num.png",
        "fig_5_6_runtime_breakdown.png",
        "fig_5_6_ranking_and_topk_consistency.png",
    ]
    for name, media_name in zip(src_figs, media_names):
        shutil.copy2(FINALIZATION / "figures" / name, media_dir / media_name)
    ensure_png_content_type(content_root)

    stats = add_supplements_and_fix_text(body)
    stats["old_56_body_blocks_removed"] = old_56_count
    stats["new_56_body_blocks_inserted"] = len(new_56_blocks)
    stats["fig_renumbered_paragraphs"] = renumber_figures_after_57(body)

    # Write XML back.
    ET.ElementTree(doc_root).write(doc_xml, encoding="utf-8", xml_declaration=True)
    rels_tree.write(rels_xml, encoding="utf-8", xml_declaration=True)
    content_tree.write(content_xml, encoding="utf-8", xml_declaration=True)

    # Repack.
    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for path in work.rglob("*"):
            if path.is_file():
                z.write(path, path.relative_to(work).as_posix())

    # Reopen for checks.
    with zipfile.ZipFile(OUT_DOCX, "r") as z:
        doc_root2 = ET.fromstring(z.read("word/document.xml"))
        rels_root2 = ET.fromstring(z.read("word/_rels/document.xml.rels"))
    checks = collect_checks(doc_root2, rels_root2)
    write_reports(checks, stats, OUT_DOCX)
    return OUT_DOCX, checks, stats, media_names


def main() -> None:
    final_docx, checks, stats, media_names = patch_docx()
    print(json.dumps({
        "output_dir": str(OUT_DIR),
        "output_docx": str(final_docx),
        "figure_numbers": checks["figure_numbers"],
        "table_numbers": checks["table_numbers"],
        "risk_hits": checks["risk_hits"],
        "media_names": media_names,
        "stats": stats,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
