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
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT = ROOT / f"outputs/06_implementation/word_ch5_supplement_full_integration_{STAMP}"
REPORTS = OUT / "reports"
QA = OUT / "qa"
OUT_DOCX = OUT / "三四五修订版_第五章补充实验图文完整整合候选稿.docx"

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


def text_of(el: ET.Element) -> str:
    return "".join(t.text or "" for t in el.findall(".//w:t", NS))


def is_p(el: ET.Element) -> bool:
    return el.tag == qn("w:p")


def make_run(text: str) -> ET.Element:
    r = ET.Element(qn("w:r"))
    t = ET.SubElement(r, qn("w:t"))
    if text.startswith(" ") or text.endswith(" "):
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    t.text = text
    return r


def make_p(text: str = "", *, jc: str | None = None, style: str | None = None) -> ET.Element:
    p = ET.Element(qn("w:p"))
    ppr = ET.SubElement(p, qn("w:pPr"))
    if style:
        ps = ET.SubElement(ppr, qn("w:pStyle"))
        ps.set(qn("w:val"), style)
    if jc:
        j = ET.SubElement(ppr, qn("w:jc"))
        j.set(qn("w:val"), jc)
    if text:
        p.append(make_run(text))
    return p


def replace_p_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = deepcopy(ppr) if ppr is not None else ET.Element(qn("w:pPr"))
    for child in list(p):
        p.remove(child)
    p.append(keep)
    p.append(make_run(new_text))


def png_size(path: Path) -> tuple[int, int]:
    with path.open("rb") as f:
        if f.read(8) != b"\x89PNG\r\n\x1a\n":
            raise ValueError(f"not a PNG: {path}")
        length = int.from_bytes(f.read(4), "big")
        chunk = f.read(4)
        if chunk != b"IHDR":
            raise ValueError(f"PNG missing IHDR: {path}")
        data = f.read(length)
        return int.from_bytes(data[0:4], "big"), int.from_bytes(data[4:8], "big")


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
    for default in content_types_root.findall("ct:Default", NS):
        if default.get("Extension") == "png":
            return
    default = ET.SubElement(content_types_root, f"{{{NS['ct']}}}Default")
    default.set("Extension", "png")
    default.set("ContentType", "image/png")


def make_image_p(rel_id: str, image_path: Path, doc_pr_id: int) -> ET.Element:
    px_w, px_h = png_size(image_path)
    width_emu = int(15.0 / 2.54 * 914400)
    height_emu = int(width_emu * px_h / px_w)
    p = make_p(jc="center")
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
    docpr.set("name", image_path.stem)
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
    geom = ET.SubElement(sppr, qn("a:prstGeom"))
    geom.set("prst", "rect")
    ET.SubElement(geom, qn("a:avLst"))
    return p


def find_latest_input() -> Path:
    patterns = [
        ("word_ch5_final_text_polish_*", "三四五修订版_第五章终审候选稿_文字细节清理版.docx"),
        ("word_ch5_56_efficiency_final_polish_*", "三四五修订版_5章5.6效率型整合版_终审候选稿.docx"),
        ("word_ch5_56_efficiency_minor_fix_*", "三四五修订版_5章5.6效率型整合版_小修稿.docx"),
        ("word_ch5_56_efficiency_integration_*", "三四五修订版_5章5.6效率型整合版.docx"),
    ]
    candidates: list[Path] = []
    base = ROOT / "outputs/06_implementation"
    for glob_pat, name in patterns:
        for d in base.glob(glob_pat):
            if not d.is_dir():
                continue
            for f in d.glob("*.docx"):
                if f.name.startswith("~$"):
                    continue
                if f.name == name:
                    candidates.append(f)
        if candidates:
            return max(candidates, key=lambda p: p.stat().st_mtime)
    raise FileNotFoundError("No candidate Word file found")


def choose_sources() -> dict[str, Path]:
    paths = {
        "bubble": ROOT / "outputs/08_misc/belhs_interpretability_final_v3_20260721_174608/figures/fig_5_4_ablation_hv_igd_runtime_tradeoff_v3.png",
        "parallel": ROOT / "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/01_main_figures_png/fig_5_7_representative_parallel_bilingual.png",
        "heatmap": ROOT / "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/01_main_figures_png/fig_5_7_representative_heatmap_bilingual.png",
        "resource_delay_energy": ROOT / "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/01_main_figures_png/fig_5_8_resource_delay_energy_bilingual.png",
        "resource_ratio": ROOT / "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/01_main_figures_png/fig_5_8_resource_offloading_ratio_bilingual.png",
        "resource_qos": ROOT / "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/01_main_figures_png/fig_5_8_resource_qos_rate_bilingual.png",
    }
    missing = [str(p) for p in paths.values() if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing expected source figure(s): " + "; ".join(missing))
    return paths


def section_texts(body: ET.Element) -> dict[str, str]:
    ranges: dict[str, list[str]] = {}
    active: str | None = None
    for child in list(body):
        if not is_p(child):
            continue
        txt = text_of(child).strip()
        m = re.match(r"(5\.[1-9])\s", txt)
        if m:
            active = m.group(1)
            ranges.setdefault(active, [])
        if active:
            ranges.setdefault(active, []).append(txt)
    return {k: "\n".join(v) for k, v in ranges.items()}


def find_body_index(body: ET.Element, predicate) -> int:
    for i, child in enumerate(list(body)):
        if predicate(child):
            return i
    raise ValueError("body index not found")


def max_doc_pr_id(root: ET.Element) -> int:
    vals = []
    for el in root.findall(".//wp:docPr", NS):
        v = el.get("id")
        if v and v.isdigit():
            vals.append(int(v))
    return max(vals or [0])


def insert_figure_blocks(
    body: ET.Element,
    rels_root: ET.Element,
    figure_specs: list[dict],
    image_sources: dict[str, Path],
    unpacked: Path,
    start_doc_pr: int,
) -> list[dict]:
    inserted: list[dict] = []
    doc_pr = start_doc_pr
    media_dir = unpacked / "word/media"
    media_dir.mkdir(parents=True, exist_ok=True)

    def add_blocks(spec: dict) -> list[ET.Element]:
        nonlocal doc_pr
        src = image_sources[spec["key"]]
        media_name = f"supplement_{spec['key']}_{src.name}"
        shutil.copy2(src, media_dir / media_name)
        rid = add_image_relationship(rels_root, media_name)
        doc_pr += 1
        return [
            make_image_p(rid, src, doc_pr),
            make_p(spec["caption"], jc="center"),
            make_p(spec["explanation"]),
        ]

    # Insert 5.7 pair first from bottom side, then 5.4, so indexes stay stable enough.
    idx_57 = find_body_index(
        body,
        lambda ch: is_p(ch) and text_of(ch).strip().startswith("综上，代表性非支配解实验表明"),
    )
    blocks_57: list[ET.Element] = []
    for spec in [s for s in figure_specs if s["section"] == "5.7"]:
        blocks_57.extend(add_blocks(spec))
        inserted.append(spec)
    for offset, block in enumerate(blocks_57):
        body.insert(idx_57 + offset, block)

    idx_54 = find_body_index(
        body,
        lambda ch: is_p(ch) and text_of(ch).strip().startswith("综上，消融实验表明"),
    )
    for spec in [s for s in figure_specs if s["section"] == "5.4"]:
        blocks = add_blocks(spec)
        for offset, block in enumerate(blocks):
            body.insert(idx_54 + offset, block)
        inserted.append(spec)
    return inserted


def renumber_figures(root: ET.Element) -> dict[str, str]:
    old_to_new = {str(i): str(i) for i in range(1, 7)}
    old_to_new.update({str(i): str(i + 1) for i in range(7, 13)})
    old_to_new.update({str(i): str(i + 3) for i in range(13, 16)})
    placeholders = {"图5-XB": "图5-7", "图5-XP": "图5-14", "图5-XH": "图5-15"}
    # Replace original figure references in descending order to avoid cascading replacements.
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new = txt
        for old in sorted(old_to_new, key=lambda x: int(x), reverse=True):
            new = new.replace(f"图5-{old}", f"图5-{old_to_new[old]}")
        for ph, repl in placeholders.items():
            new = new.replace(ph, repl)
        if new != txt:
            replace_p_text(p, new)
    return {f"图5-{k}": f"图5-{v}" for k, v in old_to_new.items()} | placeholders


def clean_forbidden_phrases(root: ET.Element) -> list[str]:
    replacements = {
        "但并不等价于边界精度最优证明": "但并不等价于边界误差优势证明",
        "而不是边界精度最优或单次端到端时间最优的证明": "而不是边界误差优势或单次端到端时间优势的证明",
    }
    changes: list[str] = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new = txt
        for old, repl in replacements.items():
            new = new.replace(old, repl)
        if new != txt:
            replace_p_text(p, new)
            changes.append(txt[:80])
    return changes


def table_56_headers(root: ET.Element) -> list[str]:
    body = root.find("w:body", NS)
    if body is None:
        return []
    children = list(body)
    cap_idx = next(
        (i for i, child in enumerate(children) if is_p(child) and text_of(child).strip().startswith("表5-6")),
        None,
    )
    if cap_idx is None:
        return []
    for child in children[cap_idx + 1 :]:
        if child.tag == qn("w:tbl"):
            tr = child.find("w:tr", NS)
            return [text_of(tc) for tc in tr.findall("w:tc", NS)] if tr is not None else []
    return []


def table_has_vertical_borders(root: ET.Element) -> bool:
    body = root.find("w:body", NS)
    if body is None:
        return False
    children = list(body)
    cap_idx = next(
        (i for i, child in enumerate(children) if is_p(child) and text_of(child).strip().startswith("表5-6")),
        None,
    )
    if cap_idx is None:
        return False
    for child in children[cap_idx + 1 :]:
        if child.tag == qn("w:tbl"):
            borders = child.find("w:tblPr/w:tblBorders", NS)
            if borders is None:
                return False
            for edge in ["left", "right", "insideV"]:
                b = borders.find(f"w:{edge}", NS)
                if b is not None and b.get(qn("w:val")) not in {None, "nil", "none"}:
                    return True
            return False
    return False


def collect_docx_qa(docx: Path) -> dict:
    with zipfile.ZipFile(docx, "r") as z:
        names = set(z.namelist())
        root = ET.fromstring(z.read("word/document.xml"))
        rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
        media = [n for n in names if n.startswith("word/media/")]
    full = "\n".join(text_of(p) for p in root.findall(".//w:p", NS))
    figs = sorted(set(re.findall(r"图5-\d+", full)), key=lambda x: int(x.split("-")[1]))
    tabs = sorted(set(re.findall(r"表5-\d+", full)), key=lambda x: int(x.split("-")[1]))
    rel_targets = {rel.get("Id"): rel.get("Target") for rel in rels.findall("pr:Relationship", NS)}
    blips = [b.get(qn("r:embed")) for b in root.findall(".//a:blip", NS)]
    missing_rel = [rid for rid in blips if rid not in rel_targets]
    missing_target = []
    blank_or_missing_media = []
    for rid in blips:
        target = rel_targets.get(rid)
        if target:
            n = "word/" + target
            if n not in names:
                missing_target.append((rid, target))
            elif len((ROOT / "_unused").name) >= 0:
                pass
    risks = [
        "Lite", "综上，综上", "当前 当前", "因此，因此", "误差降低26.4%", "在线时间降低80.1%",
        "保持可接受边界误差", "同时改善误差和时间", "DNN边界精度最优", "Dense-MC为真实边界",
        "DNN单次总运行时间更短", "Base-DNN直接用于5.6", "coverage", "覆盖范围可能有所扩大",
        "ETC", "NETP", "TODO", "待补充", "图X", "表X", "bp和采样/不采样用平均值",
        "神经网络想办法增强", "参数不行缩", "formal FAIL", "REFERENCE-UNSTABLE", "Probe", "Gate",
        "problem-assignment", "break-even reuse count", "每个 问题", "次数 的平均值", "跨 assignment",
        "误差与时间双重改善", "边界精度最优",
    ]
    risk_hits = {r: full.count(r) for r in risks if r in full}
    target_values = list(rel_targets.values())
    return {
        "docx_exists": docx.exists(),
        "document_xml_exists": "word/document.xml" in names,
        "media_count": len(media),
        "image_count": len(blips),
        "missing_image_relationships": missing_rel,
        "missing_image_targets": missing_target,
        "figure_numbers": figs,
        "table_numbers": tabs,
        "figures_continuous": figs == [f"图5-{i}" for i in range(1, 19)],
        "tables_continuous": tabs == [f"表5-{i}" for i in range(1, 9)],
        "sections_complete": all(f"5.{i} " in full for i in range(1, 10)),
        "risk_hits": risk_hits,
        "table_56_headers": table_56_headers(root),
        "table_56_has_vertical_borders": table_has_vertical_borders(root),
        "bubble_embedded": any("supplement_bubble" in (t or "") for t in target_values),
        "parallel_embedded": any("supplement_parallel" in (t or "") for t in target_values),
        "heatmap_embedded": any("supplement_heatmap" in (t or "") for t in target_values),
        "speedup_embedded": any("speedup" in (t or "") for t in target_values),
        "old_etc_netp_embedded": any("etc_netp" in (t or "").lower() for t in target_values),
        "fig8_log_bar_embedded": any("fig5_8_online_search_time_bar_log" in (t or "") for t in target_values),
        "fig9_text": "图5-10" in full and "真实物理模型调用次数" in full,
        "fig10_text": "图5-11" in full and "运行时间构成" in full,
        "fig11_text": "图5-12" in full and "Top-k" in full,
        "resource_figures_present": all(s in full for s in [
            "图5-16 边缘资源缩放下系统总时延与总能耗变化趋势",
            "图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势",
            "图5-18 边缘资源缩放下 QoS 满足率变化趋势",
        ]),
    }


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=False)
    QA.mkdir(parents=True, exist_ok=True)
    input_docx = find_latest_input()
    sources = choose_sources()
    unpacked = OUT / "_unpacked"
    shutil.unpack_archive(str(input_docx), str(unpacked), "zip")

    document_xml = unpacked / "word/document.xml"
    rels_xml = unpacked / "word/_rels/document.xml.rels"
    content_types_xml = unpacked / "[Content_Types].xml"
    root = ET.fromstring(document_xml.read_bytes())
    body = root.find("w:body", NS)
    rels_root = ET.fromstring(rels_xml.read_bytes())
    ct_root = ET.fromstring(content_types_xml.read_bytes())
    assert body is not None

    before_sections = section_texts(body)
    before_figs = re.findall(r"图5-\d+", "\n".join(before_sections.values()))
    before_unique_figs = sorted(set(before_figs), key=lambda x: int(x.split("-")[1]))
    before_tables = sorted(set(re.findall(r"表5-\d+", "\n".join(before_sections.values()))), key=lambda x: int(x.split("-")[1]))

    specs = [
        {
            "key": "bubble",
            "section": "5.4",
            "caption": "图5-XB SA-BLEA消融版本的HV、IGD与在线运行时间权衡",
            "explanation": "为进一步同时观察解集质量与在线运行时间之间的关系，图5-XB给出了不同消融版本在 HV、IGD 和在线运行时间上的综合对比。其中，HV 越高表示目标空间覆盖质量越好，IGD 越低表示解集越接近近似参考前沿，气泡大小表示在线运行时间。可以看出，完整 SA-BLEA 在 IGD 指标上保持较优表现，且在线时间处于较低水平。w/o BELHS 虽然取得较高 HV，但其 IGD 和在线运行时间均明显高于完整 SA-BLEA，说明单一 HV 指标优势没有同步转化为更好的前沿接近性和在线搜索效率。该结果进一步说明，BELHS 对保持前沿逼近质量和控制在线开销具有积极作用。",
            "title": "SA-BLEA消融版本的HV、IGD与在线运行时间权衡",
        },
        {
            "key": "parallel",
            "section": "5.7",
            "caption": "图5-XP 代表性非支配解多指标平行坐标对比",
            "explanation": "图5-XP进一步从多指标角度展示了低时延、低能耗和折中三类代表性方案之间的差异。由于三类方案在总时延、总能耗、本地执行比例和边缘卸载比例等指标上具有不同取值，平行坐标图能够更直观地展示不同偏好方案的综合特征。可以看出，低时延方案在响应时间方面更具优势，但其能耗相对较高；低能耗方案则体现出更强的能耗节约倾向；折中方案在时延和能耗之间保持较均衡水平。该结果说明，SA-BLEA 输出的非支配解集能够为不同工程偏好的调度需求提供可解释选择。",
            "title": "代表性非支配解多指标平行坐标对比",
        },
        {
            "key": "heatmap",
            "section": "5.7",
            "caption": "图5-XH 代表性方案的任务执行位置分配热力图",
            "explanation": "图5-XH展示了三类代表性方案在任务执行位置上的分配差异。不同方案对应的本地执行和边缘卸载结构并不完全相同，说明多目标优化不仅改变时延和能耗指标，也会影响具体任务的执行位置选择。结合表5-7可以看出，低时延、低能耗和折中方案分别对应不同的资源使用偏好，体现了所提方法在工程调度层面的可解释性。",
            "title": "代表性方案的任务执行位置分配热力图",
        },
    ]

    ensure_png_content_type(ct_root)
    inserted = insert_figure_blocks(body, rels_root, specs, sources, unpacked, max_doc_pr_id(root))
    renumber_map = renumber_figures(root)
    forbidden_phrase_changes = clean_forbidden_phrases(root)

    document_xml.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    rels_xml.write_bytes(ET.tostring(rels_root, encoding="utf-8", xml_declaration=True))
    content_types_xml.write_bytes(ET.tostring(ct_root, encoding="utf-8", xml_declaration=True))

    if OUT_DOCX.exists():
        OUT_DOCX.unlink()
    shutil.make_archive(str(OUT_DOCX.with_suffix("")), "zip", unpacked)
    OUT_DOCX.with_suffix(".zip").rename(OUT_DOCX)
    shutil.rmtree(unpacked)

    qa = collect_docx_qa(OUT_DOCX)
    write_json(QA / "docx_integrity_check.json", qa)
    write_json(QA / "image_relationship_check.json", {
        "missing_image_relationships": qa["missing_image_relationships"],
        "missing_image_targets": qa["missing_image_targets"],
        "media_count": qa["media_count"],
        "image_count": qa["image_count"],
    })

    after_full = ""
    with zipfile.ZipFile(OUT_DOCX, "r") as z:
        after_root = ET.fromstring(z.read("word/document.xml"))
        after_body = after_root.find("w:body", NS)
        after_sections = section_texts(after_body)
        after_full = "\n".join(after_sections.values())

    completeness_lines = [
        "# 补充实验图文完整性审计\n",
        f"- 输入Word：`{input_docx.relative_to(ROOT).as_posix()}`",
        "",
    ]
    completeness = {
        "5.2": ("表5-1、表5-2、代理误差CDF图两张", "完整，不新增图"),
        "5.3": ("表5-3、HV收敛曲线、IGD收敛曲线", "完整，不新增图"),
        "5.4": ("表5-4、HV/IGD对比图、在线运行时间与调用次数图", "新增HV-IGD-在线运行时间权衡气泡图"),
        "5.5": ("表5-5、Det-NSGA-II与SA-BLEA事后CVR对比图", "完整，不新增图"),
        "5.6": ("表5-6、在线搜索时间、物理调用次数、运行时间构成、Top-k保留图", "完整，不新增图；speedup图不进入正文"),
        "5.7": ("表5-7、代表性方案时延-能耗分布图", "新增多指标平行坐标图和任务执行位置分配热力图"),
        "5.8": ("表5-8、时延/能耗趋势图、卸载比例趋势图、QoS满足率趋势图", "完整，不新增图"),
    }
    for sec, (existing, decision) in completeness.items():
        completeness_lines += [f"## {sec}", f"- 当前已有：{existing}", f"- 处理结论：{decision}", ""]
    (REPORTS / "supplement_completeness_audit.md").write_text("\n".join(completeness_lines), encoding="utf-8")

    inserted_mapping = [
        ("图5-7", "5.4", specs[0]["title"], sources["bubble"]),
        ("图5-14", "5.7", specs[1]["title"], sources["parallel"]),
        ("图5-15", "5.7", specs[2]["title"], sources["heatmap"]),
    ]
    (REPORTS / "inserted_figures_source_mapping.md").write_text(
        "# 新增正文图源文件映射\n\n"
        + "\n".join(
            f"- {num}：{title}；章节：{sec}；源文件：`{src.relative_to(ROOT).as_posix()}`；进入正文：是；需人工视觉检查：是"
            for num, sec, title, src in inserted_mapping
        ),
        encoding="utf-8",
    )
    (REPORTS / "supplement_integration_report.md").write_text(
        "# 补充实验图文整合报告\n\n"
        f"1. 输入Word：`{input_docx.relative_to(ROOT).as_posix()}`\n"
        f"2. 输出Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        f"3. 5.4新增图：图5-7，源文件 `{sources['bubble'].relative_to(ROOT).as_posix()}`。\n"
        f"4. 5.7新增图：图5-14、图5-15，源文件 `{sources['parallel'].relative_to(ROOT).as_posix()}`、`{sources['heatmap'].relative_to(ROOT).as_posix()}`。\n"
        "5. 5.8未新增图，原因是正文已有三张资源缩放主图。\n"
        "6. 未运行新实验：是。\n"
        "7. 未修改正式数据：是。\n"
        "8. 5.6效率型结论保持：是。\n",
        encoding="utf-8",
    )
    appendix = [
        ("speedup 图", "outputs/08_misc/sablea_56_online_time_figure_refine_20260721_222201/figures/fig_5_6_online_search_time_speedup_vs_physical.png", "备选，不进正文"),
        ("Dense reference stability 图", "outputs/08_misc/sablea_56_efficiency_finalization_20260721_192944/figures/appendix_dense_reference_convergence.png", "附录候选"),
        ("5.7 雷达图", "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/04_appendix_candidates/png/fig_5_7_representative_radar_bilingual.png", "附录候选"),
        ("5.8 单独 delay 图", "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/04_appendix_candidates/png/fig_5_8_resource_delay_bilingual.png", "附录候选"),
        ("5.8 单独 energy 图", "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/04_appendix_candidates/png/fig_5_8_resource_energy_bilingual.png", "附录候选"),
        ("5.6 ETC/NETP 图", "outputs/08_misc/beautified_sablea_ch5_figures_bilingual_20260721_155948/01_main_figures_png/fig_5_6_boundary_etc_netp_bilingual.png", "禁止进入当前正文主线"),
    ]
    (REPORTS / "appendix_candidate_figures.md").write_text(
        "# 附录或汇报备选图\n\n"
        + "\n".join(f"- {name}：`{path}`；处理：{note}" for name, path, note in appendix),
        encoding="utf-8",
    )
    (REPORTS / "figure_number_renumbering_report.md").write_text(
        "# 图编号重排报告\n\n"
        f"- 插入前图号：{', '.join(before_unique_figs)}\n"
        f"- 插入后图号：{', '.join(qa['figure_numbers'])}\n\n"
        "## 映射\n"
        + "\n".join(f"- {old} -> {new}" for old, new in sorted(renumber_map.items()))
        + "\n\n- 正文引用同步：已按映射批量更新。\n",
        encoding="utf-8",
    )
    (REPORTS / "chapter5_structure_after_supplement.md").write_text(
        "# 补充整合后第五章结构\n\n"
        f"- 章节完整性：{'完整' if qa['sections_complete'] else '不完整'}\n"
        f"- 图编号：{', '.join(qa['figure_numbers'])}\n"
        f"- 表编号：{', '.join(qa['table_numbers'])}\n"
        "- 新增正文图：图5-7、图5-14、图5-15。\n"
        "- 5.8正文图已完整，本轮未新增。\n",
        encoding="utf-8",
    )
    (REPORTS / "risk_terms_after_supplement.md").write_text(
        "# 补充整合后风险词搜索\n\n"
        + ("Word正文风险词为 0 处。\n" if not qa["risk_hits"] else "发现风险词：\n" + "\n".join(f"- {k}: {v}" for k, v in qa["risk_hits"].items())),
        encoding="utf-8",
    )
    (REPORTS / "manual_visual_qa_checklist.md").write_text(
        "# 人工页面级视觉QA清单\n\n"
        "当前环境未完成页面级视觉QA，原因是当前环境缺少可用的 Word/LibreOffice 渲染依赖。请人工打开 Word 后检查：\n\n"
        "1. 新增5.4气泡图是否清晰；\n"
        "2. 新增5.7平行坐标图是否清晰；\n"
        "3. 新增5.7热力图是否清晰；\n"
        "4. 表5-6是否超页宽；\n"
        "5. 5.6各图是否居中；\n"
        "6. 5.8三张资源缩放图是否清晰；\n"
        "7. 新增图片是否跨页或被裁切；\n"
        "8. 图题是否紧跟图片；\n"
        "9. 5.7开头是否正常；\n"
        "10. 5.8开头是否正常；\n"
        "11. 是否有空白页；\n"
        "12. 是否有异常大段空白；\n"
        "13. Word中的目录、图目录和表目录是否需要更新。\n",
        encoding="utf-8",
    )

    checks = [
        ("new_docx_generated", OUT_DOCX.exists(), str(OUT_DOCX)),
        ("5_4_bubble_inserted", qa["bubble_embedded"], "图5-7"),
        ("5_7_parallel_inserted", qa["parallel_embedded"], "图5-14"),
        ("5_7_heatmap_inserted", qa["heatmap_embedded"], "图5-15"),
        ("5_8_no_new_needed", qa["resource_figures_present"], "图5-16至图5-18存在"),
        ("figures_continuous", qa["figures_continuous"], ",".join(qa["figure_numbers"])),
        ("tables_continuous", qa["tables_continuous"], ",".join(qa["table_numbers"])),
        ("risk_terms_zero", not qa["risk_hits"], json.dumps(qa["risk_hits"], ensure_ascii=False)),
        ("image_relationships", not qa["missing_image_relationships"] and not qa["missing_image_targets"], "no missing rels/targets"),
        ("5_6_efficiency_kept", qa["fig8_log_bar_embedded"] and not qa["speedup_embedded"] and not qa["old_etc_netp_embedded"], "log fig kept, speedup/ETC not embedded"),
        ("render_visual_qa", False, "Word/LibreOffice renderer unavailable; manual checklist generated"),
    ]
    with (QA / "final_supplement_integration_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["check_item", "status", "notes"])
        for item, ok, notes in checks:
            writer.writerow([item, "PASS" if ok else "WARN" if item == "render_visual_qa" else "FAIL", notes])

    (OUT / "README.md").write_text(
        "# SA-BLEA 第五章补充实验图文完整整合候选稿\n\n"
        "- 本轮只读取已有图和已有Word，未运行新实验，未修改正式CSV数据。\n"
        "- 新增正文图：5.4 HV-IGD-在线运行时间权衡气泡图；5.7 平行坐标图；5.7 任务执行位置热力图。\n"
        "- 5.8正文主图已完整，未新增。\n"
        "- 页面级渲染QA因当前环境缺少可用Word/LibreOffice渲染依赖，需人工打开Word完成。\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(OUT), "output_docx": str(OUT_DOCX), "qa": qa}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
