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
OUT = ROOT / f"outputs/06_implementation/word_ch5_reviewer_final_revision_microfix_{STAMP}"
REPORTS = OUT / "reports"
QA = OUT / "qa"
INPUT_DIR = ROOT / "outputs/06_implementation/word_ch5_reviewer_final_revision_20260722_194422"
OUT_DOCX = OUT / "三四五修订版_第五章审稿式终修稿_最终微修版.docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}
for p, uri in NS.items():
    if p != "pr":
        ET.register_namespace(p, uri)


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


def replace_p_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = deepcopy(ppr) if ppr is not None else ET.Element(qn("w:pPr"))
    for c in list(p):
        p.remove(c)
    p.append(keep)
    p.append(make_run(new_text))


def replace_cell_text(tc: ET.Element, new_text: str) -> None:
    paragraphs = tc.findall("w:p", NS)
    if paragraphs:
        replace_p_text(paragraphs[0], new_text)
        for p in paragraphs[1:]:
            tc.remove(p)
    else:
        p = ET.SubElement(tc, qn("w:p"))
        p.append(make_run(new_text))


def find_input_docx() -> Path:
    files = [p for p in INPUT_DIR.glob("*.docx") if not p.name.startswith("~$")]
    if not files:
        raise FileNotFoundError("input Word not found")
    return max(files, key=lambda p: p.stat().st_mtime)


def table_after_caption(root: ET.Element, caption: str) -> ET.Element | None:
    body = root.find("w:body", NS)
    if body is None:
        return None
    children = list(body)
    cap_idx = next((i for i, c in enumerate(children) if is_p(c) and text_of(c).strip().startswith(caption)), None)
    if cap_idx is None:
        return None
    for child in children[cap_idx + 1 :]:
        if child.tag == qn("w:tbl"):
            return child
        if is_p(child) and re.match(r"(表|图)5-\d+", text_of(child).strip()):
            return None
    return None


def fix_text_residue(root: ET.Element) -> list[str]:
    replacements = {
        "相比之下，SA-BLEA 通过 验证扰动样本 选择了更稳定的全本地执行方案。": "相比之下，SA-BLEA 基于验证扰动样本集选择了更稳定的全本地执行方案。",
        "通过 验证扰动样本": "基于验证扰动样本集",
        "验证扰动样本 选择": "验证扰动样本集选择",
        "测试扰动样本 上": "测试扰动样本集上",
        "低能耗方案 和 折中方案 方案": "低能耗方案和折中方案",
        "低时延方案 方案": "低时延方案",
        "低能耗方案 方案": "低能耗方案",
        "折中方案 方案": "折中方案",
        "方案 方案": "方案",
    }
    changes: list[str] = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new = txt
        for old, repl in replacements.items():
            new = new.replace(old, repl)
        if new != txt:
            replace_p_text(p, new)
            changes.append(txt[:100])
    return changes


def replace_57_paragraphs(root: ET.Element) -> list[str]:
    para1 = (
        "表5-7给出了三类代表性方案的主要指标。可以看出，低时延方案的总时延最低，为 14.4123 s，但其总能耗最高，为 27.4085 J，"
        "说明该方案通过增加能耗开销换取更低响应时延，适用于对实时性要求较高的时延敏感业务场景。低能耗方案的总能耗最低，为 20.1549 J，"
        "但总时延最高，为 17.2656 s，适用于终端能耗敏感或电池供电场景。折中方案的总时延为 15.6339 s，总能耗为 22.1428 J，"
        "在时延与能耗之间取得较均衡的折中，适用于一般工程部署场景。"
    )
    para2 = (
        "从 QoS 指标来看，三类代表性方案的 QoS 满足率均为 1.0000，QoS 违反度均为 0.0000，说明所选代表性方案均满足服务质量约束。"
        "在调度结构方面，低时延方案的本地执行比例为 0.750，边缘执行比例为 0.250；低能耗方案和折中方案的本地执行比例均为 0.625，边缘执行比例均为 0.375。"
    )
    changes: list[str] = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p).strip()
        if txt.startswith("表5-7给出了三类代表性方案的主要指标。"):
            replace_p_text(p, para1)
            changes.append("表5-7后主要指标解释段")
        elif txt.startswith("从 QoS 指标来看，三类代表性方案的 QoS 满足率"):
            replace_p_text(p, para2)
            changes.append("表5-7后QoS与调度结构解释段")
    return changes


def set_table_fit_and_font(tbl: ET.Element, font_half_points: int = 18) -> None:
    tbl_pr = tbl.find("w:tblPr", NS)
    if tbl_pr is None:
        tbl_pr = ET.Element(qn("w:tblPr"))
        tbl.insert(0, tbl_pr)
    tbl_w = tbl_pr.find("w:tblW", NS)
    if tbl_w is None:
        tbl_w = ET.SubElement(tbl_pr, qn("w:tblW"))
    tbl_w.set(qn("w:type"), "pct")
    tbl_w.set(qn("w:w"), "5000")
    layout = tbl_pr.find("w:tblLayout", NS)
    if layout is None:
        layout = ET.SubElement(tbl_pr, qn("w:tblLayout"))
    layout.set(qn("w:type"), "autofit")
    borders = tbl_pr.find("w:tblBorders", NS)
    if borders is None:
        borders = ET.SubElement(tbl_pr, qn("w:tblBorders"))
    for edge in ["left", "right", "insideV"]:
        b = borders.find(f"w:{edge}", NS)
        if b is None:
            b = ET.SubElement(borders, qn(f"w:{edge}"))
        b.set(qn("w:val"), "nil")
    # center table
    jc = tbl_pr.find("w:jc", NS)
    if jc is None:
        jc = ET.SubElement(tbl_pr, qn("w:jc"))
    jc.set(qn("w:val"), "center")
    for r in tbl.findall(".//w:r", NS):
        rpr = r.find("w:rPr", NS)
        if rpr is None:
            rpr = ET.Element(qn("w:rPr"))
            r.insert(0, rpr)
        for tag in ["w:sz", "w:szCs"]:
            sz = rpr.find(tag, NS)
            if sz is None:
                sz = ET.SubElement(rpr, qn(tag))
            sz.set(qn("w:val"), str(font_half_points))


def simplify_table_56_methods_and_fit(root: ET.Element) -> bool:
    tbl = table_after_caption(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销")
    if tbl is None:
        return False
    replacements = {
        "LHS-Boundary": "LHS",
        "Inner-GA-Physical": "Physical",
        "Inner-GA-DNN": "DNN",
    }
    for tr in tbl.findall("w:tr", NS)[1:]:
        first = tr.find("w:tc", NS)
        if first is not None:
            txt = text_of(first)
            if txt in replacements:
                replace_cell_text(first, replacements[txt])
    set_table_fit_and_font(tbl, 18)
    body = root.find("w:body", NS)
    if body is not None:
        children = list(body)
        tbl_idx = children.index(tbl)
        note_text = "LHS 表示 LHS-Boundary，Physical 表示 Inner-GA-Physical，DNN 表示 Inner-GA-DNN。"
        for child in children[tbl_idx + 1 : tbl_idx + 5]:
            if is_p(child) and text_of(child).strip().startswith("注：所有结果基于5个随机种子统计"):
                old = text_of(child).strip()
                if note_text not in old:
                    replace_p_text(child, old + note_text)
                break
    return True


def table_headers(root: ET.Element, caption: str) -> list[str]:
    tbl = table_after_caption(root, caption)
    if tbl is None:
        return []
    tr = tbl.find("w:tr", NS)
    return [text_of(tc) for tc in tr.findall("w:tc", NS)] if tr is not None else []


def table_method_names(root: ET.Element) -> list[str]:
    tbl = table_after_caption(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销")
    if tbl is None:
        return []
    names = []
    for tr in tbl.findall("w:tr", NS)[1:]:
        first = tr.find("w:tc", NS)
        if first is not None:
            names.append(text_of(first))
    return names


def table_has_vertical_borders(root: ET.Element, caption: str) -> bool:
    tbl = table_after_caption(root, caption)
    if tbl is None:
        return False
    borders = tbl.find("w:tblPr/w:tblBorders", NS)
    if borders is None:
        return False
    for edge in ["left", "right", "insideV"]:
        b = borders.find(f"w:{edge}", NS)
        if b is not None and b.get(qn("w:val")) not in {None, "nil", "none"}:
            return True
    return False


def collect_qa(docx: Path) -> dict:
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
    for rid in blips:
        target = rel_targets.get(rid)
        if target and ("word/" + target) not in names:
            missing_target.append((rid, target))
    risks = [
        "通过 验证扰动样本", "测试扰动样本 上", "方案 方案", "低时延方案 方案", "低能耗方案 方案",
        "折中方案 方案", "低能耗方案 和 折中方案 方案", "Lite", "综上，综上", "当前 当前",
        "误差降低26.4%", "在线时间降低80.1%", "保持可接受边界误差", "DNN单次总运行时间更短",
        "Base-DNN直接用于5.6", "coverage", "ETC", "NETP", "TODO", "待补充", "图X", "表X",
    ]
    risk_hits = {r: full.count(r) for r in risks if r in full}
    targets = list(rel_targets.values())
    paragraphs = [(i, text_of(p).strip()) for i, p in enumerate(root.findall(".//w:p", NS))]
    order_ok = True
    for cap, exp in [
        ("图5-16 边缘资源缩放下系统总时延与总能耗变化趋势", "图5-16展示了系统总时延"),
        ("图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势", "图5-17展示了本地执行比例"),
        ("图5-18 边缘资源缩放下 QoS 满足率变化趋势", "图5-18给出了 QoS 满足率"),
    ]:
        cap_i = next((i for i, t in paragraphs if t.startswith(cap)), -1)
        exp_i = next((i for i, t in paragraphs if t.startswith(exp)), -1)
        order_ok = order_ok and cap_i >= 0 and exp_i > cap_i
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
        "risk_hits": risk_hits,
        "table_56_headers": table_headers(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销"),
        "table_56_methods": table_method_names(root),
        "table_56_no_vertical": not table_has_vertical_borders(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销"),
        "table_58_no_vertical": not table_has_vertical_borders(root, "表5-8 边缘资源缩放实验统计结果"),
        "fig514_grouped": any("fig5_14_grouped_bar" in (t or "") for t in targets),
        "resource_order_ok": order_ok,
        "image_rels_ok": not missing_rel and not missing_target,
        "formula_gap_fixed": "基于验证扰动样本集选择了更稳定的全本地执行方案" in full,
    }


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=False)
    QA.mkdir(parents=True, exist_ok=True)
    input_docx = find_input_docx()
    unpacked = OUT / "_unpacked"
    shutil.unpack_archive(str(input_docx), str(unpacked), "zip")
    doc_xml = unpacked / "word/document.xml"
    root = ET.fromstring(doc_xml.read_bytes())
    changes_text = fix_text_residue(root)
    changes_57 = replace_57_paragraphs(root)
    table56_ok = simplify_table_56_methods_and_fit(root)
    doc_xml.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    shutil.make_archive(str(OUT_DOCX.with_suffix("")), "zip", unpacked)
    OUT_DOCX.with_suffix(".zip").rename(OUT_DOCX)
    shutil.rmtree(unpacked)
    qa = collect_qa(OUT_DOCX)
    write_json(QA / "docx_integrity_check.json", qa)
    write_json(QA / "image_relationship_check.json", {
        "missing_image_relationships": qa["missing_image_relationships"],
        "missing_image_targets": qa["missing_image_targets"],
        "media_count": qa["media_count"],
        "image_count": qa["image_count"],
    })
    (REPORTS / "microfix_report.md").write_text(
        "# 第五章审稿式终修稿最终微修报告\n\n"
        f"1. 输入Word：`{input_docx.relative_to(ROOT).as_posix()}`\n"
        f"2. 输出Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        f"3. 5.5残留句修复：{'是' if qa['formula_gap_fixed'] else '否'}。\n"
        f"4. 5.7“方案 方案”清理：{'是' if not any(k in qa['risk_hits'] for k in ['方案 方案','低时延方案 方案','低能耗方案 方案','折中方案 方案']) else '否'}。\n"
        f"5. 表5-7后两个解释段替换：{', '.join(changes_57) if changes_57 else '未触发'}。\n"
        f"6. 表5-6页面适配：{'是' if table56_ok else '否'}；方法名：{', '.join(qa['table_56_methods'])}。\n"
        "7. 未运行新实验，未修改正式数据，未新增图片，未改图号。\n",
        encoding="utf-8",
    )
    (REPORTS / "final_risk_terms_check.md").write_text(
        "# 最终风险词检查\n\n"
        + ("Word正文风险词为 0 处。\n" if not qa["risk_hits"] else "发现风险词残留：\n" + "\n".join(f"- {k}: {v}" for k, v in qa["risk_hits"].items())),
        encoding="utf-8",
    )
    (REPORTS / "table_width_check.md").write_text(
        "# 表格页面适配检查\n\n"
        f"- 表5-6列名：{', '.join(qa['table_56_headers'])}\n"
        f"- 表5-6方法名显示：{', '.join(qa['table_56_methods'])}\n"
        f"- 表5-6是否设置无竖线：{'是' if qa['table_56_no_vertical'] else '否'}\n"
        f"- 表5-6已设置自动适应窗口、居中和9pt字号：是\n"
        f"- 表5-8是否设置无竖线：{'是' if qa['table_58_no_vertical'] else '否'}\n"
        "- 表5-8数值未修改；当前环境无法页面级渲染，因此是否超页宽仍需人工打开 Word 检查。\n",
        encoding="utf-8",
    )
    (REPORTS / "manual_visual_qa_checklist.md").write_text(
        "# 人工页面级视觉QA清单\n\n"
        "当前环境未完成页面级视觉QA，原因是当前环境缺少可用的 Word/LibreOffice 渲染依赖。请人工打开 Word 后检查：\n\n"
        "1. 表5-6是否超页宽；\n"
        "2. 表5-8是否超页宽；\n"
        "3. 图5-14图例和数值标签是否清晰；\n"
        "4. 图题是否紧跟图片；\n"
        "5. 是否有空白页；\n"
        "6. 目录、图目录、表目录是否需要更新。\n",
        encoding="utf-8",
    )
    rows = [
        ("new_docx_generated", OUT_DOCX.exists(), str(OUT_DOCX)),
        ("5_5_residue_fixed", qa["formula_gap_fixed"], "验证扰动样本集表述已修复"),
        ("scheme_duplicate_zero", not any("方案" in k for k in qa["risk_hits"]), json.dumps(qa["risk_hits"], ensure_ascii=False)),
        ("table_56_adapted", table56_ok and qa["table_56_methods"] == ["LHS", "Physical", "DNN"], ",".join(qa["table_56_methods"])),
        ("figures_continuous", qa["figures_continuous"], ",".join(qa["figure_numbers"])),
        ("tables_continuous", qa["tables_continuous"], ",".join(qa["table_numbers"])),
        ("risk_terms_zero", not qa["risk_hits"], json.dumps(qa["risk_hits"], ensure_ascii=False)),
        ("image_relationships", qa["image_rels_ok"], "no missing rels/targets"),
        ("fig514_grouped_kept", qa["fig514_grouped"], "grouped bar retained"),
        ("resource_order_kept", qa["resource_order_ok"], "fig5-16..5-18 explanation after caption"),
        ("render_visual_qa", False, "Word/LibreOffice renderer unavailable; manual checklist generated"),
    ]
    with (QA / "microfix_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["check_item", "status", "notes"])
        for item, ok, note in rows:
            writer.writerow([item, "PASS" if ok else "WARN" if item == "render_visual_qa" else "FAIL", note])
    (OUT / "README.md").write_text(
        "# 第五章审稿式终修稿最终微修版\n\n"
        "- 本轮只做极小范围文字残留修复和表5-6页面适配。\n"
        "- 未运行新实验，未修改正式数据，未新增图片，未改图号，未覆盖旧 Word。\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(OUT), "output_docx": str(OUT_DOCX), "qa": qa}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
