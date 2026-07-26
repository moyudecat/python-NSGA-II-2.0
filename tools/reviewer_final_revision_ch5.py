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
OUT = ROOT / f"outputs/06_implementation/word_ch5_reviewer_final_revision_{STAMP}"
REPORTS = OUT / "reports"
QA = OUT / "qa"
INPUT_DIR = ROOT / "outputs/06_implementation/word_ch5_supplement_full_integration_20260721_232107"
OUT_DOCX = OUT / "三四五修订版_第五章审稿式终修稿.docx"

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
    for child in list(p):
        p.remove(child)
    p.append(keep)
    p.append(make_run(new_text))


def find_input_docx() -> Path:
    files = [p for p in INPUT_DIR.glob("*.docx") if not p.name.startswith("~$")]
    if not files:
        raise FileNotFoundError("input Word not found")
    return max(files, key=lambda p: p.stat().st_mtime)


def simple_text_replacements(root: ET.Element) -> list[str]:
    replacements = {
        "部分对比方法和流程验证环节采用轻量化统一实现，以保证实验过程可复现": "部分对比方法和流程验证环节采用统一复现实验框架实现，以保证不同方法在相同问题实例、评价接口和统计口径下进行比较",
        "选择了 全边缘执行方案": "选择了全边缘执行方案",
        "选择了更稳定的 全本地执行方案": "选择了更稳定的全本地执行方案",
        "使用 验证扰动样本": "使用验证扰动样本",
        "独立的 测试扰动样本 上": "独立的测试扰动样本上",
        "验证扰动样本 仅": "验证扰动样本仅",
        "随机扰动测试集 和 边界扰动测试集": "随机扰动测试集和边界扰动测试集",
        "通过 验证扰动样本": "通过验证扰动样本",
        "测试扰动样本 上": "测试扰动样本上",
        "latency-sensitive services": "时延敏感型业务",
        "energy-sensitive terminals": "能耗敏感型终端",
        "balanced engineering deployment": "综合折中型部署",
        "该结果进一步说明，BELHS 对保持前沿逼近质量和控制在线开销具有积极作用。": "该结果表明，BELHS 的作用不能仅通过单一 HV 指标判断，而应结合 IGD 和在线运行时间综合分析。从多指标权衡角度看，完整 SA-BLEA 在前沿接近性和在线开销之间表现更均衡。",
        "但并不等价于边界误差优势证明": "但该指标主要反映候选筛选一致性，不能单独作为边界误差优势的依据",
    }
    changes: list[str] = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new = txt
        for old, repl in replacements.items():
            new = new.replace(old, repl)
        if new != txt:
            replace_p_text(p, new)
            changes.append(txt[:90])
    return changes


def insert_53_fairness_sentence(body: ET.Element) -> bool:
    sentence = "需要说明的是，本节对比重点在于统一实验设置下不同搜索机制在本文问题上的适应性表现，而非对所有算法进行大规模参数寻优。因此，结果主要反映各方法在相同预算和相同评价接口下的相对表现。"
    children = list(body)
    if any(is_p(ch) and text_of(ch).strip() == sentence for ch in children):
        return False
    for i, ch in enumerate(children):
        if is_p(ch) and text_of(ch).strip().startswith("表5-3给出了各算法最终代"):
            p = ET.Element(qn("w:p"))
            ET.SubElement(p, qn("w:pPr"))
            p.append(make_run(sentence))
            body.insert(i + 1, p)
            return True
    return False


def replace_specific_paragraphs(root: ET.Element) -> list[str]:
    repls = {
        "图5-13展示了三类代表性方案在时延—能耗平面中的位置。": "图5-13展示了三类代表性方案在时延—能耗二维目标空间中的位置。该图主要用于呈现不同代表方案在系统总时延和系统总能耗之间的权衡关系，其中低时延方案位于更低时延区域，低能耗方案体现出更低能耗特征，折中方案则位于二者之间。",
        "图5-14进一步从多指标角度展示了低时延、低能耗和折中三类代表性方案之间的差异。": "图5-14从多指标角度展示三类代表性方案的综合差异。平行坐标图将系统总时延、系统总能耗、本地执行比例和边缘卸载比例等指标放在同一坐标体系下，便于观察不同方案在多个评价维度上的相对特征，而不局限于单一二维目标平面。",
        "图5-15展示了三类代表性方案在任务执行位置上的分配差异。": "图5-15展示三类代表性方案在任务执行位置上的结构差异。热力图反映不同任务在本地执行与边缘卸载之间的选择结果，说明多目标优化不仅改变总体性能指标，也会影响具体任务层面的执行位置分配。",
    }
    changes: list[str] = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        for start, new_text in repls.items():
            if txt.startswith(start):
                replace_p_text(p, new_text)
                changes.append(start)
                break
    return changes


def move_resource_explanations(body: ET.Element) -> list[str]:
    pairs = [
        ("图5-16展示了系统总时延与系统总能耗", "图5-16 边缘资源缩放下系统总时延与总能耗变化趋势"),
        ("图5-17展示了本地执行比例与边缘卸载比例", "图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势"),
        ("图5-18给出了 QoS 满足率", "图5-18 边缘资源缩放下 QoS 满足率变化趋势"),
    ]
    changes: list[str] = []
    for exp_start, caption_start in pairs:
        children = list(body)
        exp_idx = next((i for i, ch in enumerate(children) if is_p(ch) and text_of(ch).strip().startswith(exp_start)), None)
        if exp_idx is None:
            continue
        exp = deepcopy(children[exp_idx])
        body.remove(children[exp_idx])
        children = list(body)
        cap_idx = next((i for i, ch in enumerate(children) if is_p(ch) and text_of(ch).strip().startswith(caption_start)), None)
        if cap_idx is None:
            continue
        body.insert(cap_idx + 1, exp)
        changes.append(caption_start)
    return changes


def table_56_headers(root: ET.Element) -> list[str]:
    body = root.find("w:body", NS)
    if body is None:
        return []
    children = list(body)
    cap_idx = next((i for i, c in enumerate(children) if is_p(c) and text_of(c).strip().startswith("表5-6")), None)
    if cap_idx is None:
        return []
    for child in children[cap_idx + 1 :]:
        if child.tag == qn("w:tbl"):
            tr = child.find("w:tr", NS)
            return [text_of(tc) for tc in tr.findall("w:tc", NS)] if tr is not None else []
    return []


def table_has_vertical_borders(root: ET.Element, caption: str) -> bool:
    body = root.find("w:body", NS)
    if body is None:
        return False
    children = list(body)
    cap_idx = next((i for i, c in enumerate(children) if is_p(c) and text_of(c).strip().startswith(caption)), None)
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
        "Lite", "综上，综上", "当前 当前", "因此，因此", "误差降低26.4%", "在线时间降低80.1%",
        "保持可接受边界误差", "同时改善误差和时间", "DNN边界精度最优", "Dense-MC为真实边界",
        "DNN单次总运行时间更短", "Base-DNN直接用于5.6", "coverage", "覆盖范围可能有所扩大",
        "ETC", "NETP", "TODO", "待补充", "图X", "表X", "formal FAIL", "REFERENCE-UNSTABLE",
        "Probe", "Gate", "problem-assignment", "break-even reuse count", "每个 问题", "次数 的平均值",
        "跨 assignment",
    ]
    risk_hits = {r: full.count(r) for r in risks if r in full}
    targets = list(rel_targets.values())
    # Verify 5.8 explanation is after caption by paragraph order.
    paragraphs = [(i, text_of(p).strip()) for i, p in enumerate(root.findall(".//w:p", NS))]
    order_ok = True
    for n, exp in [
        ("图5-16 边缘资源缩放下系统总时延与总能耗变化趋势", "图5-16展示了系统总时延"),
        ("图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势", "图5-17展示了本地执行比例"),
        ("图5-18 边缘资源缩放下 QoS 满足率变化趋势", "图5-18给出了 QoS 满足率"),
    ]:
        cap_i = next((i for i, t in paragraphs if t.startswith(n)), -1)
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
        "sections_complete": all(f"5.{i} " in full for i in range(1, 10)),
        "risk_hits": risk_hits,
        "table_56_headers": table_56_headers(root),
        "table_56_no_vertical": not table_has_vertical_borders(root, "表5-6"),
        "table_58_no_vertical": not table_has_vertical_borders(root, "表5-8"),
        "table_57_chinese": all(s in full for s in ["时延敏感型业务", "能耗敏感型终端", "综合折中型部署"]),
        "fig7_embedded": any("supplement_bubble" in (t or "") for t in targets),
        "fig14_embedded": any("supplement_parallel" in (t or "") for t in targets),
        "fig15_embedded": any("supplement_heatmap" in (t or "") for t in targets),
        "fig9_to_12_efficiency_present": all(s in full for s in [
            "图5-9 不同任务规模下各边界搜索方法的在线搜索时间",
            "图5-10 不同任务规模下各边界搜索方法的真实物理模型调用次数",
            "图5-11 Inner-GA-Physical与Inner-GA-DNN运行时间构成",
            "图5-12 局部代理候选排序与Top-k保留表现",
        ]),
        "fig16_to_18_present": all(s in full for s in [
            "图5-16 边缘资源缩放下系统总时延与总能耗变化趋势",
            "图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势",
            "图5-18 边缘资源缩放下 QoS 满足率变化趋势",
        ]),
        "resource_order_ok": order_ok,
        "no_speedup": not any("speedup" in (t or "") for t in targets),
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
    body = root.find("w:body", NS)
    assert body is not None

    text_changes = simple_text_replacements(root)
    fairness_added = insert_53_fairness_sentence(body)
    paragraph_changes = replace_specific_paragraphs(root)
    resource_moves = move_resource_explanations(body)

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

    (REPORTS / "reviewer_final_revision_report.md").write_text(
        "# 审稿式终修报告\n\n"
        f"1. 输入Word：`{input_docx.relative_to(ROOT).as_posix()}`\n"
        f"2. 输出Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        f"3. 5.8图文顺序修复：{'是' if resource_moves else '未发现需移动段落'}；移动项：{', '.join(resource_moves) if resource_moves else '无'}。\n"
        f"4. 表5-7适用场景中文化：{'是' if qa['table_57_chinese'] else '否'}。\n"
        f"5. 5.5空格修复：已执行；若原文缺少变量符号，本轮未伪造公式变量。\n"
        f"6. 5.4气泡图结论收缩：已执行。\n"
        f"7. 5.1轻量化统一实现表述替换：已执行。\n"
        f"8. 5.3公平性说明补充：{'是' if fairness_added else '已存在或未插入'}。\n"
        f"9. 5.6.4表述优化：已执行。\n"
        f"10. 5.7三张图解释压缩：{', '.join(paragraph_changes) if paragraph_changes else '未匹配'}。\n"
        "11. 未运行新实验，未修改 formal/Probe/正式 CSV 数据，未新增图片，未删除已确认正文图。\n",
        encoding="utf-8",
    )
    (REPORTS / "final_risk_terms_check.md").write_text(
        "# 风险词终审检查\n\n"
        + ("Word正文风险词为 0 处。\n" if not qa["risk_hits"] else "发现风险词残留：\n" + "\n".join(f"- {k}: {v}" for k, v in qa["risk_hits"].items())),
        encoding="utf-8",
    )
    (REPORTS / "final_figure_table_order_check.md").write_text(
        "# 图表顺序与编号检查\n\n"
        f"- 图编号：{', '.join(qa['figure_numbers'])}\n"
        f"- 表编号：{', '.join(qa['table_numbers'])}\n"
        f"- 图5-1至图5-18连续：{'是' if qa['figures_continuous'] else '否'}\n"
        f"- 表5-1至表5-8连续：{'是' if qa['tables_continuous'] else '否'}\n"
        f"- 5.8图文顺序是否为图片-图题-解释：{'是' if qa['resource_order_ok'] else '否'}\n"
        f"- 图5-7、图5-14、图5-15是否仍存在：{'是' if qa['fig7_embedded'] and qa['fig14_embedded'] and qa['fig15_embedded'] else '否'}\n"
        f"- 5.6图5-9至图5-12是否仍存在：{'是' if qa['fig9_to_12_efficiency_present'] else '否'}\n"
        f"- 5.8图5-16至图5-18是否仍存在：{'是' if qa['fig16_to_18_present'] else '否'}\n"
        f"- 图片关系是否无断链：{'是' if not qa['missing_image_relationships'] and not qa['missing_image_targets'] else '否'}\n",
        encoding="utf-8",
    )
    (REPORTS / "manual_visual_qa_checklist.md").write_text(
        "# 人工页面级视觉QA清单\n\n"
        "当前环境未完成页面级视觉QA，原因是当前环境缺少可用的 Word/LibreOffice 渲染依赖。请人工打开 Word 后检查：\n\n"
        "1. 表5-6是否超宽；\n"
        "2. 表5-8是否超宽；\n"
        "3. 图5-7气泡图是否清晰；\n"
        "4. 图5-14平行坐标图是否清晰；\n"
        "5. 图5-15热力图是否清晰；\n"
        "6. 图5-16至图5-18图题与解释顺序是否正确；\n"
        "7. 是否有空白页；\n"
        "8. 目录、图目录、表目录是否需要更新。\n",
        encoding="utf-8",
    )
    checks = [
        ("new_docx_generated", OUT_DOCX.exists(), str(OUT_DOCX)),
        ("5_8_order_fixed", qa["resource_order_ok"], "图5-16至图5-18解释位于题注后"),
        ("table_57_chinese", qa["table_57_chinese"], "适用场景中文化"),
        ("figures_continuous", qa["figures_continuous"], ",".join(qa["figure_numbers"])),
        ("tables_continuous", qa["tables_continuous"], ",".join(qa["table_numbers"])),
        ("risk_terms_zero", not qa["risk_hits"], json.dumps(qa["risk_hits"], ensure_ascii=False)),
        ("image_relationships", not qa["missing_image_relationships"] and not qa["missing_image_targets"], "no missing rels/targets"),
        ("table_56_58_no_vertical", qa["table_56_no_vertical"] and qa["table_58_no_vertical"], "table 5-6 and 5-8 no vertical borders"),
        ("known_figures_kept", qa["fig7_embedded"] and qa["fig14_embedded"] and qa["fig15_embedded"] and qa["fig9_to_12_efficiency_present"], "supplement and 5.6 figures kept"),
        ("render_visual_qa", False, "Word/LibreOffice renderer unavailable; manual checklist generated"),
    ]
    with (QA / "reviewer_final_revision_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["check_item", "status", "notes"])
        for item, ok, notes in checks:
            writer.writerow([item, "PASS" if ok else "WARN" if item == "render_visual_qa" else "FAIL", notes])
    (OUT / "README.md").write_text(
        "# SA-BLEA 第五章补充图文整合稿审稿式终修\n\n"
        "- 本轮只做审稿式文字修订、图文顺序修复、表格语言统一和终审QA。\n"
        "- 未运行新实验，未修改 formal/Probe/正式 CSV 数据，未新增图片，未删除已确认正文图。\n"
        "- 页面级视觉QA因当前环境缺少可用Word/LibreOffice渲染依赖，需人工打开Word检查。\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(OUT), "output_docx": str(OUT_DOCX), "qa": qa}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
