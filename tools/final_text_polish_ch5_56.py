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
OUT = ROOT / f"outputs/06_implementation/word_ch5_final_text_polish_{STAMP}"
REPORTS = OUT / "reports"
QA = OUT / "qa"
OUT_DOCX = OUT / "三四五修订版_第五章终审候选稿_文字细节清理版.docx"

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


def find_latest_input() -> Path:
    candidates = []
    for d in (ROOT / "outputs/06_implementation").glob("word_ch5_56_efficiency_final_polish_*"):
        if not d.is_dir():
            continue
        for f in d.glob("*.docx"):
            if not f.name.startswith("~$") and f.name == "三四五修订版_5章5.6效率型整合版_终审候选稿.docx":
                candidates.append(f)
    if not candidates:
        raise FileNotFoundError("No final polish candidate docx found")
    return max(candidates, key=lambda p: p.stat().st_mtime)


def text_of(el: ET.Element) -> str:
    return "".join(t.text or "" for t in el.findall(".//w:t", NS))


def is_p(el: ET.Element) -> bool:
    return el.tag == qn("w:p")


def make_run(text: str) -> ET.Element:
    r = ET.Element(qn("w:r"))
    t = ET.SubElement(r, qn("w:t"))
    t.text = text
    return r


def make_p(text: str) -> ET.Element:
    p = ET.Element(qn("w:p"))
    ET.SubElement(p, qn("w:pPr"))
    p.append(make_run(text))
    return p


def replace_p_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = deepcopy(ppr) if ppr is not None else ET.Element(qn("w:pPr"))
    for c in list(p):
        p.remove(c)
    p.append(keep)
    p.append(make_run(new_text))


def find_caption_idx(body: ET.Element, caption: str) -> int:
    for i, child in enumerate(list(body)):
        if is_p(child) and text_of(child).strip().startswith(caption):
            return i
    raise ValueError(caption)


def move_fig8_explanation_and_add_fig9(body: ET.Element) -> list[str]:
    changes = []
    fig8_text = (
        "图5-8展示了不同任务规模下各边界搜索方法的在线搜索时间。由于 Inner-GA-DNN 的在线搜索时间显著低于 LHS-Boundary 和 Inner-GA-Physical，图中采用对数纵轴展示不同方法之间的数量级差异。可以看出，在任务规模为 8、12 和 16 时，Inner-GA-DNN 均保持最低的在线搜索时间，说明实例特定局部边界代理能够有效减少在线候选筛选阶段的计算开销。需要说明的是，该图仅统计在线搜索时间，不包含局部代理离线训练时间，因此 Inner-GA-DNN 的总运行时间仍需结合后续运行时间构成图进行分析。"
    )
    fig9_text = (
        "图5-9进一步展示了不同任务规模下真实物理模型调用次数的变化。与 LHS-Boundary 和 Inner-GA-Physical 需要在搜索阶段反复调用物理模型不同，Inner-GA-DNN 将搜索期物理评价替换为代理调用，并仅保留少量最终物理复评，从而显著降低真实物理模型调用开销。"
    )
    # Remove existing fig8 explanation if misplaced.
    existing_fig8 = None
    for i, child in enumerate(list(body)):
        if is_p(child) and text_of(child).strip().startswith("图5-8展示了不同任务规模下各边界搜索方法"):
            existing_fig8 = deepcopy(child)
            body.remove(child)
            changes.append("移动图5-8说明到图题后")
            break
    cap8 = find_caption_idx(body, "图5-8")
    cap9 = find_caption_idx(body, "图5-9")
    body.insert(cap8 + 1, existing_fig8 if existing_fig8 is not None else make_p(fig8_text))
    # Recompute cap9 after insertion.
    cap9 = find_caption_idx(body, "图5-9")
    # Avoid duplicate if rerun on a copy.
    if cap9 + 1 >= len(list(body)) or not (is_p(list(body)[cap9 + 1]) and text_of(list(body)[cap9 + 1]).startswith("图5-9进一步展示")):
        body.insert(cap9 + 1, make_p(fig9_text))
        changes.append("补充图5-9真实物理模型调用次数解释")
    return changes


def patch_text(root: ET.Element) -> list[str]:
    changes = []
    replacements = {
        "每个 问题—调度方案实例 上": "每个问题—调度方案实例上",
        "每个 问题—调度方案实例 重新训练": "每个问题—调度方案实例重新训练",
        "每个 问题—调度方案实例": "每个问题—调度方案实例",
        "盈亏平衡复用次数 的平均值约为 8.07 次": "盈亏平衡复用次数约为 8.07 次",
        "当前实现尚未跨 assignment 或外层个体复用该局部代理": "当前实现尚未跨问题—调度方案实例或外层个体复用该局部代理",
        "跨 assignment": "跨问题—调度方案实例",
        "problem-assignment": "问题—调度方案实例",
        "break-even reuse count": "盈亏平衡复用次数",
        "次数 的平均值": "次数平均值",
        "每个 问题": "每个问题",
        "实例 上": "实例上",
    }
    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new = txt
        for old, repl in replacements.items():
            new = new.replace(old, repl)
        if new != txt:
            replace_p_text(p, new)
            changes.append(f"文字细节修复：{txt[:50]}")
    return changes


def table_56_headers(root: ET.Element) -> list[str]:
    body = root.find("w:body", NS)
    if body is None:
        return []
    cap = find_caption_idx(body, "表5-6")
    for child in list(body)[cap + 1:]:
        if child.tag == qn("w:tbl"):
            tr = child.find("w:tr", NS)
            return [text_of(tc) for tc in tr.findall("w:tc", NS)] if tr is not None else []
    return []


def table_has_vertical_borders(root: ET.Element) -> bool:
    body = root.find("w:body", NS)
    if body is None:
        return False
    cap = find_caption_idx(body, "表5-6")
    for child in list(body)[cap + 1:]:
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
        "problem-assignment", "break-even reuse count", "每个 问题", "次数 的平均值", "跨 assignment",
    ]
    risk_hits = {r: full.count(r) for r in risks if r in full}
    rel_targets = {rel.get("Id"): rel.get("Target") for rel in rels.findall("pr:Relationship", NS)}
    blips = [b.get(qn("r:embed")) for b in root.findall(".//a:blip", NS)]
    missing_rel = [rid for rid in blips if rid not in rel_targets]
    missing_target = []
    for rid in blips:
        target = rel_targets.get(rid)
        if target and ("word/" + target) not in names:
            missing_target.append((rid, target))
    fig8_log = any("fig5_8_online_search_time_bar_log.png" in (t or "") for t in rel_targets.values())
    speedup = any("speedup" in (t or "") for t in rel_targets.values())
    return {
        "docx_exists": docx.exists(),
        "document_xml_exists": "word/document.xml" in names,
        "media_count": len(media),
        "image_count": len(blips),
        "missing_image_relationships": missing_rel,
        "missing_image_targets": missing_target,
        "figure_numbers": figs,
        "table_numbers": tabs,
        "headings": headings,
        "risk_hits": risk_hits,
        "table_56_headers": table_56_headers(root),
        "table_56_has_vertical_borders": table_has_vertical_borders(root),
        "fig8_log_bar_embedded": fig8_log,
        "speedup_embedded": speedup,
        "figures_continuous": figs == [f"图5-{i}" for i in range(1, 16)],
        "tables_continuous": tabs == [f"表5-{i}" for i in range(1, 9)],
        "sections_5_1_to_5_9_complete": all(f"5.{i} " in full for i in range(1, 10)),
        "fig9_explanation_present": "图5-9进一步展示了不同任务规模下真实物理模型调用次数的变化" in full,
    }


def write_reports(input_docx: Path, changes: list[str], qa: dict) -> None:
    REPORTS.mkdir(parents=True, exist_ok=True)
    QA.mkdir(parents=True, exist_ok=True)
    (OUT / "README.md").write_text(
        "# SA-BLEA 第五章终审候选稿文字细节清理\n\n"
        "- 本轮只做文字细节修复、图5-8至图5-11位置检查、表5-6页面适配结构检查和终审QA报告。\n"
        "- 未运行实验，未重绘图片，未修改正式 CSV 数据，未覆盖旧 Word。\n",
        encoding="utf-8",
    )
    (REPORTS / "final_text_polish_report.md").write_text(
        "# 终审文字细节清理报告\n\n"
        f"1. 输入Word：`{input_docx.relative_to(ROOT).as_posix()}`\n"
        f"2. 输出Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        "3. 修复的5.6空格和术语问题：\n"
        + "\n".join(f"- {c}" for c in changes)
        + f"\n4. 是否补充图5-9解释：{'是' if qa['fig9_explanation_present'] else '否'}\n"
        f"5. 表5-6是否保持新效率表：{'是' if qa['table_56_headers'] == ['方法','在线/s','训练/s','总时间/s','搜索期物理调用','代理调用','物理复评','相对Physical加速倍数','物理调用减少率'] else '否'}\n"
        f"6. 图5-8至图5-11是否检查通过：{'是' if qa['fig8_log_bar_embedded'] and not qa['speedup_embedded'] and not qa['missing_image_relationships'] and not qa['missing_image_targets'] else '否'}\n"
        "7. 是否未运行新实验：是。\n"
        "8. 是否未修改正式数据：是。\n",
        encoding="utf-8",
    )
    (REPORTS / "final_risk_terms_check.md").write_text(
        "# 风险词终审搜索结果\n\n"
        + ("Word正文中风险词为 0 处。\n" if not qa["risk_hits"] else "发现以下风险词残留：\n" + "\n".join(f"- {k}: {v}" for k, v in qa["risk_hits"].items())),
        encoding="utf-8",
    )
    (REPORTS / "final_figure_table_check.md").write_text(
        "# 图表编号和结构检查\n\n"
        f"- 图编号：{', '.join(qa['figure_numbers'])}\n"
        f"- 表编号：{', '.join(qa['table_numbers'])}\n"
        f"- 图5-8是否为 log scale 分组柱状图：{'是' if qa['fig8_log_bar_embedded'] else '否'}\n"
        f"- speedup图是否未进入正文：{'是' if not qa['speedup_embedded'] else '否'}\n"
        f"- 图5-1至图5-15是否连续：{'是' if qa['figures_continuous'] else '否'}\n"
        f"- 表5-1至表5-8是否连续：{'是' if qa['tables_continuous'] else '否'}\n"
        f"- 表5-6表头：{', '.join(qa['table_56_headers'])}\n"
        f"- 表5-6是否无竖线：{'是' if not qa['table_56_has_vertical_borders'] else '否'}\n",
        encoding="utf-8",
    )
    (REPORTS / "manual_visual_qa_checklist.md").write_text(
        "# 人工页面级视觉 QA 清单\n\n"
        "当前环境未完成页面级视觉QA，原因是当前环境缺少可用的 Word/LibreOffice 渲染依赖。请人工打开 Word 后检查：\n\n"
        "1. 表5-6是否超页宽；\n"
        "2. 表5-6是否跨页异常；\n"
        "3. 图5-8是否清晰；\n"
        "4. 图5-8是否为 log scale 分组柱状图；\n"
        "5. 图5-8至图5-11是否居中；\n"
        "6. 图5-8至图5-11是否被裁切；\n"
        "7. 图题是否紧跟图片；\n"
        "8. 5.7开头是否正常；\n"
        "9. 5.8开头是否正常；\n"
        "10. 是否有空白页；\n"
        "11. 是否有异常大段空白；\n"
        "12. 目录、图目录和表目录是否需要在 Word 中更新。\n",
        encoding="utf-8",
    )
    (QA / "docx_integrity_check.json").write_text(json.dumps(qa, ensure_ascii=False, indent=2), encoding="utf-8")
    with (QA / "final_text_polish_qa.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["check_item", "status", "notes"])
        w.writerow(["new_docx_generated", "PASS" if OUT_DOCX.exists() else "FAIL", str(OUT_DOCX)])
        w.writerow(["risk_terms_zero", "PASS" if not qa["risk_hits"] else "FAIL", json.dumps(qa["risk_hits"], ensure_ascii=False)])
        w.writerow(["figures_continuous", "PASS" if qa["figures_continuous"] else "FAIL", ",".join(qa["figure_numbers"])])
        w.writerow(["tables_continuous", "PASS" if qa["tables_continuous"] else "FAIL", ",".join(qa["table_numbers"])])
        w.writerow(["fig8_log_bar", "PASS" if qa["fig8_log_bar_embedded"] else "FAIL", "fig5_8_online_search_time_bar_log embedded"])
        w.writerow(["speedup_not_embedded", "PASS" if not qa["speedup_embedded"] else "FAIL", "no speedup media relationship"])
        w.writerow(["image_relationships", "PASS" if not qa["missing_image_relationships"] and not qa["missing_image_targets"] else "FAIL", "no missing rels/targets"])
        w.writerow(["table_56_new_format", "PASS" if qa["table_56_headers"] == ["方法","在线/s","训练/s","总时间/s","搜索期物理调用","代理调用","物理复评","相对Physical加速倍数","物理调用减少率"] else "FAIL", ",".join(qa["table_56_headers"])])
        w.writerow(["render_visual_qa", "WARN", "Word/LibreOffice renderer unavailable; manual checklist generated"])


def patch_docx() -> dict:
    input_docx = find_latest_input()
    OUT.mkdir(parents=True, exist_ok=False)
    work = OUT / "_unpacked"
    work.mkdir()
    with zipfile.ZipFile(input_docx, "r") as z:
        z.extractall(work)
    doc_xml = work / "word/document.xml"
    root_tree = ET.parse(doc_xml)
    root = root_tree.getroot()
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("missing body")
    changes = patch_text(root)
    changes.extend(move_fig8_explanation_and_add_fig9(body))
    root_tree.write(doc_xml, encoding="utf-8", xml_declaration=True)
    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in work.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())
    shutil.rmtree(work)
    qa = collect_qa(OUT_DOCX)
    write_reports(input_docx, changes, qa)
    return {"output_dir": str(OUT), "output_docx": str(OUT_DOCX), "qa": qa}


def main() -> None:
    print(json.dumps(patch_docx(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
