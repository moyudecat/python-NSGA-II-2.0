from __future__ import annotations

import csv
import json
import re
import shutil
import time
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "outputs/06_implementation/word_ch5_56_efficiency_integration_20260721_220804"
SRC_DOCX = SRC_DIR / "三四五修订版_5章5.6效率型整合版.docx"
STAMP = time.strftime("%Y%m%d_%H%M%S")
OUT_DIR = ROOT / f"outputs/06_implementation/word_ch5_56_efficiency_minor_fix_{STAMP}"
OUT_DOCX = OUT_DIR / "三四五修订版_5章5.6效率型整合版_小修稿.docx"
REPORT = OUT_DIR / "minor_fix_audit_report.md"
QA_JSON = OUT_DIR / "minor_fix_qa.json"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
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


def make_run(text: str, *, size: int | None = None) -> ET.Element:
    r = ET.Element(qn("w:r"))
    if size:
        rpr = ET.SubElement(r, qn("w:rPr"))
        sz = ET.SubElement(rpr, qn("w:sz"))
        sz.set(qn("w:val"), str(size))
    t = ET.SubElement(r, qn("w:t"))
    t.text = text
    return r


def make_p(text: str, *, jc: str | None = None) -> ET.Element:
    p = ET.Element(qn("w:p"))
    ppr = ET.SubElement(p, qn("w:pPr"))
    if jc:
        j = ET.SubElement(ppr, qn("w:jc"))
        j.set(qn("w:val"), jc)
    p.append(make_run(text))
    return p


def replace_para_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = ET.fromstring(ET.tostring(ppr)) if ppr is not None else ET.Element(qn("w:pPr"))
    for child in list(p):
        p.remove(child)
    p.append(keep)
    p.append(make_run(new_text))


def para_text_replace(p: ET.Element, old: str, new: str) -> bool:
    txt = text_of(p)
    if old in txt:
        replace_para_text(p, txt.replace(old, new))
        return True
    return False


def find_body_child_by_text(body: ET.Element, startswith: str) -> int:
    for i, child in enumerate(list(body)):
        if is_p(child) and text_of(child).strip().startswith(startswith):
            return i
    raise ValueError(f"not found: {startswith}")


def find_table_after_caption(body: ET.Element, caption: str) -> tuple[int, ET.Element]:
    children = list(body)
    for i, child in enumerate(children):
        if is_p(child) and caption in text_of(child):
            for j in range(i + 1, len(children)):
                if children[j].tag == qn("w:tbl"):
                    return j, children[j]
    raise ValueError(f"table after caption not found: {caption}")


def remove_last_table_columns(tbl: ET.Element, remove_count: int = 2) -> None:
    grid = tbl.find("w:tblGrid", NS)
    if grid is not None:
        cols = grid.findall("w:gridCol", NS)
        for col in cols[-remove_count:]:
            grid.remove(col)
    for tr in tbl.findall("w:tr", NS):
        cells = tr.findall("w:tc", NS)
        for tc in cells[-remove_count:]:
            tr.remove(tc)


def update_table_56(body: ET.Element) -> list[str]:
    changes = []
    tbl_idx, tbl = find_table_after_caption(body, "表5-6")
    rows = tbl.findall("w:tr", NS)
    if rows:
        header_cells = rows[0].findall("w:tc", NS)
        headers = [text_of(c) for c in header_cells]
        rename = {
            "在线加速": "相对Physical加速倍数",
            "物理调用减少": "物理调用减少率",
        }
        for cell in header_cells:
            txt = text_of(cell)
            if txt in rename:
                p = cell.find("w:p", NS)
                if p is not None:
                    replace_para_text(p, rename[txt])
                changes.append(f"表5-6列名：{txt} -> {rename[txt]}")
        if len(headers) >= 11 and headers[-2:] == ["n", "seeds"]:
            remove_last_table_columns(tbl, 2)
            changes.append("表5-6删除 n 和 seeds 两列")
        elif "n" in headers or "seeds" in headers:
            remove_last_table_columns(tbl, 2)
            changes.append("表5-6删除末尾两列（n/seeds）")
    note = make_p("注：所有结果基于5个随机种子统计，seeds=0,1,2,3,4；n=75。")
    body.insert(tbl_idx + 1, note)
    changes.append("表5-6下方新增 n/seeds 注释")
    return changes


def patch_docx() -> dict:
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    work = OUT_DIR / "_unpacked"
    work.mkdir()
    with zipfile.ZipFile(SRC_DOCX, "r") as z:
        z.extractall(work)

    doc_path = work / "word/document.xml"
    rels_path = work / "word/_rels/document.xml.rels"
    root = ET.parse(doc_path).getroot()
    rels_root = ET.parse(rels_path).getroot()
    body = root.find("w:body", NS)
    if body is None:
        raise RuntimeError("missing body")

    changes: list[str] = []

    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        new_txt = txt
        new_txt = new_txt.replace("统一 Lite 实验框架", "统一实验设置")
        new_txt = new_txt.replace("Lite 实现", "当前实验配置")
        new_txt = new_txt.replace("Lite 设置", "当前实验配置")
        new_txt = new_txt.replace("Lite 实验框架", "统一实验设置")
        if new_txt != txt:
            replace_para_text(p, new_txt)
            changes.append(f"删除/替换 Lite 表述：{txt[:40]}")

    for p in root.findall(".//w:p", NS):
        txt = text_of(p)
        if "REFERENCE-UNSTABLE" in txt:
            replace_para_text(
                p,
                "补充参考稳定性检验表明，在当前高维扰动空间下，高采样近似参考边界在部分实例中仍存在波动。因此，本文不将相对 Dense-MC 参考的边界误差排名作为本节正文主证据，而重点分析在线搜索效率、真实物理模型调用次数和物理复评机制。",
            )
            changes.append("5.6.1 删除 REFERENCE-UNSTABLE 内部术语")
        txt = text_of(p)
        if "平均减少率为 0.9926" in txt:
            new_txt = re.sub(
                r"同时，Inner-GA-DNN .*?平均减少率为 0\.9926。",
                "若计入最终4次物理复评，Inner-GA-DNN 的真实物理模型调用次数由 Inner-GA-Physical 的平均 870.4 次降至 4 次，物理调用减少率约为 99.54%。",
                txt,
            )
            replace_para_text(p, new_txt)
            changes.append("5.6.2 修正物理调用减少率表述为 99.54%")
        txt = text_of(p)
        if "训练型代理模型能够在保持较高预测精度的同时替代部分物理模型计算" in txt:
            replace_para_text(
                p,
                txt.replace(
                    "训练型代理模型能够在保持较高预测精度的同时替代部分物理模型计算，为后续代理辅助边界搜索和在线优化加速提供了基础。",
                    "综上，训练型代理模型能够较好地近似 MEC 物理评价结果，说明采用代理模型学习系统点响应具有可行性。该结果为本文后续讨论代理辅助评价机制提供了基础。",
                ),
            )
            changes.append("5.2结尾收紧代理模型结论")
        txt = text_of(p)
        if "LHS-Boundary" in txt and "性价比" in txt:
            replace_para_text(
                p,
                "LHS-Boundary 在当前小规模问题中仍是重要的采样型基线，其结果提示简单采样方法在部分设置下具有竞争力。因此，本文不将 Inner-GA-DNN 表述为所有边界搜索方法中的绝对最优方法，而是强调其在线候选筛选和物理评价替代能力。",
            )
            changes.append("5.6.5 修改 LHS-Boundary 表述")

    table_changes = update_table_56(body)
    changes.extend(table_changes)

    # Insert explanation after Fig. 5-11 caption.
    insert_idx = find_body_child_by_text(body, "图5-11")
    explanation = make_p(
        "从图5-11可以看出，局部代理在候选筛选阶段能够保留部分高质量边界候选，但不同边界类型下排序一致性存在差异。这说明代理预测适合作为候选预筛选工具，但仍难以完全替代真实物理模型。尤其在 Top-1 候选存在排序偏差时，保留 Top-k 候选并进行最终物理复评能够降低单点代理误判带来的风险。"
    )
    body.insert(insert_idx + 1, explanation)
    changes.append("图5-11后新增候选排序与Top-k保留解释段")

    ET.ElementTree(root).write(doc_path, encoding="utf-8", xml_declaration=True)

    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in work.rglob("*"):
            if f.is_file():
                z.write(f, f.relative_to(work).as_posix())

    shutil.rmtree(work)

    checks = qa_docx(OUT_DOCX)
    write_report(changes, checks)
    return {"output_docx": str(OUT_DOCX), "changes": changes, "checks": checks}


def qa_docx(path: Path) -> dict:
    with zipfile.ZipFile(path, "r") as z:
        names = set(z.namelist())
        root = ET.fromstring(z.read("word/document.xml"))
        rels = ET.fromstring(z.read("word/_rels/document.xml.rels"))
        media = [n for n in names if n.startswith("word/media/")]
    full = "\n".join(text_of(p) for p in root.findall(".//w:p", NS))
    figs = sorted(set(re.findall(r"图5-\d+", full)), key=lambda x: int(x.split("-")[1]))
    tabs = sorted(set(re.findall(r"表5-\d+", full)), key=lambda x: int(x.split("-")[1]))
    risks = [
        "Lite",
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
        "TODO",
        "待补充",
        "图X",
        "表X",
        "bp和采样/不采样用平均值",
        "神经网络想办法增强",
        "参数不行缩",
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
    table_56_headers = []
    body = root.find("w:body", NS)
    if body is not None:
        try:
            _, table = find_table_after_caption(body, "表5-6")
            first = table.find("w:tr", NS)
            if first is not None:
                table_56_headers = [text_of(c) for c in first.findall("w:tc", NS)]
        except Exception:
            table_56_headers = []
    return {
        "docx_exists": path.exists(),
        "docx_size": path.stat().st_size if path.exists() else 0,
        "document_xml_exists": True,
        "figure_numbers": figs,
        "table_numbers": tabs,
        "risk_hits": risk_hits,
        "image_count": len(blips),
        "media_file_count": len(media),
        "missing_image_relationships": missing_rels,
        "missing_image_targets": missing_targets,
        "table_56_headers": table_56_headers,
        "table_56_is_table_56": "表5-6" in tabs,
        "figures_continuous_5_1_to_5_15": figs == [f"图5-{i}" for i in range(1, 16)],
        "tables_continuous_5_1_to_5_8": tabs == [f"表5-{i}" for i in range(1, 9)],
    }


def write_report(changes: list[str], checks: dict) -> None:
    QA_JSON.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.write_text(
        "# 5.6效率型整合版小修与一致性清理审计报告\n\n"
        f"- 输出 Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        "- 本轮未运行实验、未重绘图片、未修改正式数据、未覆盖原 Word。\n"
        "- 说明：用户给定文件名中包含 `*`，Windows 文件名不支持该字符，因此实际另存为下划线版本。\n\n"
        "## 修改位置\n"
        + "\n".join(f"- {c}" for c in changes)
        + "\n\n## 一致性检查\n"
        f"- 风险词是否清零：{'是' if not checks['risk_hits'] else '否'}\n"
        f"- 风险词残留：`{json.dumps(checks['risk_hits'], ensure_ascii=False)}`\n"
        f"- 表5-6是否仍为表5-6：{'是' if checks['table_56_is_table_56'] else '否'}\n"
        f"- 表5-6列名：{', '.join(checks['table_56_headers'])}\n"
        f"- 图5-1至图5-15是否连续：{'是' if checks['figures_continuous_5_1_to_5_15'] else '否'}\n"
        f"- 表5-1至表5-8是否连续：{'是' if checks['tables_continuous_5_1_to_5_8'] else '否'}\n"
        f"- 图片关系是否无断链：{'是' if not checks['missing_image_relationships'] and not checks['missing_image_targets'] else '否'}\n"
        f"- 图片数量：{checks['image_count']}\n"
        "\n## 渲染说明\n"
        "- 当前环境未配置 Word/LibreOffice 页面渲染依赖，本轮未进行页面级视觉 QA；已完成 DOCX 包结构、图片关系和文本风险词结构检查。\n\n"
        "## 结论\n"
        + ("- 可以作为下一版整合候选稿。\n" if not checks["risk_hits"] and checks["figures_continuous_5_1_to_5_15"] and checks["tables_continuous_5_1_to_5_8"] and not checks["missing_image_relationships"] and not checks["missing_image_targets"] else "- 建议先处理上述风险后再作为候选稿。\n"),
        encoding="utf-8",
    )
    with (OUT_DIR / "minor_fix_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["item", "status", "note"])
        writer.writerow(["risk_terms_absent", "PASS" if not checks["risk_hits"] else "FAIL", json.dumps(checks["risk_hits"], ensure_ascii=False)])
        writer.writerow(["table_56_exists", "PASS" if checks["table_56_is_table_56"] else "FAIL", "表5-6"])
        writer.writerow(["figure_numbers_continuous", "PASS" if checks["figures_continuous_5_1_to_5_15"] else "FAIL", ",".join(checks["figure_numbers"])])
        writer.writerow(["table_numbers_continuous", "PASS" if checks["tables_continuous_5_1_to_5_8"] else "FAIL", ",".join(checks["table_numbers"])])
        writer.writerow(["image_relationships", "PASS" if not checks["missing_image_relationships"] and not checks["missing_image_targets"] else "FAIL", json.dumps({"missing_rels": checks["missing_image_relationships"], "missing_targets": checks["missing_image_targets"]}, ensure_ascii=False)])


def main() -> None:
    result = patch_docx()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
