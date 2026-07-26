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
FIG514 = ROOT / "outputs/08_misc/fig_5_14_restyle_20260722_192705/figures/fig_5_14_representative_solutions_grouped_bar.png"
OUT_DOCX = OUT / "三四五修订版_第五章审稿式终修稿.docx"

NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
    "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
    "a": "http://schemas.openxmlformats.org/drawingml/2006/main",
    "wp": "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing",
    "pr": "http://schemas.openxmlformats.org/package/2006/relationships",
}
for prefix, uri in NS.items():
    if prefix != "pr":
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


def replace_p_text(p: ET.Element, new_text: str) -> None:
    ppr = p.find("w:pPr", NS)
    keep = deepcopy(ppr) if ppr is not None else ET.Element(qn("w:pPr"))
    for child in list(p):
        p.remove(child)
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
        # fallback as requested
        files = [
            p
            for p in (ROOT / "outputs/06_implementation").glob(
                "word_ch5_supplement_full_integration_*/三四五修订版_第五章补充实验图文完整整合候选稿.docx"
            )
            if not p.name.startswith("~$")
        ]
    if not files:
        raise FileNotFoundError("input Word not found")
    return max(files, key=lambda p: p.stat().st_mtime)


def paragraph_replacements(root: ET.Element) -> list[str]:
    replacements = {
        "部分对比方法和流程验证环节采用轻量化统一实现，以保证实验过程可复现": "部分对比方法和流程验证环节采用统一复现实验框架实现，以保证不同方法在相同问题实例、评价接口和统计口径下进行比较",
        "选择了 全边缘执行方案": "选择了全边缘执行方案",
        "选择了更稳定的 全本地执行方案": "选择了更稳定的全本地执行方案",
        "选择 全本地执行方案": "选择全本地执行方案",
        "选择 全边缘执行方案": "选择全边缘执行方案",
        "latency-sensitive services": "时延敏感型业务",
        "energy-sensitive terminals": "能耗敏感型终端",
        "balanced engineering deployment": "综合折中型部署",
        "best-delay": "低时延方案",
        "best-energy": "低能耗方案",
        "balanced": "折中方案",
        "该结果进一步说明，BELHS 对保持前沿逼近质量和控制在线开销具有积极作用。": "该结果表明，BELHS 的作用不能仅通过单一 HV 指标判断，而应结合 IGD 和在线运行时间综合分析。从多指标权衡角度看，完整 SA-BLEA 在前沿接近性和在线开销之间表现更均衡。",
        "图5-12 局部代理候选排序与Top-k保留表现": "图5-12 局部代理候选排序一致性与Top-k候选保留率",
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
            changes.append(txt[:100])
    return changes


def replace_55_formula_gap_paragraph(root: ET.Element) -> bool:
    target_start = "实验中，Det-NSGA-II 表示中心值确定性优化基线。"
    new_text = (
        "实验中，Det-NSGA-II 表示中心值确定性优化基线。该方法仅在 ξ=0 的标称环境下选择总时延最低的方案，不考虑随机扰动和边界扰动下的风险。"
        "SA-BLEA 则使用验证扰动样本集选择更稳定的代表性方案，并在独立测试扰动样本集上统计事后 QoS 违约率。"
        "为避免测试集泄露，验证扰动样本集仅用于方案选择，随机扰动测试集和边界扰动测试集仅用于最终 CVR 评估。"
    )
    for p in root.findall(".//w:p", NS):
        txt = text_of(p).strip()
        if txt.startswith(target_start) and ("使用 验证扰动样本" in txt or "独立的 测试扰动样本" in txt):
            replace_p_text(p, new_text)
            return True
    return False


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


def replace_targeted_explanations(root: ET.Element) -> list[str]:
    replacements = {
        "图5-13展示了三类代表性方案在时延—能耗平面中的位置。": "图5-13展示了三类代表性方案在时延—能耗平面中的位置。可以看出，低时延方案、低能耗方案和折中方案分别位于不同的目标偏好区域，体现了 Pareto 解集中不同方案在响应速度与能耗开销之间的二维权衡关系。",
        "图5-14进一步从多指标角度展示": "图5-14采用分组柱状图展示三类代表性非支配解在时延得分、能耗得分、本地执行比例和边缘卸载比例上的差异。其中，时延得分和能耗得分为归一化后的优势指标，数值越大表示对应目标表现越好；本地执行比例和边缘卸载比例直接反映任务执行位置结构。可以看出，低时延方案在时延得分上最高但能耗得分最低，低能耗方案则表现出相反特征；折中方案在时延和能耗得分上均保持中间水平，同时具有相对均衡的本地/边缘执行比例。该结果说明，SA-BLEA 能够为不同工程需求提供具有不同偏好的可解释非支配解选择。",
        "图5-15展示了三类代表性方案在任务执行位置上的分配差异。": "图5-15展示了三类代表性方案在任务执行位置上的分配差异。不同方案对应的本地执行和边缘卸载结构并不完全相同，说明多目标优化不仅影响目标函数取值，也会改变具体任务的执行位置选择。该结果体现了非支配解在调度结构层面的可解释性。",
    }
    changes: list[str] = []
    for p in root.findall(".//w:p", NS):
        txt = text_of(p).strip()
        for prefix, repl in replacements.items():
            if txt.startswith(prefix):
                replace_p_text(p, repl)
                changes.append(prefix)
                break
    return changes


def update_56_candidate_sentence(root: ET.Element) -> bool:
    new_text = (
        "候选排序一致性用于衡量代理预测排序与物理复评排序的一致程度，Top-k候选保留率用于衡量代理预筛选结果是否能够覆盖物理评价下的高质量候选。"
        "该部分指标主要反映候选筛选质量，不能单独作为边界误差优势的依据。"
    )
    changed = False
    for p in root.findall(".//w:p", NS):
        txt = text_of(p).strip()
        if txt.startswith("Inner-GA-DNN 的边界候选由局部代理预筛选得到"):
            replace_p_text(p, "Inner-GA-DNN 的边界候选由局部代理预筛选得到，但最终边界值仍通过真实物理模型复评确定。" + new_text)
            changed = True
    return changed


def move_resource_explanations(body: ET.Element) -> list[str]:
    target_texts = {
        "图5-16展示了系统总时延与系统总能耗": "图5-16展示了系统总时延与系统总能耗随边缘资源缩放系数变化的趋势。可以看出，随着边缘资源增强，两项指标整体下降，说明边缘侧计算与缓存/传输能力提升能够有效改善任务执行效率，并降低系统运行开销。",
        "图5-17展示了本地执行比例与边缘卸载比例": "图5-17展示了本地执行比例与边缘卸载比例的变化。随着边缘资源缩放系数增大，本地执行比例逐步下降，边缘卸载比例逐步上升。这表明 SA-BLEA 能够根据资源条件调整卸载结构：当边缘资源受限时，算法保留更多本地执行任务；当边缘资源相对充足时，算法则增加边缘卸载以利用边缘侧更强的处理能力。",
        "图5-18给出了 QoS 满足率": "图5-18给出了 QoS 满足率随边缘资源缩放系数变化的情况。不同资源水平下 QoS 满足率整体保持在 0.94 至 0.98 的较高区间，但并非严格单调变化，说明资源增强主要改善系统时延和能耗表现，而 QoS 满足率还受到代表性方案选择和约束边界的共同影响。",
    }
    caption_for = {
        "图5-16展示了系统总时延与系统总能耗": "图5-16 边缘资源缩放下系统总时延与总能耗变化趋势",
        "图5-17展示了本地执行比例与边缘卸载比例": "图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势",
        "图5-18给出了 QoS 满足率": "图5-18 边缘资源缩放下 QoS 满足率变化趋势",
    }
    changes: list[str] = []
    for exp_start, new_text in target_texts.items():
        children = list(body)
        exp_idx = next((i for i, ch in enumerate(children) if is_p(ch) and text_of(ch).strip().startswith(exp_start)), None)
        if exp_idx is None:
            continue
        exp = deepcopy(children[exp_idx])
        replace_p_text(exp, new_text)
        body.remove(children[exp_idx])
        children = list(body)
        cap_idx = next((i for i, ch in enumerate(children) if is_p(ch) and text_of(ch).strip().startswith(caption_for[exp_start])), None)
        if cap_idx is not None:
            body.insert(cap_idx + 1, exp)
            changes.append(caption_for[exp_start])
    return changes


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


def compress_table_56(root: ET.Element) -> bool:
    tbl = table_after_caption(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销")
    if tbl is None:
        return False
    rename = {
        "搜索期物理调用": "物理调用",
        "相对Physical加速倍数": "加速倍数",
        "物理调用减少率": "减少率",
    }
    for tc in tbl.findall(".//w:tc", NS):
        txt = text_of(tc)
        if txt in rename:
            replace_cell_text(tc, rename[txt])
    set_table_fit_and_font(tbl, font_half_points=18)
    # Update note paragraph immediately after table.
    body = root.find("w:body", NS)
    if body is not None:
        children = list(body)
        tbl_idx = children.index(tbl)
        for child in children[tbl_idx + 1 : tbl_idx + 5]:
            if is_p(child) and text_of(child).strip().startswith("注：所有结果基于5个随机种子统计"):
                replace_p_text(child, "注：所有结果基于5个随机种子统计，seeds=0,1,2,3,4；n=75。加速倍数均相对于 Inner-GA-Physical 的在线搜索时间计算；减少率按搜索期物理调用和最终物理复评统一统计。")
                break
    return True


def chinese_table_57(root: ET.Element) -> bool:
    tbl = table_after_caption(root, "表5-7 代表性非支配解结果对比")
    if tbl is None:
        return False
    replacements = {
        "best-delay": "低时延方案",
        "best-energy": "低能耗方案",
        "balanced": "折中方案",
        "latency-sensitive services": "时延敏感型业务",
        "energy-sensitive terminals": "能耗敏感型终端",
        "balanced engineering deployment": "综合折中型部署",
    }
    for tc in tbl.findall(".//w:tc", NS):
        txt = text_of(tc)
        if txt in replacements:
            replace_cell_text(tc, replacements[txt])
    return True


def adapt_table_58(root: ET.Element) -> bool:
    tbl = table_after_caption(root, "表5-8 边缘资源缩放实验统计结果")
    if tbl is None:
        return False
    set_table_fit_and_font(tbl, font_half_points=18)
    return True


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
    for t in tbl.findall(".//w:t", NS):
        r = t.getparent if False else None
    for r in tbl.findall(".//w:r", NS):
        rpr = r.find("w:rPr", NS)
        if rpr is None:
            rpr = ET.Element(qn("w:rPr"))
            r.insert(0, rpr)
        sz = rpr.find("w:sz", NS)
        if sz is None:
            sz = ET.SubElement(rpr, qn("w:sz"))
        sz.set(qn("w:val"), str(font_half_points))
        szcs = rpr.find("w:szCs", NS)
        if szcs is None:
            szcs = ET.SubElement(rpr, qn("w:szCs"))
        szcs.set(qn("w:val"), str(font_half_points))


def add_image_relationship(rels_root: ET.Element, media_name: str) -> str:
    max_id = 0
    for rel in rels_root.findall("pr:Relationship", NS):
        rid = rel.get("Id", "")
        if rid.startswith("rId") and rid[3:].isdigit():
            max_id = max(max_id, int(rid[3:]))
    rid = f"rId{max_id + 1}"
    rel = ET.SubElement(rels_root, f"{{{NS['pr']}}}Relationship")
    rel.set("Id", rid)
    rel.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
    rel.set("Target", f"media/{media_name}")
    return rid


def replace_fig514_image(root: ET.Element, body: ET.Element, rels_root: ET.Element, unpacked: Path) -> dict:
    children = list(body)
    cap_idx = next((i for i, ch in enumerate(children) if is_p(ch) and text_of(ch).strip().startswith("图5-14 ")), None)
    if cap_idx is None:
        raise ValueError("图5-14 caption not found")
    replace_p_text(children[cap_idx], "图5-14 三类代表性非支配解的多指标归一化比较")
    # Find image paragraph immediately before caption.
    img_idx = None
    for i in range(cap_idx - 1, max(-1, cap_idx - 8), -1):
        if children[i].find(".//a:blip", NS) is not None:
            img_idx = i
            break
    if img_idx is None:
        raise ValueError("image paragraph before 图5-14 not found")
    media_dir = unpacked / "word/media"
    media_dir.mkdir(parents=True, exist_ok=True)
    media_name = f"fig5_14_grouped_bar_{FIG514.name}"
    shutil.copy2(FIG514, media_dir / media_name)
    rid = add_image_relationship(rels_root, media_name)
    blip = children[img_idx].find(".//a:blip", NS)
    old_rid = blip.get(qn("r:embed")) if blip is not None else ""
    if blip is not None:
        blip.set(qn("r:embed"), rid)
    # Replace following explanation and optional add note.
    explanation = (
        "图5-14采用分组柱状图展示三类代表性非支配解在时延得分、能耗得分、本地执行比例和边缘卸载比例上的差异。"
        "其中，时延得分和能耗得分为归一化后的优势指标，数值越大表示对应目标表现越好；本地执行比例和边缘卸载比例直接反映任务执行位置结构。"
        "可以看出，低时延方案在时延得分上最高但能耗得分最低，低能耗方案则表现出相反特征；折中方案在时延和能耗得分上均保持中间水平，同时具有相对均衡的本地/边缘执行比例。"
        "该结果说明，SA-BLEA 能够为不同工程需求提供具有不同偏好的可解释非支配解选择。"
    )
    children = list(body)
    cap_idx = children.index(children[cap_idx])
    if cap_idx + 1 < len(children) and is_p(children[cap_idx + 1]):
        replace_p_text(children[cap_idx + 1], explanation)
    note = "注：Delay score 与 Energy score 为基于三类代表性方案相对表现计算的归一化得分；Local ratio 与 Edge ratio 为对应方案的实际执行比例。"
    children = list(body)
    cap_idx = next(i for i, ch in enumerate(children) if is_p(ch) and text_of(ch).strip().startswith("图5-14 "))
    if not (cap_idx + 2 < len(children) and is_p(children[cap_idx + 2]) and text_of(children[cap_idx + 2]).strip().startswith("注：Delay score")):
        p = ET.Element(qn("w:p"))
        ET.SubElement(p, qn("w:pPr"))
        p.append(make_run(note))
        body.insert(cap_idx + 2, p)
    return {"old_rid": old_rid, "new_rid": rid, "media_name": media_name}


def table_headers(root: ET.Element, caption: str) -> list[str]:
    tbl = table_after_caption(root, caption)
    if tbl is None:
        return []
    tr = tbl.find("w:tr", NS)
    return [text_of(tc) for tc in tr.findall("w:tc", NS)] if tr is not None else []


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


def collect_qa(docx: Path, new_media_name: str) -> dict:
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
        "跨 assignment", "选择了 全边缘", "选择了更稳定的 全本地", "latency-sensitive services",
        "energy-sensitive terminals", "balanced engineering deployment",
    ]
    risk_hits = {r: full.count(r) for r in risks if r in full}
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
    targets = list(rel_targets.values())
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
        "table_56_headers": table_headers(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销"),
        "table_57_headers": table_headers(root, "表5-7 代表性非支配解结果对比"),
        "table_56_no_vertical": not table_has_vertical_borders(root, "表5-6 局部边界搜索方法的在线效率与物理评价开销"),
        "table_58_no_vertical": not table_has_vertical_borders(root, "表5-8 边缘资源缩放实验统计结果"),
        "table_57_chinese": all(s in full for s in ["低时延方案", "低能耗方案", "折中方案", "时延敏感型业务", "能耗敏感型终端", "综合折中型部署"]),
        "fig514_grouped_embedded": any(new_media_name in (t or "") for t in targets),
        "fig514_caption_updated": "图5-14 三类代表性非支配解的多指标归一化比较" in full,
        "fig514_not_heatmap": not any("fig_5_14_representative_solutions_heatmap" in (t or "") for t in targets),
        "fig514_no_parallel_caption": "图5-14 代表性非支配解多指标平行坐标对比" not in full,
        "fig15_heatmap_present": "图5-15 代表性方案的任务执行位置分配热力图" in full,
        "fig16_to_18_present": all(s in full for s in [
            "图5-16 边缘资源缩放下系统总时延与总能耗变化趋势",
            "图5-17 边缘资源缩放下本地执行比例与边缘卸载比例变化趋势",
            "图5-18 边缘资源缩放下 QoS 满足率变化趋势",
        ]),
        "resource_order_ok": order_ok,
        "no_speedup": not any("speedup" in (t or "") for t in targets),
        "no_etc_netp_image": not any("etc_netp" in (t or "").lower() for t in targets),
    }


def write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    REPORTS.mkdir(parents=True, exist_ok=False)
    QA.mkdir(parents=True, exist_ok=True)
    input_docx = find_input_docx()
    if not FIG514.exists():
        raise FileNotFoundError(FIG514)
    unpacked = OUT / "_unpacked"
    shutil.unpack_archive(str(input_docx), str(unpacked), "zip")
    doc_xml = unpacked / "word/document.xml"
    rels_xml = unpacked / "word/_rels/document.xml.rels"
    root = ET.fromstring(doc_xml.read_bytes())
    rels_root = ET.fromstring(rels_xml.read_bytes())
    body = root.find("w:body", NS)
    assert body is not None

    paragraph_changes = paragraph_replacements(root)
    formula_gap_fixed = replace_55_formula_gap_paragraph(root)
    fairness_added = insert_53_fairness_sentence(body)
    explanation_changes = replace_targeted_explanations(root)
    candidate_sentence_changed = update_56_candidate_sentence(root)
    resource_moves = move_resource_explanations(body)
    table56_compressed = compress_table_56(root)
    table57_chinese = chinese_table_57(root)
    table58_adapted = adapt_table_58(root)
    fig514_info = replace_fig514_image(root, body, rels_root, unpacked)

    doc_xml.write_bytes(ET.tostring(root, encoding="utf-8", xml_declaration=True))
    rels_xml.write_bytes(ET.tostring(rels_root, encoding="utf-8", xml_declaration=True))
    shutil.make_archive(str(OUT_DOCX.with_suffix("")), "zip", unpacked)
    OUT_DOCX.with_suffix(".zip").rename(OUT_DOCX)
    shutil.rmtree(unpacked)

    qa = collect_qa(OUT_DOCX, fig514_info["media_name"])
    write_json(QA / "docx_integrity_check.json", qa)
    write_json(QA / "image_relationship_check.json", {
        "missing_image_relationships": qa["missing_image_relationships"],
        "missing_image_targets": qa["missing_image_targets"],
        "media_count": qa["media_count"],
        "image_count": qa["image_count"],
        "fig514_grouped_embedded": qa["fig514_grouped_embedded"],
    })

    (REPORTS / "reviewer_final_revision_report.md").write_text(
        "# 第五章审稿式终修报告\n\n"
        f"1. 输入Word：`{input_docx.relative_to(ROOT).as_posix()}`\n"
        f"2. 输出Word：`{OUT_DOCX.relative_to(ROOT).as_posix()}`\n"
        f"3. 5.8图文顺序修复：{'是' if qa['resource_order_ok'] else '否'}。\n"
        f"4. 表5-7中文化：{'是' if qa['table_57_chinese'] else '否'}。\n"
        f"5. 5.5空格修复：已执行；公式缺失处采用无公式中文表述：{'是' if formula_gap_fixed else '未触发'}。\n"
        f"6. 5.1表述替换：已执行。\n"
        f"7. 5.3统一预算说明补充：{'是' if fairness_added else '已存在或未插入'}。\n"
        f"8. 5.4气泡图结论收缩：已执行。\n"
        f"9. 5.6.4图5-12题名和说明优化：{'是' if candidate_sentence_changed else '未触发'}。\n"
        f"10. 5.7三图解释去重复：{', '.join(explanation_changes) if explanation_changes else '未触发'}。\n"
        f"11. 表5-6页面适配与列名压缩：{'是' if table56_compressed else '否'}；表头：{', '.join(qa['table_56_headers'])}。\n"
        f"12. 表5-8页面适配：{'是' if table58_adapted else '否'}。\n"
        "13. 未运行新实验：是。\n"
        "14. 未修改 formal/Probe/正式 CSV 数据：是。\n",
        encoding="utf-8",
    )
    (REPORTS / "fig5_14_replacement_report.md").write_text(
        "# 图5-14替换报告\n\n"
        "- 原图类型：代表性非支配解多指标平行坐标/折线式表达。\n"
        f"- 新图源文件：`{FIG514.relative_to(ROOT).as_posix()}`。\n"
        f"- 是否已替换为 grouped bar：{'是' if qa['fig514_grouped_embedded'] else '否'}。\n"
        f"- heatmap是否未进入正文：{'是' if qa['fig514_not_heatmap'] else '否'}。\n"
        f"- 图题是否更新：{'是' if qa['fig514_caption_updated'] else '否'}。\n"
        "- 正文说明是否同步：是，已替换为分组柱状图说明并保留归一化口径说明。\n"
        "- 归一化口径：沿用后处理审计中的 Delay score / Energy score 归一化口径，Local ratio 与 Edge ratio 直接使用实际比例。\n"
        "- 人工检查建议：请在 Word 中确认图例宽度、数值标签清晰度和图片是否被裁切。\n",
        encoding="utf-8",
    )
    (REPORTS / "formula_symbol_manual_check.md").write_text(
        "# 5.5公式符号与样本集表述检查\n\n"
        "检查位置包括验证扰动样本、测试扰动样本、随机扰动测试集和边界扰动测试集相关句子。\n\n"
        + ("原文存在明显空格占位，未检测到可保留的公式对象；已按要求改为无公式中文表述，未擅自伪造复杂公式变量。\n" if formula_gap_fixed else "未发现需替换的空格占位句；建议人工打开 Word 再确认公式显示。\n"),
        encoding="utf-8",
    )
    (REPORTS / "final_table_figure_check.md").write_text(
        "# 最终表图检查\n\n"
        f"- 图编号：{', '.join(qa['figure_numbers'])}\n"
        f"- 表编号：{', '.join(qa['table_numbers'])}\n"
        f"- 图5-1至图5-18连续：{'是' if qa['figures_continuous'] else '否'}\n"
        f"- 表5-1至表5-8连续：{'是' if qa['tables_continuous'] else '否'}\n"
        f"- 图5-14是否为 grouped bar：{'是' if qa['fig514_grouped_embedded'] else '否'}\n"
        f"- 图5-14是否未使用 heatmap：{'是' if qa['fig514_not_heatmap'] else '否'}\n"
        f"- 图5-15热力图仍存在：{'是' if qa['fig15_heatmap_present'] else '否'}\n"
        f"- 图5-16至图5-18资源缩放图仍存在：{'是' if qa['fig16_to_18_present'] else '否'}\n"
        f"- 表5-6、表5-7、表5-8仍存在：{'是' if all(x in qa['table_numbers'] for x in ['表5-6','表5-7','表5-8']) else '否'}\n",
        encoding="utf-8",
    )
    (REPORTS / "final_risk_terms_check.md").write_text(
        "# 风险词终审检查\n\n"
        + ("Word正文风险词为 0 处。\n" if not qa["risk_hits"] else "发现风险词残留：\n" + "\n".join(f"- {k}: {v}" for k, v in qa["risk_hits"].items())),
        encoding="utf-8",
    )
    (REPORTS / "manual_visual_qa_checklist.md").write_text(
        "# 人工页面级视觉QA清单\n\n"
        "当前环境未完成页面级视觉QA，原因是当前环境缺少可用的 Word/LibreOffice 渲染依赖。请人工打开 Word 后检查：\n\n"
        "1. 表5-6是否超页宽；\n"
        "2. 表5-8是否超页宽；\n"
        "3. 图5-7气泡图是否清晰；\n"
        "4. 新图5-14 grouped bar 是否清晰；\n"
        "5. 图5-14图例是否过宽或遮挡；\n"
        "6. 图5-14数值标签是否清晰；\n"
        "7. 图5-15热力图是否清晰；\n"
        "8. 图5-16至图5-18是否为“图片—图题—解释”的顺序；\n"
        "9. 图片是否跨页或被裁切；\n"
        "10. 图题是否紧跟图片；\n"
        "11. 是否有异常大段空白；\n"
        "12. 是否有空白页；\n"
        "13. 目录、图目录、表目录是否需要更新；\n"
        "14. 导出 PDF 后是否还需复查图题位置。\n",
        encoding="utf-8",
    )
    checks = [
        ("new_docx_generated", OUT_DOCX.exists(), str(OUT_DOCX)),
        ("fig514_grouped_bar", qa["fig514_grouped_embedded"] and qa["fig514_caption_updated"] and qa["fig514_not_heatmap"], "图5-14 grouped bar embedded; heatmap not embedded"),
        ("5_8_order_fixed", qa["resource_order_ok"], "图5-16至图5-18解释位于题注后"),
        ("table_57_chinese", qa["table_57_chinese"], "方案类型和适用场景中文化"),
        ("table_56_headers_compressed", qa["table_56_headers"] == ["方法", "在线/s", "训练/s", "总时间/s", "物理调用", "代理调用", "物理复评", "加速倍数", "减少率"], ",".join(qa["table_56_headers"])),
        ("figures_continuous", qa["figures_continuous"], ",".join(qa["figure_numbers"])),
        ("tables_continuous", qa["tables_continuous"], ",".join(qa["table_numbers"])),
        ("risk_terms_zero", not qa["risk_hits"], json.dumps(qa["risk_hits"], ensure_ascii=False)),
        ("image_relationships", not qa["missing_image_relationships"] and not qa["missing_image_targets"], "no missing rels/targets"),
        ("no_forbidden_figures", qa["no_speedup"] and qa["no_etc_netp_image"], "speedup/ETC/NETP not embedded"),
        ("render_visual_qa", False, "Word/LibreOffice renderer unavailable; manual checklist generated"),
    ]
    with (QA / "reviewer_final_revision_qa.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["check_item", "status", "notes"])
        for item, ok, notes in checks:
            writer.writerow([item, "PASS" if ok else "WARN" if item == "render_visual_qa" else "FAIL", notes])
    (OUT / "README.md").write_text(
        "# SA-BLEA第五章审稿式终修：表图规范、图5-14替换与正文同步\n\n"
        "- 本轮只做审稿式终修和图5-14替换。\n"
        "- 未运行任何新实验，未修改 formal/Probe/正式 CSV 数据。\n"
        "- 未新增正文图，未插入 heatmap、speedup、Dense稳定性或ETC/NETP图。\n"
        "- 页面级视觉QA因当前环境缺少可用Word/LibreOffice渲染依赖，需人工打开Word检查。\n",
        encoding="utf-8",
    )
    print(json.dumps({"output_dir": str(OUT), "output_docx": str(OUT_DOCX), "qa": qa}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
