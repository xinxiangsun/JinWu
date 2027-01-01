"""Generate canonical module reference pages without executing scientific code."""
from __future__ import annotations
import ast
import json
import re
import unicodedata
from pathlib import Path

from docutils import nodes
from sphinx.errors import NoUri
from sphinx.util.nodes import make_refnode

CATEGORIES = [
    ("core", "公共设置、时间与单位"), ("ogip", "OGIP 数据"), ("io", "产品读取与写出"), ("utils", "通用工具"),
    ("timing", "时域分析"), ("spectral", "能谱分析"), ("statistics", "统计推断"),
    ("plotting", "绘图"), ("reporting", "参数、图注与观测汇报"), ("localization", "天区定位"), ("workflows", "流程与产物"),
    ("integrations", "外部工具"), ("instruments", "仪器配置与产品扫描"),
    ("ftools", "FITS 与 FTOOLS"), ("model", "模型与背景"), ("physics", "吸收与物理工具"),
    ("host", "星表与聚类"), ("ep", "Einstein Probe"),
    ("swift", "Swift"), ("fermi", "Fermi / GBM"), ("gecam", "GECAMTools"),
    ("gw", "GW 定位与覆盖"),
    ("coordination", "多仪器协同观测"),
]

_OGIP_DATA = (
    "ogip.events.EventData", "ogip.events.timescale", "ogip.lightcurve.LightcurveData",
    "ogip.response.ArfData", "ogip.response.RmfData", "ogip.spectrum.PhaData",
)

# Unqualified keys refer to historical core modules. Split modules keep the original reference
# URL while each object links to its canonical definition.
COMPATIBILITY_MODULES = {
    "base": ("ogip.base",),
    "bxa_fit": ("spectral.bxa_fit",),
    "config": ("settings", "instruments.config"),
    "settings": ("settings",),
    "provenance": ("utils.provenance",),
    "data": _OGIP_DATA,
    "ogip.data": _OGIP_DATA,
    "datasets": ("ogip.datasets",),
    "docker": ("integrations.docker",),
    "fit": (
        "spectral.fit", "spectral.model_comparison", "integrations.xspec.fit",
        "integrations.xspec.results", "timing.fit",
    ),
    "galactic": ("spectral.galactic",),
    "physics.galactic": ("spectral.galactic",),
    "time": ("time",),
    "units": ("photometry",),
    "gti": ("gti", "ogip.selection.estimate_exposure_from_eventdata"),
    "grouping": ("ogip.grouping",),
    "heasoft": ("integrations.heasoft",),
    "heasoft_grouping": ("integrations.heasoft_grouping",),
    "host": ("localization.host",),
    "instruments": ("instruments.base", "instruments.ep"),
    "instruments.ep_reports": ("reporting.ep.render_observation_summary", "reporting.ep.render_wechat_fit_messages"),
    "io": ("io",),
    "ogip.io": ("io",),
    "model_comparison": ("statistics.model_comparison",),
    "ogip": ("ogip.validation",),
    "ops": ("ogip.selection", "ogip.spectrum.slice_pha", "timing.binning", "integrations.commands"),
    "ogip.operations": ("ogip.selection", "ogip.spectrum.slice_pha"),
    "pipeline": ("workflows.pipeline",),
    "plot": ("plotting.plot",),
    "plotpanel": ("plotting.plotpanel",),
    "plotstyle": ("plotting.plotstyle",),
    "products": (
        "workflows.products", "integrations.xspec.products",
        "utils.provenance", "reporting.ep.render_observation_summary", "reporting.ep.render_wechat_fit_messages",
    ),
    "rebin_rs": ("timing.rebin_rs",),
    "significance": ("statistics.significance",),
    "skymap": ("localization.skymap",),
    "source_analysis": ("workflows.source_analysis",),
    "spectrum_prep": ("spectral.spectrum_prep",),
    "temporal_fit": ("timing.temporal_fit",),
    "timescale": ("timing.timescale",),
    "transient": ("plotting.transient",),
    "upperlimit": ("spectral.upperlimit", "statistics.upperlimit"),
    "xselect": ("integrations.xselect",),
    "xspec_session": ("integrations.xspec.session",),
    "lightcurve.duration": ("statistics.significance.li_ma_snr",),
    "utils": (
        "statistics.significance.li_ma_snr",
        "statistics.significance.snr",
        "fermi.gbm.urls.generate_download_url",
        "utils.compression",
        "timing.binning.positive_scalar_or_none",
        "physics.basic.HydroDynamics",
        "physics.basic.SFH",
        "integrations.nhtot.nhtot",
        "reporting.values.needs_sci",
        "plotting.plotstyle.format_math_label",
        "integrations.xspec.results.get_asym_err",
        "integrations.xspec.results.flux_err_from_log10",
        "integrations.xspec.results.generate_xspec_result",
    ),
}


def compatibility_name(module):
    return f"jinwu.{module}" if "." in module else f"jinwu.core.{module}"


def compatibility_page(module):
    return f"api/module-{compatibility_name(module)}"


def register_compatibility_objects(app, env):
    """Register old Python names using the objects autodoc actually found."""
    domain = env.get_domain("py")
    canonical = tuple(domain.objects.items())
    aliases = {}
    for module, destinations in COMPATIBILITY_MODULES.items():
        docname = compatibility_page(module)
        if docname not in env.found_docs:
            continue
        page = aliases[docname] = {}
        for destination in destinations:
            path = f"jinwu.{destination}"
            parent = path if path in domain.modules else path.rpartition(".")[0]
            for name, entry in canonical:
                if entry.aliased or not (name == path or name.startswith(f"{path}.")):
                    continue
                if entry.objtype == "module":
                    continue
                member = name.removeprefix(f"{parent}.")
                alias = f"{compatibility_name(module)}.{member}"
                domain.objects[alias] = entry._replace(docname=docname, node_id=alias, aliased=True)
                page[alias] = (member, entry)
    env.jinwu_compatibility_targets = aliases
    return list(aliases)


def render_compatibility_objects(app, doctree, docname):
    targets = app.env.jinwu_compatibility_targets.get(docname)
    if not targets:
        return
    objects = nodes.bullet_list()
    for alias, (member, target) in sorted(targets.items()):
        label = nodes.literal(member, member)
        try:
            link = make_refnode(app.builder, docname, target.docname, target.node_id, label)
        except NoUri:
            link = label
        paragraph = nodes.paragraph('', '', link, ids=[alias])
        objects += nodes.list_item('', paragraph)
    section = next(doctree.findall(nodes.section), doctree)
    section.append(objects)


def normalize_docstrings(app, what, name, obj, options, lines):
    """Normalize source markup for autodoc without modifying scientific source.

    Chinese NumPy section headings become their Napoleon equivalents. Inline
    code and unpaired markup characters are rendered literally; content is
    retained. Sphinx supplies and consumes the mutable lines list.
    """
    headings = {'参数': 'Parameters', '返回': 'Returns', '属性': 'Attributes',
                '字段': 'Attributes', '注记': 'Notes', '注意': 'Notes',
                '示例': 'Examples', '用法': 'Examples', '使用示例': 'Examples'}
    literal_indent = None
    for i, line in enumerate(lines):
        indent = len(line) - len(line.lstrip())
        if literal_indent is not None:
            if not line.strip() or indent > literal_indent:
                continue
            literal_indent = None
        if line.rstrip().endswith('::') or re.match(r'\s*\.\. (?:code|code-block)::', line):
            literal_indent = indent
            continue
        if line.lstrip().startswith(('>>>', '...')):
            continue
        if i + 1 < len(lines) and re.fullmatch(r'[-=~]{3,}', lines[i + 1]):
            lines[i] = headings.get(line.strip(), line)
            width = sum(2 if unicodedata.east_asian_width(c) in 'WF' else 1 for c in lines[i])
            lines[i + 1] = lines[i + 1][0] * max(width, 12)
        # Markdown inline code occurs in some historical docstrings.
        line = re.sub(r'(?<![:`])`([^`\n]+)`(?!`)', r'``\1``', lines[i])
        line = line.replace('(n_chan,)', '(``n_chan``,)')
        # RST requires boundaries around literals, including CJK punctuation.
        line = re.sub(r'``[^`]+``', lambda m:
                      (' ' if m.start() and not m.string[m.start() - 1].isspace() else '')
                      + m.group()
                      + (' ' if m.end() < len(m.string) and not m.string[m.end()].isspace() else ''), line)
        parts = re.split(r'(``[^`]+``|\*\*[^*]+\*\*|:\w+:`[^`]+`)', line)
        for j in range(0, len(parts), 2):
            parts[j] = re.sub(r'(?<!\\)\*', r'\\*', parts[j])
            parts[j] = re.sub(r'(?<!\\)\|', r'\\|', parts[j])
            parts[j] = re.sub(r'(?<=\w)_(?!\w)', r'\\_', parts[j])
        lines[i] = re.sub(r'^(\s*)\\\* ', r'\1* ', ''.join(parts))

def separate_docstring_blocks(app, what, name, obj, options, lines):
    """Add required RST block boundaries after Napoleon's field conversion."""
    result = []
    bullet_indent = None
    bullet_start = None
    literal_indent = None
    for line in lines:
        indent = len(line) - len(line.lstrip())
        if literal_indent is not None:
            if not line.strip() or indent > literal_indent:
                result.append(line)
                continue
            literal_indent = None
        if line.rstrip().endswith('::') or re.match(r'\s*\.\. (?:code|code-block)::', line):
            literal_indent = indent
            bullet_indent = None
            result.append(line)
            continue
        line = re.sub(r'^(\s*(?:[-*+]|\d+[.)]))\s+', r'\1 ', line)
        bullet = re.match(r'^(\s*)(?:[-*+] |\d+[.)] )', line)
        if bullet:
            bullet_indent = bullet.end()
            bullet_start = len(bullet.group(1))
            if result and result[-1].strip() and (len(bullet.group(1)) > len(result[-1]) - len(result[-1].lstrip()) or not re.match(r'\s*(?:[-*+] |\d+[.)] )', result[-1])):
                result.append('')
        elif line.strip() and bullet_indent is not None:
            indent = len(line) - len(line.lstrip())
            if indent > bullet_start:
                line = ' ' * bullet_indent + line.lstrip()
            else:
                bullet_indent = None
        else:
            bullet_indent = None
        if result and line.strip() and result[-1].strip():
            prev = result[-1]
            indent = len(line) - len(line.lstrip())
            prev_indent = len(prev) - len(prev.lstrip())
            # Retain field, directive and list continuations; otherwise an
            # indented example/paragraph needs an explicit block boundary.
            if indent > prev_indent and not (prev.rstrip().endswith('::') or re.match(r'\s*(?:[-*+] |\d+[.)] |:\w+|\.\. )', prev)):
                result.append('')
            elif indent < prev_indent:
                result.append('')
            elif re.match(r'\s*[-+] ', prev) and not re.match(r'\s*[-+] ', line) and indent == prev_indent:
                result.append('')
        result.append(line)
    lines[:] = result

def generate_api_pages(app):
    """Generate canonical module RST and an exclusion inventory for Sphinx.

    Input: a Sphinx app with srcdir pointing to this checkout's docs.
    Output: deterministic files under docs/api, which is gitignored.
    AST reading does not execute mission workflows or import optional runtimes.
    """
    docs = Path(app.srcdir)
    root = docs.parent
    target = docs / "api"
    target.mkdir(exist_ok=True)
    generated_module_pages = set()
    modules, excluded = [], []
    legacy_modules = {compatibility_name(key) for key in COMPATIBILITY_MODULES}
    for path in sorted((root / "packages").glob("*/src/jinwu/**/*.py")):
        namespace = path.relative_to(root / "packages").parts[2:]
        module = ".".join(namespace)[:-3]
        entry = "_EXPORTS" if module in {"jinwu.io.__init__", "jinwu.reporting.__init__"} else None
        if entry:
            module = module.removesuffix(".__init__")
        reason = None
        if "_vendor" in namespace:
            reason = "第三方冻结实现；公开包装见 MVT / targeted search"
        elif module.startswith("jinwu.io.") or module.startswith("jinwu.ogip.io."):
            reason = "公开读写接口见 jinwu.io"
        elif not entry and path.name in {"__init__.py", "__main__.py"}:
            reason = "包导出或 CLI；对象在定义模块记录，CLI 见流程指南"
        elif module in legacy_modules:
            reason = "兼容转发；见旧模块路径和规范定义"
        elif module in {"jinwu.fermi.gbm.GBMObservation", "jinwu.swift.bat.BATObservation"}:
            reason = "兼容转发；见版本兼容说明和规范模块"
        elif module == "jinwu.physics.radiation":
            reason = "仅导入 naima 第三方模型，没有 JinWu 自定义接口"
        tree = ast.parse(path.read_text())
        names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_")]
        if entry:
            exports = next(node.value for node in tree.body
                           if isinstance(node, ast.Assign)
                           and any(isinstance(n, ast.Name) and n.id == entry for n in node.targets))
            names = [name for name in ast.literal_eval(exports) if not name.startswith("_")]
        if reason or not names:
            excluded.append({"module": module, "source": str(path.relative_to(root)), "reason": reason or "没有本模块定义的公共函数或类"})
            continue
        if module in {"jinwu.time", "jinwu.gti", "jinwu.photometry", "jinwu.settings"}:
            category = "core"
        elif module.startswith("jinwu.cluster"):
            category = "host"
        elif module.startswith("jinwu.model"):
            category = "model"
        else:
            category = module.split(".")[1]
        content = f"{module}\n{'=' * len(module)}\n\n"
        content += "参数、返回值和单位来自当前源码。构建不执行科学计算；适用条件见使用指南。\n\n"
        content += f".. automodule:: {module}\n   :members: {', '.join(names)}\n   :ignore-module-all:\n   :undoc-members:\n   :show-inheritance:\n"
        if entry:
            content += "   :imported-members:\n"
        if module == "jinwu.ogip.events":
            content += "\n.. autoclass:: jinwu.ogip.events.timescale\n"
            names.append("timescale")
        if module == "jinwu.integrations.xselect":
            for node in tree.body:
                if not isinstance(node, ast.ImportFrom) or node.module not in {"jinwu.ogip.events", "libxselect"}:
                    continue
                for alias in node.names:
                    name = alias.name
                    if name in {"EventData", "XSelectProductKind", "XSelectRole"} or name.startswith("_"):
                        continue
                    directive = "autoclass" if name.startswith("XSelect") else "autofunction"
                    content += f"\n.. {directive}:: {module}.{name}\n"
                    names.append(name)
        page = target / f"module-{module}.rst"
        page.write_text(content)
        generated_module_pages.add(page)
        modules.append({"module": module, "source": str(path.relative_to(root)), "category": category, "public_definitions": names})
    content = "按模块浏览 API\n============================\n\n公共对象在定义模块中记录；顶层包导出是便捷导入入口。\n\n"
    for key, title in CATEGORIES:
        rows = [m for m in modules if m["category"] == key]
        if rows:
            content += f"{title}\n{'-' * len(title) * 2}\n\n.. toctree::\n   :maxdepth: 1\n\n"
            content += "".join(f"   module-{m['module']}\n" for m in rows) + "\n"
    (target / "modules.rst").write_text(content)

    legacy = "旧模块路径\n================\n\n历史引用链接至相应的规范定义。\n\n"
    legacy += ".. toctree::\n   :maxdepth: 1\n\n"
    for module in COMPATIBILITY_MODULES:
        name = compatibility_name(module)
        page = compatibility_page(module)
        legacy += f"   {Path(page).name}\n"
        content = f"{name}\n{'=' * len(name)}\n\n.. py:module:: {name}\n\n"
        content += "旧路径对应的规范入口及当前签名见下列定义。\n"
        path = docs / f"{page}.rst"
        path.write_text(content)
        generated_module_pages.add(path)
    for stale in target.glob("module-jinwu.*.rst"):
        if stale not in generated_module_pages:
            stale.unlink()
    (target / "compatibility_modules.rst").write_text(legacy)
    (target / "inventory.json").write_text(json.dumps({"modules": modules, "excluded": excluded}, ensure_ascii=False, indent=2))

def setup(app):
    app.connect("builder-inited", generate_api_pages)
    app.connect("env-updated", register_compatibility_objects)
    app.connect("doctree-resolved", render_compatibility_objects)
    app.connect("autodoc-process-docstring", normalize_docstrings, priority=400)
    app.connect("autodoc-process-docstring", separate_docstring_blocks, priority=800)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}
