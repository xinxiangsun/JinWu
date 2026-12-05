"""Query and parse the Galactic hydrogen column density service."""

def _parse_nhtot_response(html, coord_str=""):
    """解析 nhtot 的 ASCII 表响应 / Parse the nhtot HTML-embedded ASCII table.

    html 为响应文本，coord_str 仅用于错误说明；不联网。定位第一段 +===+
    之间以 J/B 坐标开头的数据行，读取坐标及八个平均/加权字段。
    No network I/O. Locate a J/B-prefixed coordinate row inside the first +===+
    table and parse coordinates plus eight mean/weighted fields. coord_str labels errors.

    返回 dict，始终有 ok。表结构失败时 ok=False、error 与 None 字段；
    可解析数据行时 ok=True，但个别无法转换的数值仍为 None。因此 ok
    不等于已验证所有柱密度字段；更严格验证交给 galactic.resolve。
    Return dict with ok; malformed structure gives ok=False/error/None fields.
    A parsed row can have ok=True while individual numeric fields are None. This
    is not full physical validation; galactic.resolve applies stricter checks."""
    import re

    _NONE = {
        'ra': None, 'dec': None,
        'ebv_mean': None, 'ebv_weighted': None,
        'nhi_mean': None, 'nhi_weighted': None,
        'nh2_mean': None, 'nh2_weighted': None,
        'nhtot_mean': None, 'nhtot_weighted': None,
    }

    def _num(s):
        """尝试解析浮点字段 / Parse float fields, returning None for conversion failures.

        当前不筛除 NaN/inf，后续有效性校验由调用方负责。
        Nonfinite values are not rejected here; subsequent validation belongs to callers."""
        try:
            return float(s)
        except (ValueError, TypeError):
            return None

    lines = html.split('\n')

    # Locate data row between the first and second +===+ separator rows.
    # The data row is the first line after the opening === that contains
    # both a pipe and a celestial coordinate prefix (J or B).
    data_line = None
    after_header = False
    for line in lines:
        if '+===' in line:
            if not after_header:
                after_header = True   # opening === row, data follows
            else:
                break                 # closing === row, stop
        elif after_header and '|' in line:
            stripped = line.strip()
            # Confirm this looks like a data row: starts with J/B prefix
            # (possibly after an optional leading | from old-style tables)
            if stripped and re.match(r'^\|?\s*[JB]\s', stripped):
                data_line = line
                break

    if data_line is None:
        return {**_NONE, 'ok': False,
                'error': f'No data row found for {coord_str}'}

    # Split on | and drop empty fields (fix: leading/trailing | robustness)
    fields = [f.strip() for f in data_line.split('|') if f.strip()]

    if len(fields) < 9:
        return {**_NONE, 'ok': False,
                'error': f'Expected >=9 fields, got {len(fields)} for {coord_str}'}

    # Parse position from fields[0] (fix: strict prefix removal)
    pos = fields[0]
    ra_str, dec_str = None, None
    if pos:
        pos_clean = pos
        for prefix in ('J ', 'B '):
            if pos_clean.startswith(prefix):
                pos_clean = pos_clean[len(prefix):]
                break
        parts = pos_clean.split(',')
        if len(parts) == 2:
            ra_str, dec_str = parts[0].strip(), parts[1].strip()

    return {
        'ok': True,
        'ra': ra_str,
        'dec': dec_str,
        'ebv_mean': _num(fields[1]),
        'ebv_weighted': _num(fields[2]),
        'nhi_mean': _num(fields[3]),
        'nhi_weighted': _num(fields[4]),
        'nh2_mean': _num(fields[5]),
        'nh2_weighted': _num(fields[6]),
        'nhtot_mean': _num(fields[7]),
        'nhtot_weighted': _num(fields[8]),
    }


def nhtot(ra, dec, equinox=2000, timeout=30.0):
    """查询 Swift/UKSSDC 银河柱密度 / Query the Swift/UKSSDC Galactic NH service.

    ra/dec 可为十进制度或服务支持的 sexagesimal 字符串；equinox 默认
    2000，timeout 为网络超时秒数。POST 到 donhtot.php，再调用纯解析器。
    Accept decimal-degree coordinates or service-supported sexagesimal strings;
    equinox defaults to 2000 and timeout is seconds. POST to donhtot.php, then
    parse the ASCII table response. No local coordinate validation or cache is used.

    返回 ok、坐标、E(B-V) 平均/加权值（mag）、HI/H2/总氢平均/加权柱密度
    （atoms cm^-2）。网络失败返回 ok=False/error/None；表结构解析失败
    还打印消息；ok=True 时个别无法转换字段仍可能为 None。
    Return ok, coordinates, mean/weighted E(B-V) in mag, and HI/H2/total columns
    in atoms cm^-2. Network failures return ok=False/error/None; structural parsing
    failures also print a message. Individual numeric fields may remain None even
    when ok=True. Use resolve_galactic_absorption for validated cached results.

    服务采用 Willingale et al. (2013), MNRAS 431, 394 的口径；实际返回值
    以本次查询为准，不使用示例数值作为固定柱密度。
    The service uses the Willingale et al. (2013) convention; actual values come
    from the current query, not a fixed example column.
    参考 / Reference: https://www.swift.ac.uk/analysis/nhtot/"""
    import urllib.request
    import urllib.parse

    coord_str = f"{ra} {dec}"

    params = urllib.parse.urlencode({
        'Coords': coord_str,
        'equinox': str(equinox),
        'ascii': '1',
        'jsOn': '1',
        'obname': '',
        'MAX_FILE_SIZE': '1000000',
    }).encode('ascii')

    url = "https://www.swift.ac.uk/analysis/nhtot/donhtot.php"

    try:
        req = urllib.request.Request(url, data=params)
        with urllib.request.urlopen(req, timeout=float(timeout)) as resp:
            html = resp.read().decode('utf-8', errors='replace')
    except Exception as e:
        return {
            'ok': False, 'error': str(e),
            'ra': None, 'dec': None,
            'ebv_mean': None, 'ebv_weighted': None,
            'nhi_mean': None, 'nhi_weighted': None,
            'nh2_mean': None, 'nh2_weighted': None,
            'nhtot_mean': None, 'nhtot_weighted': None,
        }

    result = _parse_nhtot_response(html, coord_str)
    if not result.get('ok'):
        print(f"nhtot: parse failed for {coord_str}: {result.get('error', 'unknown')}")
    return result
