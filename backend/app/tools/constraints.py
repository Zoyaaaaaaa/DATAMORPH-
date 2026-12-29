"""Deterministic prompt specification parser and synthetic dataset validator."""

from __future__ import annotations

import re
import numpy as np
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


def _to_python_type(val):
    """Convert numpy types to Python native types."""
    if isinstance(val, (np.integer, np.int64, np.int32)):
        return int(val)
    elif isinstance(val, (np.floating, np.float64, np.float32)):
        return float(val)
    elif isinstance(val, np.ndarray):
        return val.tolist()
    return val


def extract_target_rows(text: str) -> Optional[int]:
    """Extract requested synthetic row/record count from natural language."""
    if not text:
        return None

    patterns = [
        r"\b(?:generate|produce|synthesize|create|make|output|return)\s+(?:exactly\s+|about\s+|around\s+|approx(?:imately)?\s+)?((?:\d{1,3}(?:,\d{3})+|\d+))\b",
        r"\b(?:exactly)\s+((?:\d{1,3}(?:,\d{3})+|\d+))\s+(?:synthetic\s+)?(?:[a-zA-Z_-]+\s+){0,3}(?:records?|rows?|samples?|entries|items)\b",
        r"\b((?:\d{1,3}(?:,\d{3})+|\d+))\s+(?:synthetic\s+)?(?:[a-zA-Z_-]+\s+){0,3}(?:records?|rows?|samples?|entries|items)\b",
        r"(?:number\s+of\s+records|record\s+count|target\s+rows)\s*[:=]\s*((?:\d{1,3}(?:,\d{3})+|\d+))\b",
    ]
    for pat in patterns:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            val = int(m.group(1).replace(",", ""))
            if val >= 0:
                return val
    return None


def _clean_col_name(raw: str) -> str:
    col = raw.strip().strip("`\"'.,;:").lower()
    col = re.sub(r"\s+", "_", col)
    col = re.sub(r"[^a-z0-9_]", "", col)
    return col


_INLINE_SECTION_HEADER_RE = re.compile(
    r"(?<=\S)[ \t]+((?:each\s+(?:record|row|item)\s+(?:must|should)\s+(?:contain|include|have)"
    r"|business\s+constraints|constraints|conditions|requirements|output(?:\s+format)?)\s*:)",
    re.IGNORECASE,
)
_INLINE_BULLET_MARKER_RE = re.compile(r"(?:^|[ \t])(?:[-•]|\d+[.)])[ \t]+[a-zA-Z]")
_INLINE_HEADER_COLON_BULLET_RE = re.compile(r":\s*(?:[-•]|\d+[.)])\s+[a-zA-Z]")
_INLINE_BULLET_SPLIT_RE = re.compile(r"[ \t]+(?=(?:[-•]|\d+[.)])[ \t]+[a-zA-Z])")


def _normalize_prompt_lines(text: str) -> List[str]:
    """Split multi-line text while recovering inline bulleted specs if newlines were stripped."""
    if not text:
        return []
    normalized = _INLINE_SECTION_HEADER_RE.sub(r"\n\1", text)
    out_lines: List[str] = []
    for raw_line in normalized.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if (
            _INLINE_HEADER_COLON_BULLET_RE.search(line)
            or len(_INLINE_BULLET_MARKER_RE.findall(line)) >= 2
            or "•" in line
        ):
            line = re.sub(r":\s*(?=(?:[-•]|\d+[.)])\s+[a-zA-Z])", ":\n", line)
            line = _INLINE_BULLET_SPLIT_RE.sub("\n", line)
            for part in line.splitlines():
                part_s = part.strip()
                if part_s:
                    out_lines.append(part_s)
        else:
            out_lines.append(line)
    return out_lines


def extract_explicit_columns(text: str) -> Tuple[List[str], bool]:
    """Extract explicitly requested column names from bulleted, numbered, or inline text.

    Returns (columns, is_strict_schema) where is_strict_schema=True means the
    user explicitly enumerated the exact fields (do not add or substitute columns).
    """
    if not text:
        return [], False

    lines = _normalize_prompt_lines(text)
    header_pat = re.compile(
        r"(?:\b(?:following\s+)?(?:fields|columns|schema|attributes|keys)\b"
        r"|\bmust\s+(?:contain|include|have)\b"
        r"|\beach\s+(?:record|row|item)\s+(?:must\s+|should\s+)?(?:contain|include|have)\b)",
        re.IGNORECASE,
    )

    # 1. Look for a multi-line bulleted / numbered field list after a schema header line
    for idx, line in enumerate(lines):
        if header_pat.search(line):
            after_colon = ""
            if ":" in line:
                after_colon = line.split(":", 1)[1].strip()
            # Skip if this is an "one of" list (e.g., "Room type must be one of Standard, Deluxe, Suite")
            if after_colon and "," in after_colon and not re.search(r"\b(?:one\s+of|must\s+be\s+one|allowed\s+values)\b", line_lower:=line.lower()):
                inline_cols = [_clean_col_name(c) for c in after_colon.split(",")]
                inline_cols = [c for c in inline_cols if c and len(c) <= 35]
                if len(inline_cols) >= 2:
                    return inline_cols, True

            collected: List[str] = []
            for next_line in lines[idx + 1:]:
                stripped = next_line.strip()
                if not stripped:
                    # Allow blank line right after header before list starts
                    if collected:
                        break
                    continue
                # Stop at next major section header (e.g. "3. Conditions:" or "Business constraints:")
                if stripped.endswith(":") and not re.match(r"^(?:[-*•]|\d+[.)])\s*[a-z_]+$", stripped):
                    break
                if re.match(r"^\d+\.\s+[A-Z][a-z]+\s+[a-z]+", stripped):
                    break
                m_item = re.match(
                    r"^(?:[-*•]+|\d+[.)])\s*`?([a-zA-Z][a-zA-Z0-9_]{0,35}|[a-zA-Z]+(?:\s+[a-zA-Z0-9_]+){0,2})`?(?:\s*[:\-–]\s*.+|\s*\([^)]*\))?\s*$",
                    stripped,
                )
                if m_item:
                    col = _clean_col_name(m_item.group(1))
                    if col and col not in collected:
                        collected.append(col)
                elif collected:
                    break
            if len(collected) >= 2:
                return collected, True

    # 2. Inline phrase: e.g. "with age, gender, blood pressure, cholesterol, condition, status"
    # Skip if this is an "one of" list (e.g., "must be one of Standard, Deluxe, Suite")
    inline_match = re.search(
        r"(?:columns|fields|schema|including|with)\s*[:=]?\s*([a-zA-Z0-9_,\s]+?)(?:\.|\n|$)",
        text,
        re.IGNORECASE,
    )
    if inline_match:
        # Extract the matched text and check if it's an "one of" list
        matched_text = inline_match.group(0).lower()
        if not re.search(r"\b(?:one\s+of|must\s+be\s+one|allowed\s+values)\b", matched_text):
            raw_cols = [_clean_col_name(c) for c in inline_match.group(1).split(",")]
            raw_cols = [c for c in raw_cols if c and len(c) <= 35]
            if len(raw_cols) >= 3:
                return raw_cols, False

    return [], False


def _parse_num(s: str) -> float:
    return float(s.replace(",", "").strip())


def _is_int_token(s: str) -> bool:
    return "." not in s.strip()


class AmbiguousConstraintError(ValueError):
    """Raised when a constraint cannot be associated safely with one field."""


def _column_mentions(line: str, columns: List[str]) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    for col in columns:
        aliases = {col.lower(), col.lower().replace("_", " ")}
        found = []
        for alias in aliases:
            match = re.search(
                rf"(?<!\w){re.escape(alias)}(?!\w)",
                line,
                re.IGNORECASE,
            )
            if match:
                found.append(match)
        if found:
            match = min(found, key=lambda item: item.start())
            mentions.append((match.start(), match.end(), col))

    mentions.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    non_overlapping: list[tuple[int, int, str]] = []
    for mention in mentions:
        if non_overlapping and mention[0] < non_overlapping[-1][1]:
            continue
        non_overlapping.append(mention)
    return non_overlapping


def extract_field_constraints(text: str, columns: List[str]) -> Dict[str, Dict[str, Any]]:
    """Parse per-field business rules and global constraints from prompt text.

    Constraints are only applied to columns that are explicitly mentioned
    in the context of that constraint.
    """
    constraints: Dict[str, Dict[str, Any]] = {}
    if not text:
        return constraints

    global_non_null = bool(
        re.search(
            r"\b(?:no\s+null|non-?null|valid,?\s+non-null|all\s+fields\s+must\s+have\s+valid(?:\s*,\s*non-null)?\s+values)\b",
            text,
            re.IGNORECASE,
        )
    )
    global_no_dup_id = bool(
        re.search(r"\b(?:no\s+duplicate|unique)\b", text, re.IGNORECASE)
    )

    known_cols = list(columns)
    for col in known_cols:
        constraints[col] = {}
        if global_non_null:
            constraints[col]["non_null"] = True

    for raw_line in _normalize_prompt_lines(text):
        line = raw_line.strip()
        if not line:
            continue
        line_lower = line.lower()

        # If bullet starts with "- col_name: ...", bind constraints specifically to that column.
        m_bullet_col = re.match(
            r"^(?:[-*•]+|\d+[.)])\s*`?([a-zA-Z][a-zA-Z0-9_ ]{1,35}?)`?\s*[:\-–]",
            line,
        )
        mentions = _column_mentions(line_lower, known_cols)
        matched_cols: List[str] = [item[2] for item in mentions]
        if m_bullet_col:
            bullet_clean = _clean_col_name(m_bullet_col.group(1))
            bullet_matches = [c for c in known_cols if c.lower() == bullet_clean]
            if bullet_matches:
                matched_cols = bullet_matches
                mentions = [item for item in mentions if item[2] in matched_cols]

        if not matched_cols:
            continue

        field_segments: dict[str, str] = {}
        for index, (start, _end, col) in enumerate(mentions):
            stop = mentions[index + 1][0] if index + 1 < len(mentions) else len(line)
            field_segments[col] = line[start:stop]

        range_pattern = re.compile(
            r"(?:between|from)\s+[\d,]+(?:\.\d+)?\s+(?:and|to|-)\s+[\d,]+(?:\.\d+)?"
            r"|\b\d[\d,]*(?:\.\d+)?\s*[-–]\s*\d[\d,]*(?:\.\d+)?\b",
            re.IGNORECASE,
        )
        date_pattern = re.compile(
            r"(?:between|from)\s+\d{4}-\d{2}-\d{2}\s+(?:and|to|-)\s+\d{4}-\d{2}-\d{2}",
            re.IGNORECASE,
        )
        if len(matched_cols) > 1:
            has_range = bool(range_pattern.search(line))
            has_date_range = bool(date_pattern.search(line))
            if (has_range or has_date_range) and any(
                not range_pattern.search(field_segments.get(col, ""))
                and not date_pattern.search(field_segments.get(col, ""))
                for col in matched_cols
            ):
                raise AmbiguousConstraintError(
                    f"Could not associate every range in '{line}' with a single field. "
                    "Put each field's constraint on its own line."
                )

        # Skip pure cross-column rule lines when extracting single-column ranges/enums
        if len(matched_cols) >= 2 and re.search(
            r"\b(?:must\s+be\s+(?:after|before|greater\s+than|less\s+than)|must\s+match)\b",
            line_lower,
        ):
            continue

        for col in matched_cols:
            fc = constraints.setdefault(col, {})
            constraint_line = field_segments.get(col, line) if len(matched_cols) > 1 else line
            constraint_line_lower = constraint_line.lower()
            col_pat = r"[ _]+".join(re.escape(part) for part in col.lower().split("_"))

            if "unique" in constraint_line_lower or "no duplicate" in constraint_line_lower:
                fc["unique"] = True
            if "not null" in constraint_line_lower or "no null" in constraint_line_lower or "non-null" in constraint_line_lower or "required" in constraint_line_lower:
                fc["non_null"] = True

            # 1. ID format example e.g. "format EMP001, EMP002" or "format: PAT001, PAT002"
            # This should take precedence over generic digit_length patterns
            if "id" in col.lower() or "code" in col.lower() or "format" in line_lower:
                m_fmt = re.search(
                    r"(?:format|pattern|like|e\.g\.)\s*[:=]?\s*([A-Za-z]{1,15}[-_]?)(\d{2,6})\b",
                    constraint_line,
                )
                if m_fmt:
                    prefix = m_fmt.group(1)
                    digits = m_fmt.group(2)
                    width = len(digits)
                    fc["id_prefix"] = prefix
                    fc["id_width"] = width
                    fc["id_regex"] = rf"^{re.escape(prefix)}\d{{{width}}}$"
                    fc["unique"] = True
                    # Mark that we have an explicit ID format to prevent override
                    fc["_explicit_id_format"] = True
                else:
                    m_fmt_words = re.search(
                        r"format\s+([A-Za-z]{1,15}[-_]?)\s+followed\s+by\s+(\d{1,2})\s+digits?\b",
                        constraint_line,
                        re.IGNORECASE,
                    )
                    if m_fmt_words:
                        prefix = m_fmt_words.group(1)
                        width = int(m_fmt_words.group(2))
                        fc["id_prefix"] = prefix
                        fc["id_width"] = width
                        fc["id_regex"] = rf"^{re.escape(prefix)}\d{{{width}}}$"
                        fc["unique"] = True
                        fc["_explicit_id_format"] = True

            # 2. Allowed categorical values
            m_enum = re.search(
                r"(?:must\s+be\s+one\s+of|one\s+of|allowed\s+values(?:\s+are)?|valid\s+values(?:\s+are)?)\s*[:=]?\s*([^\n.;]+)",
                constraint_line,
                re.IGNORECASE,
            )
            if not m_enum and m_bullet_col and ":" in constraint_line:
                rhs = constraint_line.split(":", 1)[1].strip().rstrip(".")
                if (
                    "," in rhs
                    and not re.search(r"\b(?:format|between|from|e\.g\.|etc|must|matching)\b|->", rhs, re.IGNORECASE)
                    and "(" not in rhs
                ):
                    m_enum_rhs = rhs
                else:
                    m_enum_rhs = None
            else:
                m_enum_rhs = m_enum.group(1).strip() if m_enum else None

            if m_enum_rhs:
                parts = re.split(r"\s*,\s*(?:\bor\b\s+)?|\s+\bor\b\s+", m_enum_rhs)
                vals = [p.strip().strip("\"'`") for p in parts if p.strip().strip("\"'`")]
                if len(vals) >= 2 and all(len(v) <= 35 for v in vals) and not any("->" in v or "etc" in v.lower() for v in vals):
                    fc["allowed_values"] = vals

            # 2b. Exact N-digit format e.g. "10-digit phone number", "must be exactly 10 digits", "5-digit ZIP code"
            # Skip if we already have an explicit ID format (e.g., "ORD001" format)
            if not fc.get("_explicit_id_format"):
                m_digits = re.search(r"\b(?:exactly\s+)?(\d+)[-\s]*digits?\b", constraint_line_lower)
                if m_digits:
                    n_dig = int(m_digits.group(1))
                    if 1 <= n_dig <= 20:
                        fc["digit_length"] = n_dig
                        fc["pattern"] = rf"^\d{{{n_dig}}}$"

            # 2c. Exact N-letter format e.g. "2-letter state code", "2 uppercase letters"
            m_alpha = re.search(r"\b(?:exactly\s+)?(\d+)[-\s]*(?:(uppercase|lowercase)\s+)?letters?\b", constraint_line_lower)
            if m_alpha and not fc.get("allowed_values"):
                n_alpha = int(m_alpha.group(1))
                if 1 <= n_alpha <= 20:
                    case_hint = m_alpha.group(2)
                    if not case_hint:
                        if "uppercase" in constraint_line_lower:
                            case_hint = "upper"
                        elif "lowercase" in constraint_line_lower:
                            case_hint = "lower"
                    fc["alpha_length"] = n_alpha
                    if case_hint == "upper":
                        fc["alpha_case"] = "upper"
                        fc["pattern"] = rf"^[A-Z]{{{n_alpha}}}$"
                    elif case_hint == "lower":
                        fc["alpha_case"] = "lower"
                        fc["pattern"] = rf"^[a-z]{{{n_alpha}}}$"
                    else:
                        fc["pattern"] = rf"^[A-Za-z]{{{n_alpha}}}$"

            # 2d. Email format hint e.g. "Valid email format" / "contain @ and . characters"
            if (
                ("email" in col.lower() and ("valid email" in constraint_line_lower or "email format" in constraint_line_lower or "@" in constraint_line_lower))
                or ("contain @" in constraint_line_lower and "." in constraint_line_lower)
            ):
                fc["format_type"] = "email"
                fc["pattern"] = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"

            # 3. Date range e.g. "between 2026-09-01 and 2026-12-31"
            m_date = re.search(
                r"(?:between|from)\s+(\d{4}-\d{2}-\d{2})\s+(?:and|to|-)\s+(\d{4}-\d{2}-\d{2})",
                constraint_line,
                re.IGNORECASE,
            )
            if m_date:
                if re.search(rf"\b{col_pat}\b", constraint_line_lower):
                    fc["date_min"] = m_date.group(1)
                    fc["date_max"] = m_date.group(2)
                continue

            # 4. Numeric range e.g. "between 1 and 6" or "between 2000 and 100000"
            line_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", constraint_line)
            m_num = re.search(
                r"(?:between|from)\s+([\d,]+(?:\.\d+)?)\s+(?:and|to|-)\s+([\d,]+(?:\.\d+)?)",
                line_no_dates,
                re.IGNORECASE,
            )
            if not m_num:
                m_num = re.search(
                    r"\b(\d[\d,]*(?:\.\d+)?)\s*[-–]\s*(\d[\d,]*(?:\.\d+)?)\b",
                    line_no_dates,
                )
            if m_num:
                if re.search(rf"\b{col_pat}\b", constraint_line_lower):
                    lo_s, hi_s = m_num.group(1), m_num.group(2)
                    lo, hi = _parse_num(lo_s), _parse_num(hi_s)
                    is_int = _is_int_token(lo_s) and _is_int_token(hi_s)
                    fc["min"] = int(lo) if is_int else lo
                    fc["max"] = int(hi) if is_int else hi
                    fc["is_int"] = is_int

    if global_no_dup_id:
        for col in known_cols:
            if "id" in col.lower():
                constraints.setdefault(col, {})["unique"] = True

    return {k: v for k, v in constraints.items() if v}


def extract_cross_column_rules(text: str, columns: List[str]) -> List[Dict[str, str]]:
    """Extract cross-column comparison/ordering rules like 'check_out_date must be after check_in_date'."""
    if not text or not columns:
        return []

    rules: List[Dict[str, str]] = []
    cols_lower = {c.lower(): c for c in columns}

    op_patterns = [
        (r"must\s+be\s+(?:strictly\s+)?(?:after|later\s+than|greater\s+than)\b", ">"),
        (r"must\s+be\s+(?:strictly\s+)?(?:before|earlier\s+than|less\s+than)\b", "<"),
        (r"must\s+be\s+(?:on\s+or\s+after|greater\s+than\s+or\s+equal\s+to|at\s+least)\b", ">="),
        (r"must\s+be\s+(?:on\s+or\s+before|less\s+than\s+or\s+equal\s+to|at\s+most)\b", "<="),
    ]

    for raw_line in _normalize_prompt_lines(text):
        line = raw_line.strip().lower()
        if not line:
            continue
        # Skip lines that look like refinement messages or error reports
        if re.search(r"\b(?:refinement|violation|error|failed)\b", line):
            continue

        # Year-gap rule: e.g. "Age at registration must be >= 18 years" or "<col1> >= 18 years after <col2>"
        m_age = re.search(
            r"\bage(?:\s+at\s+([a-z_]+))?\s+(?:must\s+be\s+)?(?:>=|at\s+least)\s*(\d+)\s*years?\b",
            line,
        )
        if m_age:
            years_val = m_age.group(2)
            event_hint = m_age.group(1) or ""
            birth_cols = [c for c in columns if any(k in c.lower() for k in ("birth", "dob"))]
            date_cols = [c for c in columns if ("date" in c.lower() or "time" in c.lower()) and c not in birth_cols]
            event_col = None
            if event_hint:
                event_col = next((c for c in date_cols if event_hint in c.lower()), None)
            if not event_col and len(date_cols) == 1:
                event_col = date_cols[0]
            if birth_cols and event_col:
                rule = {"left": event_col, "op": "min_years_after", "right": birth_cols[0], "years": years_val}
                if rule not in rules:
                    rules.append(rule)
                continue

        # Find ordered column mentions on this line
        mentions: List[Tuple[int, str]] = []
        for cl, orig in cols_lower.items():
            m = re.search(rf"\b{re.escape(cl)}\b", line)
            if m:
                mentions.append((m.start(), orig))
        mentions.sort(key=lambda x: x[0])

        if len(mentions) >= 2:
            left_col = mentions[0][1]
            right_col = mentions[1][1]
            left_pos = mentions[0][0]
            right_pos = mentions[1][0]
            between_text = line[left_pos:right_pos]

            for pat, op in op_patterns:
                if re.search(pat, between_text):
                    rule = {"left": left_col, "op": op, "right": right_col}
                    if rule not in rules:
                        rules.append(rule)
                    break

    return rules


def extract_paired_dependencies(text: str, columns: List[str]) -> List[Dict[str, Any]]:
    """Extract correlated/matching column dependencies & explicit A -> B mappings."""
    if not text or not columns:
        return []

    deps: Dict[Tuple[str, str], Dict[str, Any]] = {}
    cols_lower = {c.lower(): c for c in columns}

    for raw_line in _normalize_prompt_lines(text):
        line = raw_line.strip()
        if not line:
            continue
        line_lower = line.lower()

        if not re.search(r"\b(?:match(?:ing)?|correspond|mapped|based\s+on)\b|->", line_lower):
            continue

        # Find column mentions in order
        mentions: List[Tuple[int, str]] = []
        for cl, orig in cols_lower.items():
            m = re.search(rf"\b{re.escape(cl)}\b", line_lower)
            if m:
                mentions.append((m.start(), orig))
        mentions.sort(key=lambda x: x[0])

        if len(mentions) >= 2:
            # Determine source (key) -> target order:
            # If line starts with "target_col: ... match(es/ing) ... source_col", key is source_col
            col_a, col_b = mentions[0][1], mentions[1][1]
            if re.search(rf"\b{re.escape(col_a.lower())}\b.*\b(?:must\s+)?match(?:es|ing)?\b(?:\s+the)?\s+\b{re.escape(col_b.lower())}\b", line_lower):
                key_col, val_col = col_b, col_a
            else:
                key_col, val_col = col_a, col_b

            entry = deps.setdefault((key_col, val_col), {"columns": [key_col, val_col], "mapping": {}, "source": "prompt"})

            # Extract any explicit "LeftVal -> RightVal" (or "LeftVal -> V1/V2/V3") examples on the same line
            for m_pair in re.finditer(r"([A-Za-z0-9 .'-]{2,35}?)\s*->\s*([A-Za-z0-9 /.'-]{1,80})(?=[,);\n]|$)", line):
                src_v = re.sub(r"^(?:e\.g\.|for example|such as)\s*[,:]?\s*", "", m_pair.group(1).strip(), flags=re.IGNORECASE).strip()
                tgt_raw = m_pair.group(2).strip()
                if src_v and tgt_raw:
                    if "/" in tgt_raw:
                        opts = [o.strip() for o in tgt_raw.split("/") if o.strip()]
                        entry["mapping"][src_v] = opts if len(opts) > 1 else (opts[0] if opts else tgt_raw)
                    else:
                        entry["mapping"][src_v] = tgt_raw

    return list(deps.values())


def _format_cell_for_pattern(v: Any) -> str:
    """Convert value to string for pattern matching, preserving date formats."""
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if pd.isna(v):
        return ""
    # Preserve datetime string representation
    if hasattr(v, 'strftime'):
        return v.strftime("%Y-%m-%d")
    return str(v)


def validate_synthetic_dataframe(
    df: pd.DataFrame,
    target_rows: Optional[int],
    required_columns: List[str],
    field_constraints: Dict[str, Dict[str, Any]],
    cross_column_rules: Optional[List[Dict[str, str]]] = None,
    paired_constraints: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Deterministically validate generated synthetic DataFrame against all requirements.

    Returns a dictionary with:
      - passed: bool
      - score: float (0.0 to 1.0, exact passed_checks / total_checks)
      - critical_failures: list[str]
      - checks: list[dict]
    """
    checks: List[Dict[str, Any]] = []
    failures: List[str] = []

    if df is None or df.empty:
        failures.append("Generated dataset is empty.")
        return {"passed": False, "score": 0.0, "critical_failures": failures, "checks": checks}

    # 1. Record count
    if target_rows is not None and target_rows > 0:
        ok = len(df) == target_rows
        checks.append({"check": "record_count", "expected": target_rows, "actual": _to_python_type(len(df)), "passed": ok})
        if not ok:
            failures.append(f"Record count mismatch: expected {target_rows}, got {len(df)}.")

    # 2. Schema compliance (exact required columns if specified)
    if required_columns:
        actual_cols = list(df.columns)
        missing = [c for c in required_columns if c not in actual_cols]
        extra = [c for c in actual_cols if c not in required_columns]
        ok = len(missing) == 0 and len(extra) == 0
        checks.append({
            "check": "schema_columns",
            "expected": required_columns,
            "actual": actual_cols,
            "passed": ok,
        })
        if missing:
            failures.append(f"Missing required columns: {missing}.")
        if extra:
            failures.append(f"Unexpected extra/substituted columns: {extra}.")

    # 3. Field-level constraints
    for col, fc in (field_constraints or {}).items():
        if col not in df.columns:
            continue

        series = df[col]

        if fc.get("non_null"):
            null_cnt = int(series.isna().sum())
            if series.dtype == object:
                null_cnt += int((series.astype(str).str.strip().isin(["", "nan", "None", "null"])).sum())
            ok = null_cnt == 0
            checks.append({"check": f"{col}:non_null", "passed": ok})
            if not ok:
                failures.append(f"Column '{col}' contains {null_cnt} null/empty values.")

        if fc.get("unique"):
            dup_cnt = int(len(series) - series.nunique(dropna=True))
            ok = dup_cnt == 0
            checks.append({"check": f"{col}:unique", "passed": ok})
            if not ok:
                failures.append(f"Column '{col}' contains {dup_cnt} duplicate values.")

        if fc.get("id_regex"):
            pattern = re.compile(fc["id_regex"])
            bad = [_format_cell_for_pattern(v) for v in series.dropna() if not pattern.match(_format_cell_for_pattern(v))]
            ok = len(bad) == 0
            checks.append({"check": f"{col}:id_format", "expected": fc["id_regex"], "passed": ok})
            if not ok:
                failures.append(f"Column '{col}' format violation (e.g. {bad[0]} does not match {fc['id_regex']}).")

        if fc.get("pattern") and fc["pattern"] != fc.get("id_regex"):
            pattern = re.compile(fc["pattern"])
            bad = [_format_cell_for_pattern(v) for v in series.dropna() if not pattern.match(_format_cell_for_pattern(v))]
            ok = len(bad) == 0
            checks.append({"check": f"{col}:pattern", "expected": fc["pattern"], "passed": ok})
            if not ok:
                failures.append(f"Column '{col}' pattern violation (e.g. {bad[0]} does not match {fc['pattern']}).")

        if fc.get("allowed_values"):
            allowed = set(fc["allowed_values"])
            actual_vals = set(series.dropna().astype(str))
            invalid = sorted(actual_vals - allowed)
            ok = len(invalid) == 0
            checks.append({"check": f"{col}:allowed_values", "expected": sorted(allowed), "passed": ok})
            if not ok:
                failures.append(f"Column '{col}' contains invalid values {invalid}; allowed: {sorted(allowed)}.")

        # Date range checked before numeric range
        if "date_min" in fc or "date_max" in fc:
            d_min_s = fc.get("date_min")
            d_max_s = fc.get("date_max")
            parsed_dates = pd.to_datetime(series, errors="coerce")
            if parsed_dates.isna().any():
                failures.append(f"Column '{col}' contains invalid dates.")
                checks.append({"check": f"{col}:date_range", "passed": False})
            else:
                d_min = pd.to_datetime(d_min_s) if d_min_s else None
                d_max = pd.to_datetime(d_max_s) if d_max_s else None
                bad_lo = int((parsed_dates < d_min).sum()) if d_min is not None else 0
                bad_hi = int((parsed_dates > d_max).sum()) if d_max is not None else 0
                ok = (bad_lo + bad_hi) == 0
                checks.append({"check": f"{col}:date_range", "expected": [d_min_s, d_max_s], "passed": ok})
                if not ok:
                    failures.append(f"Column '{col}' has dates outside [{d_min_s}, {d_max_s}].")

        elif ("min" in fc or "max" in fc) and not (
            isinstance(fc.get("min"), str) and "-" in str(fc.get("min"))
        ):
            numeric_vals = pd.to_numeric(series, errors="coerce")
            if numeric_vals.isna().any():
                failures.append(f"Column '{col}' contains non-numeric values.")
                checks.append({"check": f"{col}:numeric_range", "passed": False})
            else:
                lo = fc.get("min")
                hi = fc.get("max")
                bad_lo = int((numeric_vals < lo).sum()) if lo is not None else 0
                bad_hi = int((numeric_vals > hi).sum()) if hi is not None else 0
                ok = (bad_lo + bad_hi) == 0
                checks.append({"check": f"{col}:numeric_range", "expected": [lo, hi], "passed": ok})
                if not ok:
                    failures.append(
                        f"Column '{col}' has values out of range [{lo}, {hi}] "
                        f"(min={_to_python_type(numeric_vals.min())}, max={_to_python_type(numeric_vals.max())})."
                    )

    # 4. Cross-column ordering / comparison rules
    for rule in (cross_column_rules or []):
        left_col = rule.get("left")
        right_col = rule.get("right")
        op = rule.get("op", ">")
        if not left_col or not right_col or left_col not in df.columns or right_col not in df.columns:
            continue

        # Attempt datetime comparison first if either looks like a date column
        # Check column names for date indicators
        date_indicators = ("date", "time", "dob", "birth", "created", "updated", "registered")
        is_date_col = any(ind in left_col.lower() or ind in right_col.lower() for ind in date_indicators)

        l_dt = pd.to_datetime(df[left_col], errors="coerce")
        r_dt = pd.to_datetime(df[right_col], errors="coerce")

        if is_date_col or (not l_dt.isna().any() and not r_dt.isna().any()):
            # Use datetime comparison
            l_cmp, r_cmp = l_dt, r_dt
        else:
            # Fall back to numeric comparison
            l_cmp = pd.to_numeric(df[left_col], errors="coerce")
            r_cmp = pd.to_numeric(df[right_col], errors="coerce")

        if l_cmp.isna().any() or r_cmp.isna().any():
            ok = False
            bad_rows = [_to_python_type(i) for i in range(len(df))]
        else:
            if op == "min_years_after":
                years_req = int(rule.get("years", 18))
                cutoff = r_cmp.apply(
                    lambda d: d.replace(year=d.year + years_req, day=28)
                    if (d.month == 2 and d.day == 29)
                    else d.replace(year=d.year + years_req)
                )
                mask = l_cmp >= cutoff
            elif op == ">":
                mask = l_cmp > r_cmp
            elif op == "<":
                mask = l_cmp < r_cmp
            elif op == ">=":
                mask = l_cmp >= r_cmp
            else:
                mask = l_cmp <= r_cmp
            bad_rows = [_to_python_type(i) for i in df.index[~mask].tolist()]
            ok = len(bad_rows) == 0

        checks.append({
            "check": f"cross_column:{left_col}{op}{right_col}",
            "passed": ok,
        })
        if not ok:
            sample_idx = bad_rows[0]
            failures.append(
                f"Cross-column violation ({left_col} {op} {right_col}) on {len(bad_rows)} row(s), "
                f"e.g. row {sample_idx}: {_to_python_type(df.loc[sample_idx, left_col])} vs {_to_python_type(df.loc[sample_idx, right_col])}."
            )

    # 5. Paired/correlated column consistency rules (e.g. city -> state)
    for dep in (paired_constraints or []):
        dep_cols = dep.get("columns") or []
        mapping = dep.get("mapping") or {}
        if len(dep_cols) < 2 or not mapping:
            continue
        k_col, v_col = dep_cols[0], dep_cols[1]
        if k_col not in df.columns or v_col not in df.columns:
            continue
        mismatches = []
        for idx in df.index:
            kv = _format_cell_for_pattern(df.loc[idx, k_col])
            vv = _format_cell_for_pattern(df.loc[idx, v_col])
            if kv in mapping:
                expected = mapping[kv]
                allowed_targets = {str(x) for x in expected} if isinstance(expected, (list, tuple, set)) else {str(expected)}
                if vv not in allowed_targets:
                    mismatches.append((_to_python_type(idx), kv, vv, expected))
        ok = len(mismatches) == 0
        checks.append({"check": f"paired:{k_col}->{v_col}", "passed": ok})
        if not ok:
            r_idx, kv, vv, exp_v = mismatches[0]
            failures.append(
                f"Paired value mismatch ({k_col} -> {v_col}) on {len(mismatches)} row(s), "
                f"e.g. row {r_idx}: '{kv}' mapped to '{vv}' instead of '{exp_v}'."
            )

    total = len(checks)
    passed_count = sum(1 for c in checks if c["passed"])
    score = round(passed_count / total, 4) if total > 0 else 1.0

    return {
        "passed": len(failures) == 0,
        "score": score,
        "critical_failures": failures,
        "checks": checks,
    }
