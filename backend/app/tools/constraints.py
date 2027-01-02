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


def _column_aliases(col: str, include_plural: bool = False) -> List[str]:
    base = col.lower()
    spaced = base.replace("_", " ")
    aliases = [base, spaced]
    if include_plural:
        for form in (base, spaced):
            if form.endswith("y") and len(form) > 2 and form[-2] not in "aeiou":
                aliases.append(form[:-1] + "ies")
            elif not form.endswith("s"):
                aliases.append(form + "s")
    # Longest first to avoid prefix shadowing
    return sorted(set(aliases), key=len, reverse=True)


def _column_mentions(
    line: str, columns: List[str], include_plural: bool = False
) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    for col in columns:
        found = []
        for alias in _column_aliases(col, include_plural=include_plural):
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


_CONDITIONAL_PREFIX_RE = re.compile(
    r"^(?:[-*•]+|\d+[.)])?\s*(?:if|when|whenever)\b", re.IGNORECASE
)
_FOR_CONDITIONAL_RE = re.compile(
    r"^(?:[-*•]+|\d+[.)])?\s*for\s+[^,]{1,80},\s*.+", re.IGNORECASE
)
_IMPLIES_CONDITIONAL_RE = re.compile(
    r"\b(?:implies|requires\s+that|then\s+(?:the\s+)?)\b", re.IGNORECASE
)


def _build_enum_value_index(
    columns: List[str], field_constraints: Optional[Dict[str, Dict[str, Any]]]
) -> Dict[str, List[Tuple[str, str]]]:
    """Map lowercase enum values -> [(col, canonical_value), ...] for conditional parsing."""
    index: Dict[str, List[Tuple[str, str]]] = {}
    if not field_constraints:
        return index
    for col in columns:
        fc = field_constraints.get(col) or {}
        for v in fc.get("allowed_values") or []:
            v_str = str(v).strip()
            if v_str:
                index.setdefault(v_str.lower(), []).append((col, v_str))
    return index


def _looks_like_subject_qualified_rule(
    line: str,
    columns: List[str],
    enum_index: Dict[str, List[Tuple[str, str]]],
) -> bool:
    """Detect '<EnumVal1> [and <EnumVal2>] <target_col> must be ...' style lines."""
    if not enum_index or not columns:
        return False
    stripped = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", line).strip()
    m_head = re.search(
        r"\s+(?:must\s+(?:not\s+)?be|should\s+(?:not\s+)?be|cannot\s+be|can't\s+be|is\s+not|are\s+not|<=|>=|<|>|!=|==)\b",
        stripped,
        re.IGNORECASE,
    )
    if not m_head:
        return False
    subject = stripped[:m_head.start()].strip()
    mentions = _column_mentions(subject, columns, include_plural=True)
    if not mentions:
        return False
    target_col = mentions[-1][2]
    prefix_part = subject[:mentions[-1][0]].strip()
    if not prefix_part:
        return False
    for val_l, col_pairs in enum_index.items():
        if any(c != target_col for c, _ in col_pairs):
            if re.search(rf"(?<!\w){re.escape(val_l)}(?!\w)", prefix_part, re.IGNORECASE):
                return True
    return False


def _is_conditional_line(
    line: str,
    columns: List[str],
    enum_index: Dict[str, List[Tuple[str, str]]],
) -> bool:
    if _CONDITIONAL_PREFIX_RE.match(line):
        return True
    if _FOR_CONDITIONAL_RE.match(line) and len(_column_mentions(line, columns, include_plural=True)) >= 2:
        return True
    if _IMPLIES_CONDITIONAL_RE.search(line) and len(_column_mentions(line, columns, include_plural=True)) >= 2:
        return True
    return _looks_like_subject_qualified_rule(line, columns, enum_index)


def _tighten_min(fc: Dict[str, Any], val: float, is_int: Optional[bool] = None) -> None:
    new_v = int(val) if (is_int and float(val).is_integer()) else val
    if "min" in fc:
        if float(new_v) > float(fc["min"]):
            fc["min"] = new_v
    else:
        fc["min"] = new_v
    if is_int is False:
        fc["is_int"] = False
    elif "is_int" not in fc and is_int is not None:
        fc["is_int"] = is_int


def _tighten_max(fc: Dict[str, Any], val: float, is_int: Optional[bool] = None) -> None:
    new_v = int(val) if (is_int and float(val).is_integer()) else val
    if "max" in fc:
        if float(new_v) < float(fc["max"]):
            fc["max"] = new_v
    else:
        fc["max"] = new_v
    if is_int is False:
        fc["is_int"] = False
    elif "is_int" not in fc and is_int is not None:
        fc["is_int"] = is_int


IPV4_REGEX = r"^(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)$"
UUID_REGEX = r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
URL_REGEX = r"^https?://[^\s/$.?#].[^\s]*$"
EMAIL_REGEX = r"^[^@\s]+@[^@\s]+\.[^@\s]+$"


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

    lines = _normalize_prompt_lines(text)

    # Pre-scan enum lists so conditional rules ordered anywhere can be distinguished safely
    pre_enums: Dict[str, Dict[str, Any]] = {}
    for raw_line in lines:
        line = raw_line.strip()
        if not line or _CONDITIONAL_PREFIX_RE.match(line):
            continue
        m_b = re.match(
            r"^(?:[-*•]+|\d+[.)])\s*`?([a-zA-Z][a-zA-Z0-9_ ]{1,35}?)`?\s*[:\-–]",
            line,
        )
        if m_b:
            b_clean = _clean_col_name(m_b.group(1))
            b_cols = [c for c in known_cols if c.lower() == b_clean]
            if b_cols:
                m_e = re.search(
                    r"(?:must\s+be\s+one\s+of|one\s+of|allowed\s+values(?:\s+are)?|valid\s+values(?:\s+are)?)\s*[:=]?\s*([^\n.;]+)",
                    line,
                    re.IGNORECASE,
                )
                if m_e:
                    parts = re.split(r"\s*,\s*(?:\bor\b\s+)?|\s+\bor\b\s+", m_e.group(1).strip())
                    vals = [p.strip().strip("\"'`") for p in parts if p.strip().strip("\"'`")]
                    if len(vals) >= 2 and all(len(v) <= 35 for v in vals):
                        pre_enums[b_cols[0]] = {"allowed_values": vals}
    enum_index = _build_enum_value_index(known_cols, pre_enums)

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        line_lower = line.lower()

        # Skip conditional rules; they are handled by extract_conditional_rules()
        if _is_conditional_line(line, known_cols, enum_index):
            continue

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
            r"(?:between|from)\s+[$€£₹]?\s*[\d,]+(?:\.\d+)?\s+(?:and|to|-)\s+[$€£₹]?\s*[\d,]+(?:\.\d+)?"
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
            r"(?:\bmust\s+be\s+(?:on\s+or\s+)?(?:after|before|greater\s+than|less\s+than|>=|<=|>|<)|must\s+match)",
            line_lower,
        ):
            continue

        # Shared multi-column predicate flags (e.g. "transaction_id and customer_id must be unique")
        shared_unique = False
        shared_non_null = False
        if len(matched_cols) > 1:
            tail_segment = line[mentions[-1][1]:].lower()
            if "unique" in tail_segment or "no duplicate" in tail_segment:
                shared_unique = True
            if any(k in tail_segment for k in ("not null", "no null", "non-null", "required")):
                shared_non_null = True

        for col in matched_cols:
            fc = constraints.setdefault(col, {})
            constraint_line = field_segments.get(col, line) if len(matched_cols) > 1 else line
            constraint_line_lower = constraint_line.lower()
            col_pat = r"[ _]+".join(re.escape(part) for part in col.lower().split("_"))

            if shared_unique or "unique" in constraint_line_lower or "no duplicate" in constraint_line_lower:
                fc["unique"] = True
            if (
                shared_non_null
                or "not null" in constraint_line_lower
                or "no null" in constraint_line_lower
                or "non-null" in constraint_line_lower
                or "required" in constraint_line_lower
            ):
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

            # 2. Allowed categorical values (multi-value OR explicit constant like "Must be USD")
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
                    enum_index = _build_enum_value_index(known_cols, constraints)
            elif not fc.get("allowed_values"):
                m_const = re.search(
                    r"\b(?:must\s+be|always|fixed\s+to|equals?)\s*[:=]?\s*([A-Za-z0-9_.\-]{1,35})\s*$",
                    constraint_line.rstrip("."),
                    re.IGNORECASE,
                )
                if m_const:
                    const_val = m_const.group(1).strip().strip("\"'`")
                    non_const_keywords = {
                        "unique", "positive", "negative", "non-negative", "nonnegative",
                        "valid", "required", "null", "non-null", "real", "realistic",
                        "a", "an", "the", "one", "in", "between", "from", "after",
                        "before", "greater", "less", "at", "within", "same", "different",
                        "true", "false",
                    }
                    if const_val and const_val.lower() not in non_const_keywords and not re.match(r"^(?:19|20)\d{2}$", const_val):
                        fc["allowed_values"] = [const_val]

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

            # 2d. Structured string format hints (email, ipv4, uuid, url)
            if (
                ("email" in col.lower() and ("valid email" in constraint_line_lower or "email address" in constraint_line_lower or "email format" in constraint_line_lower or "@" in constraint_line_lower))
                or ("contain @" in constraint_line_lower and "." in constraint_line_lower)
            ):
                fc["format_type"] = "email"
                fc["pattern"] = EMAIL_REGEX
            elif "ipv4" in constraint_line_lower or ("ip_address" in col.lower() and ("ip" in constraint_line_lower or "xxx.xxx" in constraint_line_lower)):
                fc["format_type"] = "ipv4"
                fc["pattern"] = IPV4_REGEX
            elif "uuid" in constraint_line_lower:
                fc["format_type"] = "uuid"
                fc["pattern"] = UUID_REGEX
            elif "valid url" in constraint_line_lower or "url format" in constraint_line_lower:
                fc["format_type"] = "url"
                fc["pattern"] = URL_REGEX

            # 3. Date range e.g. "between 2026-09-01 and 2026-12-31" or "must be in 2024"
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

            m_year = re.search(r"\b(?:must\s+be\s+)?in\s+(?:the\s+year\s+)?((?:19|20)\d{2})\b", constraint_line_lower)
            if m_year and ("date" in col.lower() or "time" in col.lower() or "date_min" in fc or "date_max" in fc):
                yr = m_year.group(1)
                y_min, y_max = f"{yr}-01-01", f"{yr}-12-31"
                if "date_min" not in fc or y_min > fc["date_min"]:
                    fc["date_min"] = y_min
                if "date_max" not in fc or y_max < fc["date_max"]:
                    fc["date_max"] = y_max
                continue

            # 4. Numeric range e.g. "between 1 and 6" or "between $2,000 and $100,000"
            line_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", constraint_line)
            m_num = re.search(
                r"(?:between|from)\s+[$€£₹]?\s*([\d,]+(?:\.\d+)?)\s+(?:and|to|-)\s+[$€£₹]?\s*([\d,]+(?:\.\d+)?)",
                line_no_dates,
                re.IGNORECASE,
            )
            if not m_num:
                m_num = re.search(
                    r"(?:[$€£₹]\s*)?(\d[\d,]*(?:\.\d+)?)\s*[-–]\s*(?:[$€£₹]\s*)?(\d[\d,]*(?:\.\d+)?)\b",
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
            elif re.search(rf"\b{col_pat}\b", constraint_line_lower):
                # Unary numeric bounds (only when column has no conflicting range syntax)
                if re.search(r"\b(?:must\s+be\s+)?positive\b", constraint_line_lower):
                    if "min" not in fc or float(fc["min"]) <= 0:
                        _tighten_min(fc, 1 if fc.get("is_int") is True else 0.01)
                elif re.search(r"\bnon[-\s]?negative\b", constraint_line_lower):
                    _tighten_min(fc, 0, is_int=fc.get("is_int"))
                m_ge = re.search(
                    r"(?:>=|at\s+least|minimum\s+(?:of\s+)?|no\s+less\s+than)\s*[$€£₹]?\s*([\d,]+(?:\.\d+)?)",
                    line_no_dates,
                    re.IGNORECASE,
                )
                if m_ge:
                    v_s = m_ge.group(1)
                    _tighten_min(fc, _parse_num(v_s), is_int=_is_int_token(v_s))
                else:
                    m_gt = re.search(
                        r"(?:>|strictly\s+greater\s+than|greater\s+than|more\s+than)\s*[$€£₹]?\s*([\d,]+(?:\.\d+)?)",
                        line_no_dates,
                        re.IGNORECASE,
                    )
                    if m_gt:
                        v_s = m_gt.group(1)
                        is_i = _is_int_token(v_s) and fc.get("is_int", True)
                        _tighten_min(fc, _parse_num(v_s) + (1 if is_i else 0.01), is_int=is_i)
                m_le = re.search(
                    r"(?:<=|at\s+most|maximum\s+(?:of\s+)?|no\s+more\s+than|up\s+to)\s*[$€£₹]?\s*([\d,]+(?:\.\d+)?)",
                    line_no_dates,
                    re.IGNORECASE,
                )
                if m_le:
                    v_s = m_le.group(1)
                    _tighten_max(fc, _parse_num(v_s), is_int=_is_int_token(v_s))
                else:
                    m_lt = re.search(
                        r"(?:<|strictly\s+less\s+than|less\s+than|below|under)\s*[$€£₹]?\s*([\d,]+(?:\.\d+)?)",
                        line_no_dates,
                        re.IGNORECASE,
                    )
                    if m_lt:
                        v_s = m_lt.group(1)
                        is_i = _is_int_token(v_s) and fc.get("is_int", True)
                        _tighten_max(fc, _parse_num(v_s) - (1 if is_i else 0.01), is_int=is_i)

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
        (r"(?:must\s+be\s+(?:on\s+or\s+after|greater\s+than\s+or\s+equal\s+to|at\s+least)\b|(?:must\s+be\s+|should\s+be\s+)?\s*>=)", ">="),
        (r"(?:must\s+be\s+(?:on\s+or\s+before|less\s+than\s+or\s+equal\s+to|at\s+most)\b|(?:must\s+be\s+|should\s+be\s+)?\s*<=)", "<="),
        (r"(?:must\s+be\s+(?:strictly\s+)?(?:after|later\s+than|greater\s+than)\b|(?:must\s+be\s+|should\s+be\s+)?\s*>)", ">"),
        (r"(?:must\s+be\s+(?:strictly\s+)?(?:before|earlier\s+than|less\s+than)\b|(?:must\s+be\s+|should\s+be\s+)?\s*<)", "<"),
    ]

    for raw_line in _normalize_prompt_lines(text):
        line = raw_line.strip().lower()
        if not line:
            continue
        # Skip lines that look like refinement messages, error reports, or conditional rules
        if re.search(r"\b(?:refinement|violation|error|failed)\b", line):
            continue
        if _CONDITIONAL_PREFIX_RE.match(line):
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


def _canonicalize_enum_rhs(raw_rhs: str, allowed_values: Optional[List[str]]) -> List[str]:
    """Parse one or more categorical values from RHS text, preserving canonical casing."""
    cleaned = raw_rhs.strip().rstrip(".;")
    cleaned = re.sub(r"^(?:one\s+of|either|any\s+of)\s*[:=]?\s*", "", cleaned, flags=re.IGNORECASE).strip()
    if not cleaned:
        return []

    allowed_lookup = {str(v).strip().lower(): str(v).strip() for v in (allowed_values or [])}

    # First check if the entire unsplit string is an exact allowed value
    if cleaned.strip("\"'`").lower() in allowed_lookup:
        return [allowed_lookup[cleaned.strip("\"'`").lower()]]

    # Split on commas and 'or' first
    parts = re.split(r"\s*,\s*(?:(?:or|and)\s+)?|\s+\bor\b\s+", cleaned, flags=re.IGNORECASE)
    raw_items: List[str] = []
    for p in parts:
        token = p.strip().strip("\"'`")
        if not token:
            continue
        if token.lower() in allowed_lookup:
            raw_items.append(allowed_lookup[token.lower()])
            continue
        # Only split on 'and' if pieces match known allowed values or no enum table exists
        if re.search(r"\s+\band\b\s+", token, re.IGNORECASE):
            sub_parts = [s.strip().strip("\"'`") for s in re.split(r"\s+\band\b\s+", token, flags=re.IGNORECASE) if s.strip()]
            if not allowed_lookup or all(s.lower() in allowed_lookup for s in sub_parts):
                for s in sub_parts:
                    raw_items.append(allowed_lookup.get(s.lower(), s))
                continue
        raw_items.append(allowed_lookup.get(token.lower(), token))

    # Deduplicate preserving order
    deduped: List[str] = []
    for item in raw_items:
        if item and item not in deduped:
            deduped.append(item)
    return deduped


def _parse_single_predicate(
    clause: str,
    columns: List[str],
    fc_map: Dict[str, Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """Parse one single-column predicate like 'amount > 10000.00' or 'status must be Refunded'."""
    text = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", clause).strip().rstrip(".;")
    if not text:
        return None
    mentions = _column_mentions(text, columns, include_plural=True)
    if not mentions:
        return None

    col = mentions[0][2]
    rhs_full = text[mentions[0][1]:].strip()
    if not rhs_full:
        return None
    fc = fc_map.get(col) or {}
    allowed_values = fc.get("allowed_values")

    # 1. Date range: between YYYY-MM-DD and YYYY-MM-DD
    m_date = re.search(
        r"(?:must\s+be\s+|should\s+be\s+)?(?:between|from)\s+(\d{4}-\d{2}-\d{2})\s+(?:and|to|-)\s+(\d{4}-\d{2}-\d{2})",
        rhs_full,
        re.IGNORECASE,
    )
    if m_date:
        return {"column": col, "op": "date_between", "value": [m_date.group(1), m_date.group(2)]}

    # 2. Numeric range: between X and Y
    rhs_no_dates = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", rhs_full)
    m_num_range = re.search(
        r"(?:must\s+be\s+|should\s+be\s+)?(?:between|from)\s+[$€£₹]?\s*([\d,]+(?:\.\d+)?)\s+(?:and|to|-)\s+[$€£₹]?\s*([\d,]+(?:\.\d+)?)",
        rhs_no_dates,
        re.IGNORECASE,
    )
    if not m_num_range:
        m_num_range = re.search(
            r"(?:[$€£₹]\s*)?(\d[\d,]*(?:\.\d+)?)\s*[-–]\s*(?:[$€£₹]\s*)?(\d[\d,]*(?:\.\d+)?)\b",
            rhs_no_dates,
        )
    if m_num_range:
        lo_s, hi_s = m_num_range.group(1), m_num_range.group(2)
        lo, hi = _parse_num(lo_s), _parse_num(hi_s)
        is_int = _is_int_token(lo_s) and _is_int_token(hi_s)
        return {
            "column": col,
            "op": "between",
            "value": [int(lo) if is_int else lo, int(hi) if is_int else hi],
        }

    # 3. Numeric inequalities (<=, >=, <, >)
    ineq_patterns = [
        (r"(?:<=|less\s+than\s+or\s+equal\s+to|at\s+most|no\s+more\s+than)", "<="),
        (r"(?:>=|greater\s+than\s+or\s+equal\s+to|at\s+least|no\s+less\s+than)", ">="),
        (r"(?:<|strictly\s+less\s+than|less\s+than|below|under)", "<"),
        (r"(?:>|strictly\s+greater\s+than|greater\s+than|more\s+than|above|over|exceeds?)", ">"),
    ]
    for pat, op in ineq_patterns:
        m_ineq = re.search(
            rf"(?:must\s+be\s+|should\s+be\s+|is\s+|are\s+)?{pat}\s*[$€£₹]?\s*([\d,]+(?:\.\d+)?)\b",
            rhs_no_dates,
            re.IGNORECASE,
        )
        if m_ineq:
            num_s = m_ineq.group(1)
            val_n = _parse_num(num_s)
            return {
                "column": col,
                "op": op,
                "value": int(val_n) if _is_int_token(num_s) and fc.get("is_int", True) else val_n,
            }

    # 4. Negation (!= / not_in)
    m_neg = re.match(
        r"^(?:cannot\s+be|can\s*not\s+be|can't\s+be|must\s+not\s+be|should\s+not\s+be|is\s+not|are\s+not|!=|<>|not\s+in)\s+(.+)$",
        rhs_full,
        re.IGNORECASE,
    )
    if m_neg:
        vals = _canonicalize_enum_rhs(m_neg.group(1), allowed_values)
        if vals:
            if len(vals) == 1:
                v0: Any = vals[0]
                v0_num = re.sub(r"^[$€£₹]\s*", "", str(v0))
                if not allowed_values and re.match(r"^-?\d[\d,]*(?:\.\d+)?$", v0_num):
                    v0 = int(_parse_num(v0_num)) if _is_int_token(v0_num) else _parse_num(v0_num)
                return {"column": col, "op": "!=", "value": v0}
            return {"column": col, "op": "not_in", "value": vals}

    # 5. Positive equality / membership (== / in)
    m_pos = re.match(
        r"^(?:must\s+be|should\s+be|is|are|equals?|==|=|in)\s+(.+)$",
        rhs_full,
        re.IGNORECASE,
    )
    if m_pos:
        vals = _canonicalize_enum_rhs(m_pos.group(1), allowed_values)
        if vals:
            if len(vals) == 1:
                v0 = vals[0]
                v0_num = re.sub(r"^[$€£₹]\s*", "", str(v0))
                if not allowed_values and re.match(r"^-?\d[\d,]*(?:\.\d+)?$", v0_num):
                    v0 = int(_parse_num(v0_num)) if _is_int_token(v0_num) else _parse_num(v0_num)
                return {"column": col, "op": "==", "value": v0}
            return {"column": col, "op": "in", "value": vals}

    return None


def _split_compound_predicates(
    clause_text: str,
    columns: List[str],
    fc_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Split 'colA is X and colB > Y' into separate predicates without splitting value lists."""
    col_union = "|".join(re.escape(alias) for c in columns for alias in _column_aliases(c, include_plural=True))
    if not col_union:
        return []
    split_re = re.compile(
        rf"\s+(?:and|&&)\s+(?=(?:the\s+)?`?(?:{col_union})`?\s*(?:must|should|cannot|can't|is|are|==|!=|<=|>=|<|>|=|between|not\s+in|\bin\b))",
        re.IGNORECASE,
    )
    parts = split_re.split(clause_text)
    preds: List[Dict[str, Any]] = []
    for part in parts:
        parsed = _parse_single_predicate(part, columns, fc_map)
        if parsed:
            preds.append(parsed)
    return preds


def _extract_prefix_enum_condition(
    prefix_text: str,
    target_col: str,
    enum_index: Dict[str, List[Tuple[str, str]]],
) -> Optional[Dict[str, Any]]:
    """Match 'Withdrawal and Refund' -> {'column': 'transaction_type', 'op': 'in', 'value': [...]}."""
    matches: List[Tuple[int, str, str]] = []
    for val_l, col_pairs in enum_index.items():
        cand = [(c, canon) for c, canon in col_pairs if c != target_col]
        if len(cand) != 1:
            continue
        qual_col, canon = cand[0]
        for m in re.finditer(rf"(?<!\w){re.escape(val_l)}(?!\w)", prefix_text, re.IGNORECASE):
            matches.append((m.start(), qual_col, canon))
    if not matches:
        return None
    matches.sort(key=lambda x: x[0])
    qual_cols = {m[1] for m in matches}
    if len(qual_cols) != 1:
        return None
    qual_col = matches[0][1]
    vals: List[str] = []
    for _, _, canon in matches:
        if canon not in vals:
            vals.append(canon)
    if len(vals) == 1:
        return {"column": qual_col, "op": "==", "value": vals[0]}
    return {"column": qual_col, "op": "in", "value": vals}


def extract_conditional_rules(
    text: str,
    columns: List[str],
    field_constraints: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Extract conditional / value-dependent cross-column rules from natural language.

    Handles patterns across arbitrary domains, including:
    - 'If <colA> is <val>, <colB> must be <val2>'
    - 'If <colA> is <val>, <colB> cannot be <val2>'
    - 'If <colA> > 10000, <colB> must be <val1> or <val2>'
    - '<EnumVal1> and <EnumVal2> <colB> must be <= 10000'
    - 'For <EnumVal>, <colB> must be ...'
    """
    if not text or not columns:
        return []

    fc_map = field_constraints or {}
    enum_index = _build_enum_value_index(columns, fc_map)
    rules: List[Dict[str, Any]] = []

    for raw_line in _normalize_prompt_lines(text):
        line = re.sub(r"^(?:[-*•]+|\d+[.)])\s*", "", raw_line.strip()).strip()
        if not line:
            continue

        when_preds: List[Dict[str, Any]] = []
        then_preds: List[Dict[str, Any]] = []

        # Pattern 1: If / When / Whenever <when>, [then] <then>
        m_if = re.match(r"^(?:if|when|whenever)\s+(.+)$", line, re.IGNORECASE)
        if m_if:
            body = m_if.group(1).strip()
            split_done = False
            m_then = re.search(r"\s*,?\s*\bthen\b\s+", body, re.IGNORECASE)
            if m_then:
                w_str = body[:m_then.start()].strip()
                t_str = body[m_then.end():].strip()
                when_preds = _split_compound_predicates(w_str, columns, fc_map)
                then_preds = _split_compound_predicates(t_str, columns, fc_map)
                split_done = bool(when_preds and then_preds)
            if not split_done:
                for m_comma in re.finditer(r",\s+", body):
                    w_cand = body[:m_comma.start()].strip()
                    t_cand = body[m_comma.end():].strip()
                    w_p = _split_compound_predicates(w_cand, columns, fc_map)
                    t_p = _split_compound_predicates(t_cand, columns, fc_map)
                    if w_p and t_p:
                        when_preds, then_preds = w_p, t_p
                        split_done = True
                        break

        # Pattern 2: For <condition_or_enum>, <then>
        elif re.match(r"^for\s+.{1,80}?,\s+.+$", line, re.IGNORECASE):
            m_for = re.match(r"^for\s+(.{1,80}?),\s+(.+)$", line, re.IGNORECASE)
            if m_for:
                w_cand, t_cand = m_for.group(1).strip(), m_for.group(2).strip()
                then_preds = _split_compound_predicates(t_cand, columns, fc_map)
                when_preds = _split_compound_predicates(w_cand, columns, fc_map)
                if not when_preds and then_preds:
                    target_c = then_preds[0]["column"]
                    cond = _extract_prefix_enum_condition(w_cand, target_c, enum_index)
                    if not cond:
                        w_mentions = _column_mentions(w_cand, columns, include_plural=True)
                        if w_mentions and w_mentions[-1][0] > 0:
                            w_col = w_mentions[-1][2]
                            w_prefix = w_cand[:w_mentions[-1][0]].strip()
                            w_allowed = (fc_map.get(w_col) or {}).get("allowed_values")
                            w_vals = _canonicalize_enum_rhs(w_prefix, w_allowed)
                            if len(w_vals) == 1:
                                cond = {"column": w_col, "op": "==", "value": w_vals[0]}
                            elif len(w_vals) > 1:
                                cond = {"column": w_col, "op": "in", "value": w_vals}
                    if cond:
                        when_preds = [cond]

        # Pattern 3: Subject-qualified enum rule ("Withdrawal and Refund amounts must be <= 10000.00")
        elif _looks_like_subject_qualified_rule(line, columns, enum_index):
            m_verb = re.search(
                r"\s+(?:must\s+(?:not\s+)?be|should\s+(?:not\s+)?be|cannot\s+be|can't\s+be|is\s+not|are\s+not|<=|>=|<|>|!=|==)\b",
                line,
                re.IGNORECASE,
            )
            if m_verb:
                subject = line[:m_verb.start()].strip()
                mentions = _column_mentions(subject, columns, include_plural=True)
                if mentions:
                    target_col = mentions[-1][2]
                    prefix_part = subject[:mentions[-1][0]].strip()
                    cond = _extract_prefix_enum_condition(prefix_part, target_col, enum_index)
                    then_clause = line[mentions[-1][0]:].strip()
                    parsed_then = _parse_single_predicate(then_clause, columns, fc_map)
                    if cond and parsed_then:
                        when_preds = [cond]
                        then_preds = [parsed_then]

        if when_preds and then_preds:
            rule_obj = {"when": when_preds, "then": then_preds, "source": "prompt"}
            if rule_obj not in rules:
                rules.append(rule_obj)

    return rules


def evaluate_scalar_predicate(value: Any, predicate: Dict[str, Any]) -> bool:
    """Evaluate a single-column predicate against one scalar value."""
    op = predicate.get("op")
    target = predicate.get("value")
    if value is None or (isinstance(value, float) and np.isnan(value)) or pd.isna(value):
        return False

    if op in ("==", "!=", "in", "not_in"):
        if isinstance(target, (int, float)) and not isinstance(target, bool):
            try:
                num_v = float(value)
                return (num_v == float(target)) if op == "==" else (num_v != float(target))
            except (TypeError, ValueError):
                pass
        val_s = _format_cell_for_pattern(value).strip()
        if op == "==":
            return val_s == str(target).strip()
        if op == "!=":
            return val_s != str(target).strip()
        allowed_set = {str(x).strip() for x in (target or [])}
        if op == "in":
            return val_s in allowed_set
        return val_s not in allowed_set

    if op == "date_between":
        if not isinstance(target, (list, tuple)) or len(target) != 2:
            return True
        dt = pd.to_datetime(value, errors="coerce")
        if pd.isna(dt):
            return False
        d_lo = pd.to_datetime(target[0])
        d_hi = pd.to_datetime(target[1])
        return bool(d_lo <= dt <= d_hi)

    try:
        num_v = float(value)
    except (TypeError, ValueError):
        return False

    if op == "between":
        if not isinstance(target, (list, tuple)) or len(target) != 2:
            return True
        return float(target[0]) <= num_v <= float(target[1])

    t_num = float(target)
    if op == "<=":
        return num_v <= t_num
    if op == "<":
        return num_v < t_num
    if op == ">=":
        return num_v >= t_num
    if op == ">":
        return num_v > t_num
    return True


def _evaluate_predicate_mask(df: pd.DataFrame, predicates: List[Dict[str, Any]]) -> pd.Series:
    """Evaluate a conjunction of single-column predicates across all DataFrame rows."""
    mask = pd.Series(True, index=df.index)
    for pred in predicates:
        col = pred.get("column")
        if not col or col not in df.columns:
            return pd.Series(False, index=df.index)
        col_mask = df[col].apply(lambda v: evaluate_scalar_predicate(v, pred))
        mask = mask & col_mask
    return mask


def _format_rule_summary(rule: Dict[str, Any]) -> str:
    w_str = " AND ".join(
        f"{p.get('column')} {p.get('op')} {p.get('value')}" for p in (rule.get("when") or [])
    )
    t_str = " AND ".join(
        f"{p.get('column')} {p.get('op')} {p.get('value')}" for p in (rule.get("then") or [])
    )
    return f"IF ({w_str}) THEN ({t_str})"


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
    conditional_rules: Optional[List[Dict[str, Any]]] = None,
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

    # 6. Conditional / value-dependent cross-column rules (IF <when> THEN <then>)
    for rule in (conditional_rules or []):
        when_preds = rule.get("when") or []
        then_preds = rule.get("then") or []
        if not when_preds or not then_preds:
            continue
        needed_cols = {p.get("column") for p in (*when_preds, *then_preds) if p.get("column")}
        if not needed_cols.issubset(df.columns):
            continue

        when_mask = _evaluate_predicate_mask(df, when_preds)
        matched_count = int(when_mask.sum())
        if matched_count == 0:
            checks.append({
                "check": f"conditional:{_format_rule_summary(rule)}",
                "matched_rows": 0,
                "passed": True,
            })
            continue

        then_mask = _evaluate_predicate_mask(df, then_preds)
        violated_mask = when_mask & (~then_mask)
        bad_indices = [_to_python_type(i) for i in df.index[violated_mask].tolist()]
        ok = len(bad_indices) == 0
        rule_desc = _format_rule_summary(rule)
        checks.append({
            "check": f"conditional:{rule_desc}",
            "matched_rows": matched_count,
            "passed": ok,
        })
        if not ok:
            sample_idx = bad_indices[0]
            sample_vals = {c: _to_python_type(df.loc[sample_idx, c]) for c in sorted(needed_cols)}
            failures.append(
                f"Conditional rule violation [{rule_desc}] on {len(bad_indices)}/{matched_count} matching row(s), "
                f"e.g. row {sample_idx}: {sample_vals}."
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
