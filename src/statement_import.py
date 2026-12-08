"""Read transaction rows from CSV, Excel, and text-based bank statement PDFs."""

from io import BytesIO
import re

import pandas as pd


def _normalise_heading(value):
    if value is None or pd.isna(value):
        return ""
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def _find_column(headers, kind):
    normalised = [_normalise_heading(header) for header in headers]
    if kind == "date":
        for index, header in enumerate(normalised):
            if "date" in header and any(word in header for word in ("txn", "transaction", "trans")):
                return index
        for alias in ("transaction date", "txn date", "trans date", "post date", "value date", "date"):
            if alias in normalised:
                return normalised.index(alias)
        return next((i for i, value in enumerate(normalised) if "date" in value), None)
    if kind == "description":
        return next(
            (
                i for i, value in enumerate(normalised)
                if any(word in value for word in ("narration", "description", "particular", "remark", "details"))
            ),
            None,
        )
    if kind == "debit":
        return next(
            (
                i for i, value in enumerate(normalised)
                if (
                    ("debit" in value and "credit" not in value)
                    or (value.startswith("dr") and "cr" not in value)
                    or ("withdrawal" in value and "deposit" not in value)
                )
            ),
            None,
        )
    if kind == "credit":
        return next(
            (
                i for i, value in enumerate(normalised)
                if (
                    ("credit" in value and "debit" not in value)
                    or (value.startswith("cr") and "dr" not in value)
                    or ("deposit" in value and "withdrawal" not in value)
                )
            ),
            None,
        )
    if kind == "balance":
        for preferred in ("balance", "running balance", "available balance", "current balance"):
            if preferred in normalised:
                return normalised.index(preferred)
        return next(
            (i for i, value in enumerate(normalised) if "balance" in value and "opening" not in value),
            None,
        )
    if kind == "type":
        return next(
            (
                i for i, value in enumerate(normalised)
                if value in {"type", "transaction type", "txn type", "trans type", "dr cr", "cr dr", "debit credit"}
            ),
            None,
        )
    if kind == "amount":
        return next(
            (
                i for i, value in enumerate(normalised)
                if value in {"amount", "txn amount", "transaction amount", "debit credit", "debit credit amount", "debit credit inr", "withdrawal deposit", "dr cr", "cr dr", "amount dr cr", "amount cr dr"}
                or ("amount" in value and not any(word in value for word in ("debit amount", "credit amount")))
            ),
            None,
        )
    return None


def _header_map(headers):
    mapping = {kind: _find_column(headers, kind) for kind in ("date", "description", "debit", "credit", "balance", "type", "amount")}
    has_directional_amount = mapping["debit"] is not None or mapping["credit"] is not None
    has_simple_amount = mapping["amount"] is not None
    if mapping["date"] is None or not (has_directional_amount or has_simple_amount):
        return None
    return mapping


def _tables_from_frame(frame):
    """Find a likely header within the first rows of a CSV or Excel sheet."""
    if frame.empty:
        return []
    for header_row in range(min(25, len(frame))):
        headers = frame.iloc[header_row].tolist()
        mapping = _header_map(headers)
        if mapping is not None:
            records = frame.iloc[header_row + 1 :].values.tolist()
            return [(headers, mapping, records)]
    return []


def _parse_money(value):
    if value is None or pd.isna(value):
        return None, None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value), None
    text = str(value).strip()
    if not text or text.casefold() in {"-", "—", "na", "n/a", "none"}:
        return None, None
    direction = None
    if re.search(r"\bdr\b|\bdebit\b", text, flags=re.IGNORECASE):
        direction = "expense"
    elif re.search(r"\bcr\b|\bcredit\b", text, flags=re.IGNORECASE):
        direction = "income"
    negative_parentheses = text.startswith("(") and text.endswith(")")
    cleaned = re.sub(r"(?i)\b(?:INR|RS\.?|DR|CR|DEBIT|CREDIT)\b\.?", "", text)
    cleaned = cleaned.replace("₹", "").replace(",", "").replace(" ", "")
    if cleaned.endswith("."):
        cleaned = cleaned[:-1]
    cleaned = cleaned.strip("()")
    try:
        amount = float(cleaned)
    except ValueError:
        return None, direction
    if negative_parentheses:
        amount = -abs(amount)
    if amount < 0:
        if direction is None:
            direction = "expense"
        amount = abs(amount)
    return amount, direction


def _parse_date(value):
    if value is None or pd.isna(value):
        return None
    parsed = pd.to_datetime(value, errors="coerce", dayfirst=True)
    if pd.isna(parsed):
        return None
    return parsed.strftime("%Y-%m-%d")


def _cell(record, index):
    if index is None:
        return None
    return record.get(index)


def _normalise_records(headers, mapping, records):
    header_names = [_normalise_heading(value) for value in headers]
    parsed = []
    rejected = 0
    for record in records:
        if isinstance(record, dict):
            row = {index: record.get(header) for index, header in enumerate(headers)}
        else:
            row = {index: record[index] if index < len(record) else None for index in range(len(headers))}

        date_value = _parse_date(_cell(row, mapping["date"]))
        description_value = _cell(row, mapping["description"])
        if description_value is None or pd.isna(description_value):
            description_value = ""
        description = " ".join(str(description_value).split())
        debit, _ = _parse_money(_cell(row, mapping["debit"]))
        credit, _ = _parse_money(_cell(row, mapping["credit"]))
        balance, balance_direction = _parse_money(_cell(row, mapping["balance"]))
        transaction_type = None
        amount = None

        if mapping["debit"] is not None or mapping["credit"] is not None:
            debit = debit or 0.0
            credit = credit or 0.0
            if debit > 0 and credit == 0:
                amount, transaction_type = debit, "expense"
            elif credit > 0 and debit == 0:
                amount, transaction_type = credit, "income"
        else:
            amount, transaction_type = _parse_money(_cell(row, mapping["amount"]))
            if mapping["type"] is not None:
                type_text = _normalise_heading(_cell(row, mapping["type"]))
                if type_text in {"debit", "dr", "expense", "withdrawal", "withdraw"}:
                    transaction_type = "expense"
                elif type_text in {"credit", "cr", "income", "deposit"}:
                    transaction_type = "income"
            if transaction_type is None:
                amount_header = header_names[mapping["amount"]] if mapping["amount"] is not None else ""
                if "debit" in amount_header or "withdraw" in amount_header:
                    transaction_type = "expense"
                elif "credit" in amount_header or "deposit" in amount_header:
                    transaction_type = "income"

        if balance is not None and balance_direction == "expense":
            balance = -abs(balance)
        elif balance is not None and balance_direction == "income":
            balance = abs(balance)

        if not description and transaction_type:
            description = f"SBI {transaction_type}"

        if not date_value or not description or not amount or not transaction_type:
            # Ignore blank/footer rows; count rows that look like transactions.
            if date_value or description or amount:
                rejected += 1
            continue

        category = _cell(row, _find_extra_column(headers, "category"))
        payment_method = _cell(row, _find_extra_column(headers, "payment_method"))
        notes = _cell(row, _find_extra_column(headers, "notes"))
        parsed.append({
            "transaction_date": date_value,
            "description": description,
            "amount": float(amount),
            "transaction_type": transaction_type,
            "account_balance": balance,
            "category": None if category is None or pd.isna(category) else str(category).strip() or None,
            "payment_method": None if payment_method is None or pd.isna(payment_method) else str(payment_method).strip() or None,
            "notes": None if notes is None or pd.isna(notes) else str(notes).strip() or None,
        })
    return parsed, rejected


def _find_extra_column(headers, kind):
    if kind == "category":
        return next((i for i, value in enumerate(map(_normalise_heading, headers)) if value == "category"), None)
    if kind == "payment_method":
        return next((i for i, value in enumerate(map(_normalise_heading, headers)) if value in {"payment method", "mode", "channel"}), None)
    if kind == "notes":
        return next((i for i, value in enumerate(map(_normalise_heading, headers)) if value == "notes"), None)
    return None


def _pdf_tables(file_bytes, password):
    import pdfplumber

    tables = []
    with pdfplumber.open(BytesIO(file_bytes), password=password or None) as pdf:
        for page in pdf.pages:
            page_tables = page.extract_tables()
            found_header = any(
                _header_map(table[row]) is not None
                for table in page_tables
                for row in range(min(5, len(table)))
            )
            if not found_header:
                page_tables = page.extract_tables({
                    "vertical_strategy": "text",
                    "horizontal_strategy": "text",
                    "intersection_tolerance": 5,
                    "snap_tolerance": 3,
                    "join_tolerance": 3,
                })
            for table in page_tables:
                for header_row in range(min(5, len(table))):
                    headers = table[header_row]
                    mapping = _header_map(headers)
                    if mapping is not None:
                        tables.append((headers, mapping, table[header_row + 1 :]))
                        break
    return tables


def _group_pdf_words_by_line(words, tolerance=3.5):
    lines = []
    for word in sorted(words, key=lambda item: (item["top"], item["x0"])):
        if not lines or word["top"] - lines[-1]["top"] > tolerance:
            lines.append({"top": word["top"], "words": [word]})
        else:
            lines[-1]["words"].append(word)
    return lines


def _pdf_header_center(words, phrase):
    target = phrase.split()
    normalised = [_normalise_heading(word.get("text", "")) for word in words]
    for start in range(len(words)):
        for end in range(start, min(len(words), start + 5)):
            combined = " ".join(part for part in normalised[start : end + 1] if part).strip()
            if combined == " ".join(target):
                return (words[start]["x0"] + words[end]["x1"]) / 2
    return None


def _pdf_positioned_rows(file_bytes, password):
    """Read SBI's positioned statement columns when PDF table detection misses them."""
    import pdfplumber

    rows = []
    rejected = 0
    date_pattern = re.compile(
        r"(?<!\d)(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})(?!\d)"
    )

    with pdfplumber.open(BytesIO(file_bytes), password=password or None) as pdf:
        for page in pdf.pages:
            page_words = page.extract_words()
            lines = _group_pdf_words_by_line(page_words)
            header_line = None
            for line in lines:
                line_text = _normalise_heading(
                    " ".join(word.get("text", "") for word in line["words"])
                )
                has_date = "post date" in line_text or "value date" in line_text or re.search(r"\bdate\b", line_text)
                if has_date and "debit" in line_text and "credit" in line_text:
                    header_line = line
                    break
            if header_line is None:
                continue

            header_words = header_line["words"]
            post_date_center = _pdf_header_center(header_words, "post date")
            value_date_center = _pdf_header_center(header_words, "value date")
            date_center = post_date_center or value_date_center or _pdf_header_center(header_words, "date")
            debit_center = _pdf_header_center(header_words, "debit")
            credit_center = _pdf_header_center(header_words, "credit")
            if date_center is None or debit_center is None or credit_center is None:
                continue

            centers = {}
            if value_date_center is not None:
                centers["value_date"] = value_date_center
            if post_date_center is not None:
                centers["post_date"] = post_date_center
            if post_date_center is None and value_date_center is None:
                centers["date"] = date_center
            centers["debit"] = debit_center
            centers["credit"] = credit_center
            for column_name, phrase in (("details", "details"), ("reference", "ref"), ("balance", "balance")):
                center = _pdf_header_center(header_words, phrase)
                if center is not None:
                    centers[column_name] = center

            selected_date_column = (
                "post_date" if post_date_center is not None
                else "value_date" if value_date_center is not None
                else "date"
            )
            ordered_centers = sorted((center, name) for name, center in centers.items())
            cell_edges = [
                (ordered_centers[index][0] + ordered_centers[index + 1][0]) / 2
                for index in range(len(ordered_centers) - 1)
            ]
            header_bottom = max(word.get("bottom", word["top"]) for word in header_words)

            def finish_transaction(transaction):
                nonlocal rejected
                if transaction is None:
                    return
                debit_text = " ".join(word.get("text", "") for word in transaction["debit"])
                credit_text = " ".join(word.get("text", "") for word in transaction["credit"])
                debit, _ = _parse_money(debit_text)
                credit, _ = _parse_money(credit_text)
                added_row = False
                for amount, transaction_type in ((debit, "expense"), (credit, "income")):
                    if amount is None or amount <= 0:
                        continue
                    rows.append({
                        "transaction_date": transaction["date"],
                        "description": f"SBI {transaction_type}",
                        "amount": float(amount),
                        "transaction_type": transaction_type,
                        "account_balance": None,
                        "category": None,
                        "payment_method": None,
                        "notes": None,
                    })
                    added_row = True
                if not added_row:
                    rejected += 1

            current_transaction = None
            for line in lines:
                if line["top"] <= header_bottom:
                    continue
                cells = {name: [] for _, name in ordered_centers}
                for word in line["words"]:
                    word_center = (word["x0"] + word["x1"]) / 2
                    column_index = 0
                    while column_index < len(cell_edges) and word_center > cell_edges[column_index]:
                        column_index += 1
                    cells[ordered_centers[column_index][1]].append(word)

                date_text = " ".join(word.get("text", "") for word in cells.get(selected_date_column, []))
                date_match = date_pattern.search(date_text)
                transaction_date = _parse_date(date_match.group(0)) if date_match else None
                if transaction_date:
                    finish_transaction(current_transaction)
                    current_transaction = {
                        "date": transaction_date,
                        "debit": [],
                        "credit": [],
                    }
                if current_transaction is not None:
                    current_transaction["debit"].extend(cells.get("debit", []))
                    current_transaction["credit"].extend(cells.get("credit", []))

            finish_transaction(current_transaction)

    return rows, rejected


def _read_excel_sheets(file_bytes, password):
    try:
        return pd.read_excel(
            BytesIO(file_bytes), sheet_name=None, header=None, dtype=object
        )
    except Exception:
        pass

    try:
        import msoffcrypto

        encrypted_file = msoffcrypto.OfficeFile(BytesIO(file_bytes))
        if not encrypted_file.is_encrypted():
            raise ValueError(
                "Could not open this Excel workbook. Please upload a valid .xlsx or .xls export."
            )
        if not password:
            raise ValueError(
                "This Excel workbook is password-protected. Enter its password above."
            )

        try:
            encrypted_file.load_key(password=password, verify_password=True)
            decrypted_file = BytesIO()
            encrypted_file.decrypt(decrypted_file)
        except Exception as error:
            raise ValueError(
                "Could not unlock this Excel workbook. Check its password and try again."
            ) from error

        decrypted_file.seek(0)
        try:
            return pd.read_excel(
                decrypted_file, sheet_name=None, header=None, dtype=object
            )
        except Exception as error:
            raise ValueError(
                "The workbook was unlocked, but its sheets could not be read. "
                "Try downloading the statement again from YONO."
            ) from error
    except ValueError:
        raise
    except Exception as error:
        raise ValueError(
            "Could not read this Excel workbook. If it is password-protected, enter its password above."
        ) from error


def parse_statement_file(filename, file_bytes, pdf_password="", excel_password=""):
    """Return normalized rows and a count of transaction-like rows we skipped."""
    suffix = str(filename).casefold().rsplit(".", 1)[-1]
    tables = []
    if suffix == "csv":
        frame = pd.read_csv(BytesIO(file_bytes), header=None, dtype=object)
        tables.extend(_tables_from_frame(frame))
    elif suffix in {"xlsx", "xls"}:
        sheets = _read_excel_sheets(file_bytes, excel_password)
        for frame in sheets.values():
            tables.extend(_tables_from_frame(frame))
    elif suffix == "pdf":
        positioned_rows, positioned_rejected = _pdf_positioned_rows(
            file_bytes, pdf_password
        )
        if positioned_rows:
            return positioned_rows, positioned_rejected
        tables = _pdf_tables(file_bytes, pdf_password)
    else:
        raise ValueError("Choose a CSV, Excel (.xlsx/.xls), or PDF statement.")

    all_rows = []
    rejected = 0
    for headers, mapping, records in tables:
        rows, rejected_count = _normalise_records(headers, mapping, records)
        all_rows.extend(rows)
        rejected += rejected_count

    if not all_rows and not tables:
        raise ValueError(
            "I could not find a readable transaction table. Use a text-based PDF "
            "or an Excel/CSV sheet with a date and debit/credit or amount columns."
        )
    return all_rows, rejected
