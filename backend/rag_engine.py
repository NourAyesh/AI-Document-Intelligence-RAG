import re

import time

import unicodedata

import hashlib

import numpy as np

from collections import defaultdict

from datetime import datetime



QUERY_EXPANSIONS = [('مؤسس|founder', 'founder co-founder founding team المؤسس المؤسسون الشركاء المؤسسون'), ('تاسيس|تاسست|formation|incorporat|establish', 'date of formation incorporation establishment registration date تاريخ التاسيس تاريخ التسجيل'), ('امريكا|الولايات المتحدة|usa|united states|delaware', 'United States USA Delaware ولاية ديلاوير الولايات المتحدة'), ('السعود|saudi', 'Saudi Arabia KSA commercial registration السعودية السجل التجاري'), ('الاردن|jordan', 'Jordan company registration الاردن تسجيل الشركة'), ('رقم التسجيل|registration number|file number', 'registration number state file number commercial registration national number رقم التسجيل الرقم الوطني'), ('خدمات|services|solutions', 'services solutions capabilities products portfolio الخدمات الحلول'), ('مدير|ادارة|ceo|management|director', 'CEO executive management director المدير العام الادارة التنفيذية'), ('موظف|employee|staff', 'employee headcount staff personnel عدد الموظفين العاملين')]



def normalize_v5(text):

    text = unicodedata.normalize("NFKC", str(text))
    text = re.sub(r"[\u064B-\u065F\u0640]", "", text)
    text = re.sub(r"[أإآ]", "ا", text)

    return re.sub(r"\s+", " ", text).strip().lower()




def search_queries_v51(question):

    q = normalize_v5(question)

    queries = [question]

    for pattern, expansion in QUERY_EXPANSIONS:

        if re.search(pattern, q):

            queries.append(expansion)

    if re.search(r"مؤسس|founder", q):

        queries.extend([
            "company founders co-founders founding team",
            "المؤسسون الشركاء المؤسسون"
        ])

    if re.search(r"تاسس|تاسيس|formation|incorporat", q):

        if re.search(
            r"امريكا|الولايات المتحدة|delaware|usa|united states",
            q
        ):
            queries.extend([
                "Delaware date of formation",
                "United States certificate of formation",
                "Delaware company incorporation date"
            ])

    return list(dict.fromkeys(queries))




def advanced_search_v51(question, top_results=6):

    queries = search_queries_v51(question)

    scores = defaultdict(float)

    vectors = np.asarray(
        embedding.encode(
            ["query: " + q for q in queries],
            normalize_embeddings=True
        ),
        dtype="float32"
    )

    _, ids = index.search(
        vectors,
        min(40, index.ntotal)
    )

    for row, query in enumerate(queries):

        kw = bm.get_scores(tokens(query))

        keywords = [
            i for i in np.argsort(kw)[::-1][:40]
            if kw[i] > 0
        ]

        for weight, ranking in [
            (1.0, ids[row]),
            (1.5, keywords)
        ]:

            for rank, idx in enumerate(ranking):

                idx = int(idx)

                if idx >= 0:
                    scores[idx] += weight / (20 + rank + 1)

    q = normalize_v5(question)

    founder_question = bool(
        re.search(r"مؤسس|founder", q)
    )

    us_question = bool(
        re.search(
            r"امريكا|الولايات المتحدة|delaware|usa|united states",
            q
        )
    )

    date_question = bool(
        re.search(
            r"متى|تاسس|formation|incorporat|when",
            q
        )
    )

    for idx in scores:

        text = normalize_v5(chunks[idx]["text"])

        if founder_question:

            if re.search(
                r"\bfounders?\b|co[\s-]?founder|founding team|مؤسس",
                text
            ):
                scores[idx] += 0.25

        if us_question and date_question:

            country_match = re.search(
                r"delaware|united states|\busa\b|ديلاوير|الولايات المتحدة",
                text
            )

            date_match = re.search(
                r"date of formation|certificate of formation|"
                r"incorporation date|تاريخ التاسيس",
                text
            )

            if country_match and date_match:
                scores[idx] += 0.40

    ranked = sorted(
        scores,
        key=scores.get,
        reverse=True
    )

    output = []
    seen = set()

    for idx in ranked:

        chunk = chunks[idx]

        key = (
            chunk["filename"],
            str(chunk["page"])
        )

        fingerprint = page_fingerprints.get(
            key,
            normalize_v5(chunk["text"])
        )

        if fingerprint in seen:
            continue

        seen.add(fingerprint)

        output.append({
            **chunk,
            "retrieval_score": scores[idx]
        })

        if len(output) >= top_results:
            break

    return output




def rag_chatbot_v53(question):

    q = normalize_v5(question)

    arabic = bool(
        re.search(r"[\u0600-\u06ff]", q)
    )

    missing = (
        "لم أجد معلومات موثقة وكافية للإجابة عن هذا السؤال في المستندات المتاحة."
        if arabic else
        "Insufficient verified information in the available documents."
    )

    # Preserve numeric extraction
    if (
        re.search(r"كم|عدد|how many|number of|headcount", q)
        and re.search(
            r"متدرب|شركات|شركة|موظف|جهات حكوم|"
            r"trainee|companies|employee|staff|government entities",
            q
        )
    ):
        return rag_v51_backup(question)

    results = advanced_search_v51(
        question,
        top_results=3
    )

    if not results:
        return missing

    language = "Arabic" if arabic else "English"

    # Test sources independently
    for source in results:

        text = source["text"].strip()

        if not text:
            continue

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the question using only "
                    "the provided document. "
                    f"Answer briefly in {language}. "
                    "Do not invent information. "
                    "If the document does not answer "
                    "the question, return NOT_FOUND."
                )
            },
            {
                "role": "user",
                "content": (
                    "Document:\n" + text
                    + "\n\nQuestion: " + question
                )
            }
        ]

        with active_lock:

            response = active_llm.create_chat_completion(
                messages=messages,
                temperature=0,
                max_tokens=80
            )

        answer = (
            response["choices"][0]["message"]["content"]
            or ""
        ).strip()

        print(
            "Candidate:",
            source["filename"],
            "| Page:",
            source["page"]
        )

        print("Raw Answer:", answer)

        if not answer:
            continue

        if re.search(
            r"NOT_FOUND|لا توجد|لم أجد|غير مذكور|"
            r"غير متوفر|لا يمكن تحديد|not mentioned|"
            r"not provided|insufficient",
            answer,
            re.I
        ):
            continue

        # Preliminary numerical consistency check
        answer_numbers = set(
            re.findall(r"\d+", answer)
        )

        source_numbers = set(
            re.findall(r"\d+", text)
        )

        if not answer_numbers.issubset(source_numbers):
            print("Rejected: numerical mismatch")
            continue

        return (
            f"{answer} [1]\n\n"
            f"Sources:\n"
            f"[1] File: {source['filename']}\n"
            f"Page: {source['page']}\n"
            f"Supporting text: {text}\n"
            "Extraction method: Focused evidence generation; "
            "verify answer against source"
        )

    return missing




def clean_v6(text):

    text = unicodedata.normalize("NFKC", str(text))

    text = text.translate(
        str.maketrans(
            "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹",
            "01234567890123456789"
        )
    )

    return re.sub(r"\s+", " ", text).strip()




def format_answer_v6(answer, source, evidence, method):

    return (
        f"{answer} [1]\n\n"
        f"Sources:\n"
        f"[1] File: {source['filename']}\n"
        f"Page: {source['page']}\n"
        f"Supporting text: {evidence}\n"
        f"Extraction method: {method}"
    )




def extract_legal_fields_v6(question):

    q = normalize_v5(question)

    registration_question = bool(
        re.search(
            r"رقم\s*(?:ال)?تسجيل|registration number|"
            r"state file number",
            q
        )
    )

    date_question = bool(
        re.search(
            r"متى|تاريخ|when|formation date|registration date",
            q
        )
    )

    jordan = bool(
        re.search(r"الاردن|الاردني|jordan", q)
    )

    usa = bool(
        re.search(
            r"امريكا|الولايات المتحدة|delaware|usa|united states",
            q
        )
    )

    if not (
        (registration_question or date_question)
        and (jordan or usa)
    ):
        return None

    results = advanced_search_v51(
        question,
        top_results=8
    )

    candidates = []

    for source in results:

        text = clean_v6(source["text"])

        if usa:

            if not re.search(
                r"delaware|united states",
                text,
                re.I
            ):
                continue

            if registration_question:

                pattern = (
                    r"(?:Delaware State File Number|"
                    r"File\s*Number)\s*:?\s*(\d+)"
                )

            elif date_question:

                pattern = (
                    r"(?:Date of formation\s*:\s*|"
                    r"\bFILED\s+\d{1,2}:\d{2}\s*(?:AM|PM)\s+)"
                    r"([A-Za-z]+\s+\d{1,2},?\s+\d{4}|"
                    r"\d{1,2}/\d{1,2}/\d{4})"
                )

        elif jordan:

            if not re.search(
                r"اردني|أردني|الأردن|الاردن|"
                r"مراقبة الشركات|الشركات مراقبة",
                text
            ):
                continue

            if registration_question:

                pattern = (
                    r"\((\d+)\)\s*:\s*"
                    r"رقم\s*التسجيل"
                    r"|رقم\s*التسجيل\s*:\s*\(?(\d+)\)?"
                )

            elif date_question:

                pattern = (
                    r"(\d{1,2}/\d{1,2}/\d{4})"
                    r"\s*:\s*التسجيل تاريخ"
                    r"|تاريخ التسجيل\s*:\s*"
                    r"(\d{1,2}/\d{1,2}/\d{4})"
                )

        match = re.search(
            pattern,
            text,
            re.I
        )

        if not match:
            continue

        value = next(
            (g for g in match.groups() if g),
            None
        )

        if not value:
            continue

        if date_question and not registration_question:

            if usa:

                formats = [
                    "%B %d, %Y",
                    "%B %d %Y",
                    "%m/%d/%Y"
                ]

            else:

                formats = ["%d/%m/%Y"]

            parsed = None

            for fmt in formats:

                try:
                    parsed = datetime.strptime(value, fmt)
                    break
                except ValueError:
                    pass

            if parsed is None:
                continue

            value = parsed.strftime("%d/%m/%Y")

        candidates.append({
            "value": value,
            "source": source,
            "evidence": match.group(0)
        })

    if not candidates:
        return None

    # Reject conflicting extracted values
    values = {c["value"] for c in candidates}

    if len(values) != 1:
        return None

    candidate = candidates[0]

    return format_answer_v6(
        candidate["value"],
        candidate["source"],
        candidate["evidence"],
        "Deterministic legal field extraction"
    )




def rag_chatbot_v6(question):

    q = normalize_v5(question)

    arabic = bool(
        re.search(r"[\u0600-\u06ff]", q)
    )

    missing = (
        "لم أجد معلومات موثقة وكافية للإجابة عن هذا السؤال في المستندات المتاحة."
        if arabic else
        "Insufficient verified information."
    )

    # Route aggregate metric questions correctly
    if re.search(
        r"كم|عدد|how many|number of|headcount",
        q
    ) and re.search(
        r"متدرب|شرك|موظف|جهات\s+(?:ال)?حكوم|"
        r"trainee|companies|employee|staff|government entities",
        q
    ):

        return rag_v51_backup(question)

    # Structured legal information
    legal_answer = extract_legal_fields_v6(question)

    if legal_answer is not None:
        return legal_answer

    # Avoid guessing recognized legal fields
    if re.search(
        r"رقم\s*(?:ال)?تسجيل|registration number|"
        r"state file number|متى تاسست|formation date",
        q
    ) and re.search(
        r"الاردن|jordan|امريكا|الولايات المتحدة|"
        r"usa|delaware|united states",
        q
    ):

        return missing

    # General document questions
    answer = rag_v6_fallback(question)

    answer_body = answer.split(
        "\n\nSources:"
    )[0]

    # Reject negative answers carrying misleading citations
    if re.search(
        r"لا يوجد|لا توجد|لا يمكنني|لا يمكن تحديد|"
        r"لم اجد|لم أجد|لم تقدم|غير مذكور|"
        r"NOT_FOUND|insufficient|not mentioned",
        answer_body,
        re.I
    ):
        return missing

    # Improve common mixed-language terminology
    answer_body = re.sub(
        r"الFounderين",
        "المؤسسان",
        answer_body,
        flags=re.I
    )

    if "\n\nSources:" in answer:

        return (
            answer_body
            + "\n\nSources:"
            + answer.split("\n\nSources:", 1)[1]
        )

    return answer_body





rag_v6_fallback = rag_chatbot_v53
rag_chatbot = rag_chatbot_v6

RAG_VERSION = "6.0 - Hybrid Evidence Intelligence"
RAG_MODE = "Optimized GGUF CPU"
MODEL_ID = "Qwen 2.5 1.5B - Q4_K_M"
