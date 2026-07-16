from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Sequence

from src.prompts import get_refusal_text, normalize_response_language


TOPIC_KEYWORDS = {
    "ai_tool_policy": [
        "ai",
        "llm",
        "gemini",
        "tool",
        "prompt",
        "draft",
        "人工知能",
        "aiツール",
        "下書き",
        "生成",
        "AI工具",
        "草稿",
        "起草",
    ],
    "sns_guideline": [
        "sns",
        "social",
        "post",
        "posting",
        "reply",
        "dm",
        "投稿",
        "返信",
        "ソーシャル",
        "发布",
        "社媒",
    ],
    "information_security": [
        "security",
        "password",
        "credential",
        "device",
        "access",
        "セキュリティ",
        "パスワード",
        "認証",
        "安全",
        "密码",
    ],
    "copyright_material": [
        "copyright",
        "license",
        "image",
        "music",
        "asset",
        "rights",
        "著作権",
        "素材",
        "ライセンス",
        "版权",
    ],
    "talent_privacy": [
        "talent",
        "privacy",
        "private",
        "rumor",
        "personal",
        "タレント",
        "プライバシー",
        "噂",
        "隐私",
        "艺人",
    ],
    "fan_content": [
        "fan",
        "submission",
        "artwork",
        "ugc",
        "repost",
        "ファン",
        "投稿作品",
        "二次利用",
        "粉丝",
        "投稿",
    ],
    "expense_policy": [
        "expense",
        "reimburse",
        "receipt",
        "tier",
        "経費",
        "精算",
        "領収書",
        "报销",
        "费用",
    ],
    "incident_response": [
        "incident",
        "controversy",
        "criticism",
        "holding",
        "crisis",
        "炎上",
        "事故",
        "初動",
        "危機",
        "舆情",
    ],
}


MOCK_ANSWERS = {
    "en": {
        "ai_tool_policy": (
            "AI tools may be used for drafting, rewriting, summarizing approved sample materials, "
            "and brainstorming, but the output must remain a draft until reviewed by a human. "
            "Do not enter confidential, private, unpublished, or credential-related information into external AI tools."
        ),
        "sns_guideline": (
            "For sensitive SNS content, pause publishing, classify the topic, collect source context, "
            "and avoid one-person judgment. Public replies should not confirm private facts or add unsupported details."
        ),
        "information_security": (
            "Do not place confidential information, credentials, private schedules, unreleased materials, "
            "or personal data into public tools or unmanaged storage. Suspected security events should be preserved and escalated."
        ),
        "copyright_material": (
            "Do not assume public material is reusable. Use only approved assets, original work, "
            "or material with a clear permission record that matches platform, format, and intended use."
        ),
        "talent_privacy": (
            "Do not confirm, deny, quote, or hint at private talent information. If rumors involve private details, "
            "avoid repeating them and escalate through the incident response workflow when the issue is spreading."
        ),
        "fan_content": (
            "Viewing fan content is not permission to reuse it. Campaign reuse requires a permission record "
            "covering the specific creator, use, platform, and attribution requirement."
        ),
        "expense_policy": (
            "A reimbursement request should include a receipt or equivalent record, date, category, "
            "business purpose, and requester note. Missing receipts should be flagged for review."
        ),
        "incident_response": (
            "During a public incident, pause non-essential posting, preserve context, avoid speculation, "
            "separate confirmed facts from assumptions, and decide whether a short neutral holding message is needed."
        ),
    },
    "zh": {
        "ai_tool_policy": "可以使用 AI 工具做草稿、改写、摘要和头脑风暴，但输出内容必须经过人工确认后才能用于对外沟通。不要把机密、隐私、未公开信息或凭证相关内容输入外部 AI 工具。",
        "sns_guideline": "涉及敏感 SNS 内容时，应先暂停发布、判断议题性质、收集来源上下文，并避免由单人直接决定。公开回复不应确认私人事实，也不应加入没有依据的新细节。",
        "information_security": "不要把机密信息、凭证、私人日程、未公开素材或个人数据放入公开工具或非受管存储。疑似安全事件应保留证据并升级处理。",
        "copyright_material": "不能因为素材公开可见就默认可以复用。应使用已批准素材、原创内容，或具备清晰许可记录且用途、平台、格式相匹配的材料。",
        "talent_privacy": "不要确认、否认、引用或暗示 talent 的私人信息。涉及私人细节的传闻不应被重复扩散，若传播加速，应进入事故应对流程。",
        "fan_content": "看到粉丝内容不等于获得复用许可。若用于活动，需要有覆盖创作者、用途、平台和署名要求的 permission record。",
        "expense_policy": "报销申请应包含收据或等效记录、日期、类别、业务目的和申请人备注。缺少收据的申请应标记为待审核。",
        "incident_response": "发生公开事故时，应暂停非必要发布、保留上下文、避免猜测，区分已确认事实和假设，并判断是否需要简短中性的 holding message。",
    },
    "ja": {
        "ai_tool_policy": "AI ツールは下書き、リライト、要約、ブレインストーミングに利用できます。ただし、外部向けに使う前に必ず人が確認する必要があります。機密情報、個人情報、未公開情報、認証情報に関わる内容を外部 AI ツールへ入力してはいけません。",
        "sns_guideline": "センシティブな SNS 投稿では、まず投稿を止め、トピックを分類し、根拠となる文脈を集め、単独判断を避けます。公開返信では非公開の事実を確認したり、根拠のない詳細を追加したりしないでください。",
        "information_security": "機密情報、認証情報、非公開スケジュール、未公開素材、個人データを公開ツールや管理外ストレージに置いてはいけません。セキュリティ事象が疑われる場合は、証跡を保全してエスカレーションします。",
        "copyright_material": "公開されている素材でも、そのまま再利用できるとは限りません。承認済み素材、オリジナル制作物、または用途・媒体・形式に合う明確な許諾記録がある素材を使います。",
        "talent_privacy": "タレントの非公開情報について、確認、否定、引用、示唆をしてはいけません。私的情報を含む噂は繰り返さず、拡散が速い場合は incident response workflow にエスカレーションします。",
        "fan_content": "ファンコンテンツを閲覧できることは再利用許可を意味しません。キャンペーンで使う場合は、制作者、用途、プラットフォーム、クレジット条件を含む permission record が必要です。",
        "expense_policy": "経費申請には、領収書または同等の記録、日付、カテゴリ、業務目的、申請者メモを含めます。領収書がない場合は自動承認せず、レビュー対象として扱います。",
        "incident_response": "公開上の incident が発生した場合は、不要不急の投稿を止め、文脈を保全し、推測を避け、確認済み事実と仮説を分けます。そのうえで短く中立的な holding message が必要か判断します。",
    },
}

SOURCE_LABELS = {
    "en": "Sources",
    "zh": "引用来源",
    "ja": "参照元",
}


@dataclass(frozen=True)
class MockScenario:
    name: str
    markers: Sequence[str]
    sections: Sequence[str]
    evidence_terms: Sequence[str]
    answers: Dict[str, str]


MOCK_SCENARIOS: Dict[str, Sequence[MockScenario]] = {
    "fan_content": (
        MockScenario(
            name="permission_obtained",
            markers=(
                "obtained permission",
                "have permission",
                "got permission",
                "creator agreed",
                "获得了粉丝许可",
                "获得粉丝许可",
                "已经获得许可",
                "拿到许可",
                "取得了许可",
                "許可を得",
                "許諾を得",
            ),
            sections=("permission record", "examples"),
            evidence_terms=("requested use", "allowed platform", "attribution", "specific use"),
            answers={
                "en": (
                    "Permission can make the campaign use conditionally acceptable, but only when the record "
                    "covers this creator, the specific campaign/KV use, the allowed platform, and attribution. "
                    "A generic approval or permission for a different use is not enough."
                ),
                "zh": (
                    "获得许可后可以有条件地用于活动，但 permission record 必须明确覆盖该创作者、"
                    "本次活动/KV 的具体用途、允许发布的平台和署名要求。笼统同意或只覆盖其他用途的许可仍然不够。"
                ),
                "ja": (
                    "許諾を得ていれば条件付きでキャンペーン利用できます。ただし permission record が、"
                    "制作者、今回のキャンペーン/KV という具体的用途、利用可能な媒体、クレジット条件を"
                    "明確にカバーしている必要があります。包括的な同意や別用途の許諾だけでは不十分です。"
                ),
            },
        ),
        MockScenario(
            name="internal_preview",
            markers=(
                "internal preview",
                "internal mockup",
                "内部预览",
                "内部预演",
                "内部草稿",
                "社内プレビュー",
                "社内確認",
            ),
            sections=("viewing vs reusing", "permission record"),
            evidence_terms=("separate use case", "before reuse", "permission record"),
            answers={
                "en": (
                    "An internal preview does not automatically remove the permission requirement. Merely viewing "
                    "public fan content for awareness is allowed, but copying, editing, or placing it in a preview "
                    "is a separate reuse case and should be covered by a matching permission record."
                ),
                "zh": (
                    "仅用于内部预览也不会自动免除许可要求。为了了解社区动态而查看公开粉丝内容可以，"
                    "但把素材复制、编辑或放进预览稿已经属于独立的复用场景，应有匹配该用途的 permission record。"
                ),
                "ja": (
                    "社内プレビューであっても許諾要件が自動的になくなるわけではありません。"
                    "コミュニティ把握のための閲覧はできますが、素材をコピー、編集、またはプレビューへ"
                    "配置する行為は別の再利用であり、その用途に合う permission record が必要です。"
                ),
            },
        ),
    ),
    "expense_policy": (
        MockScenario(
            name="missing_receipt",
            markers=(
                "missing",
                "no receipt",
                "without a receipt",
                "缺少",
                "没有收据",
                "没收据",
                "紛失",
                "領収書がない",
            ),
            sections=("receipts and notes",),
            evidence_terms=("missing receipts", "flagged for review"),
            answers={
                "en": (
                    "If the receipt or equivalent record is missing, the request should not be automatically "
                    "approved. Flag it for review and retain the date, category, business purpose, and requester note "
                    "so the reviewer can assess the exception."
                ),
                "zh": (
                    "如果缺少收据或等效记录，申请不能自动通过，应标记为待审核；同时保留日期、类别、"
                    "业务目的和申请人备注，供审核人判断例外情况。"
                ),
                "ja": (
                    "領収書または同等の記録がない場合は自動承認せず、レビュー対象にします。"
                    "例外を判断できるよう、日付、カテゴリ、業務目的、申請者メモは残してください。"
                ),
            },
        ),
    ),
    "sns_guideline": (
        MockScenario(
            name="already_posted",
            markers=(
                "already posted",
                "already published",
                "already been posted",
                "has been posted",
                "已经发布",
                "已经发出",
                "已经发了",
                "已发布",
                "投稿済み",
                "公開済み",
            ),
            sections=("deletion and correction",),
            evidence_terms=("post url", "timestamp", "before editing or deleting", "correction"),
            answers={
                "en": (
                    "If the risky post is already live, first capture its URL, timestamp, draft text, and the reason "
                    "for concern before editing or deleting it. Any public correction should be concise and must not "
                    "introduce unsupported facts."
                ),
                "zh": (
                    "如果风险内容已经发布，编辑或删除前应先保存帖子 URL、时间戳、原始文案和风险原因。"
                    "如需公开更正，措辞应简短，并且不能加入未经支持的新事实。"
                ),
                "ja": (
                    "リスクのある投稿がすでに公開済みなら、編集・削除の前に URL、時刻、原文、"
                    "懸念理由を記録します。公開訂正は簡潔にし、裏付けのない新情報を加えてはいけません。"
                ),
            },
        ),
    ),
    "talent_privacy": (
        MockScenario(
            name="public_denial",
            markers=(
                "publicly deny",
                "deny it publicly",
                "公开否认",
                "公开辟谣",
                "对外否认",
                "公に否定",
                "公式に否定",
            ),
            sections=("private information", "responding to rumors"),
            evidence_terms=("must not confirm, deny", "avoid confirmation", "neutral language"),
            answers={
                "en": (
                    "No. A public denial can still confirm that the private claim is being treated as factual. "
                    "Do not confirm or deny the detail; use neutral language and escalate through incident response "
                    "if the rumor is spreading."
                ),
                "zh": (
                    "不应公开否认，因为否认本身也可能变相确认该私人信息值得被当作事实回应。"
                    "不要确认或否认具体细节；应使用中性措辞，传闻快速扩散时进入事故应对流程。"
                ),
                "ja": (
                    "公に否定すべきではありません。否定自体が、その非公開情報を事実として扱っている"
                    "ことを示す可能性があります。詳細は肯定も否定もせず、中立表現を使い、拡散時は"
                    "incident response にエスカレーションします。"
                ),
            },
        ),
    ),
    "incident_response": (
        MockScenario(
            name="record_next_step",
            markers=(
                "who records",
                "record the next step",
                "谁记录",
                "谁来记录",
                "谁负责记录",
                "誰が記録",
                "記録する担当",
            ),
            sections=("post-incident review",),
            evidence_terms=("record the timeline", "decisions", "public messages", "source materials"),
            answers={
                "en": (
                    "The policy does not name a specific individual owner. It requires staff to record the timeline, "
                    "decisions, public messages, source materials, and lessons learned after the incident is stable; "
                    "the responsible owner therefore needs to be assigned through the risk-response path."
                ),
                "zh": (
                    "政策没有指定某个具体个人负责记录。它要求事故稳定后记录时间线、决策、公开信息、"
                    "来源材料和复盘结论，因此具体负责人需要由风险应对流程另行指定。"
                ),
                "ja": (
                    "ポリシーは特定個人の担当者を指定していません。incident が安定した後に、"
                    "タイムライン、判断、公開メッセージ、資料、学びを記録するよう求めているため、"
                    "実際の担当者は risk-response 経路で割り当てる必要があります。"
                ),
            },
        ),
    ),
}


DEFAULT_EVIDENCE_PROFILES: Dict[str, MockScenario] = {
    "ai_tool_policy": MockScenario(
        "default",
        (),
        ("approved demo use cases", "prohibited inputs", "human review requirement"),
        ("reviewed by a human", "must not enter", "factual accuracy"),
        {},
    ),
    "sns_guideline": MockScenario(
        "default",
        (),
        ("sensitive content review", "replies and direct messages"),
        ("pause publishing", "single-person judgment", "should not confirm private facts"),
        {},
    ),
    "information_security": MockScenario(
        "default",
        (),
        ("prohibited", "incident", "credentials"),
        ("confidential", "credentials", "preserve"),
        {},
    ),
    "copyright_material": MockScenario(
        "default",
        (),
        ("approved", "permission", "license"),
        ("permission record", "intended use", "approved"),
        {},
    ),
    "talent_privacy": MockScenario(
        "default",
        (),
        ("private information", "responding to rumors"),
        ("must not confirm, deny", "avoid confirmation", "incident response"),
        {},
    ),
    "fan_content": MockScenario(
        "default",
        (),
        ("viewing vs reusing", "permission record", "examples"),
        ("does not create permission", "requested use", "specific use"),
        {},
    ),
    "expense_policy": MockScenario(
        "default",
        (),
        ("receipts and notes",),
        ("receipt or equivalent record", "business purpose", "requester note"),
        {},
    ),
    "incident_response": MockScenario(
        "default",
        (),
        ("first response principles", "initial triage", "holding message"),
        ("pause non-essential posting", "avoid speculation", "holding message"),
        {},
    ),
}


def detect_topic(question: str) -> str | None:
    lowered = question.lower()
    compacted = re.sub(r"\s+", "", lowered)
    scores = {}
    for topic, keywords in TOPIC_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            normalized = keyword.lower()
            if normalized.isascii() and len(normalized) <= 3:
                matched = re.search(
                    rf"(?<![a-z0-9]){re.escape(normalized)}(?![a-z0-9])",
                    lowered,
                )
                score += int(matched is not None)
            elif not normalized.isascii():
                score += int(re.sub(r"\s+", "", normalized) in compacted)
            else:
                score += int(normalized in lowered)
        if score:
            scores[topic] = score

    if not scores:
        return None
    return max(scores, key=scores.get)


def _current_turn_text(question: str, current_question: str | None = None) -> str:
    if current_question:
        return current_question.strip()
    marker = "follow-up question:"
    lowered = question.lower()
    if marker in lowered:
        return question[lowered.rfind(marker) + len(marker) :].strip()
    return question.strip()


def detect_scenario(topic: str, current_question: str) -> MockScenario | None:
    lowered = current_question.lower()
    for scenario in MOCK_SCENARIOS.get(topic, ()):
        if any(marker.lower() in lowered for marker in scenario.markers):
            return scenario
    return None


def _chunk_match_score(chunk: Dict[str, object], scenario: MockScenario | None) -> int:
    if scenario is None:
        return 0
    metadata = chunk.get("metadata", {})
    if not isinstance(metadata, dict):
        metadata = {}
    section = str(metadata.get("section_title", "")).lower()
    text = str(chunk.get("text", "")).lower()
    section_score = sum(4 for value in scenario.sections if value.lower() in section)
    evidence_score = sum(1 for value in scenario.evidence_terms if value.lower() in text)
    return section_score + evidence_score


def select_citation_chunks(
    topic: str,
    chunks: Sequence[Dict[str, object]],
    scenario: MockScenario | None = None,
    limit: int = 3,
) -> List[Dict[str, object]]:
    matching = []
    for position, chunk in enumerate(chunks):
        metadata = chunk.get("metadata", {})
        if isinstance(metadata, dict) and metadata.get("category") == topic:
            matching.append((_chunk_match_score(chunk, scenario), position, chunk))
    matching.sort(key=lambda item: (-item[0], item[1]))

    if scenario:
        matching = [item for item in matching if item[0] > 0]
    return [item[2] for item in matching[:limit]]


def format_chunk_ids(chunks: Sequence[Dict[str, object]]) -> str:
    ids = []
    for chunk in chunks:
        metadata = chunk.get("metadata", {})
        chunk_id = metadata.get("chunk_id") if isinstance(metadata, dict) else None
        ids.append(str(chunk_id or chunk.get("id")))
    return ", ".join(f"[{chunk_id}]" for chunk_id in ids)


def generate_mock_answer(
    question: str,
    chunks: Sequence[Dict[str, object]],
    response_language: str | None = "auto",
    current_question: str | None = None,
) -> Dict[str, object]:
    language = normalize_response_language(response_language, question)
    refusal_text = get_refusal_text(language)
    topic = detect_topic(question)
    if topic is None:
        return {
            "answer": refusal_text,
            "provider": "mock",
            "language": language,
            "used_chunk_ids": [],
            "is_refusal": True,
        }

    current_turn = _current_turn_text(question, current_question)
    scenario = detect_scenario(topic, current_turn)
    evidence_profile = scenario or DEFAULT_EVIDENCE_PROFILES.get(topic)
    citation_chunks = select_citation_chunks(topic, chunks, scenario=evidence_profile)
    if not citation_chunks:
        return {
            "answer": refusal_text,
            "provider": "mock",
            "language": language,
            "used_chunk_ids": [],
            "is_refusal": True,
        }

    citation_ids = format_chunk_ids(citation_chunks)
    answer_text = scenario.answers[language] if scenario else MOCK_ANSWERS[language][topic]
    answer = f"{answer_text}\n\n{SOURCE_LABELS[language]}: {citation_ids}"
    used_ids = [
        str(chunk.get("metadata", {}).get("chunk_id") or chunk.get("id"))
        for chunk in citation_chunks
        if isinstance(chunk.get("metadata", {}), dict)
    ]

    return {
        "answer": answer,
        "provider": "mock",
        "model": f"mock-rules:{topic}:{scenario.name if scenario else 'default'}",
        "language": language,
        "used_chunk_ids": used_ids,
        "is_refusal": False,
    }
