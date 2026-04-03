import json
import re
from typing import Any, Dict

from src.agents.financial_agent import FinancialAgentBuilder
from src.chat.converstation_history import ConversationHistory
from src.logger import get_logger
from src.models.persona import PersonaStrEnum
from src.models.record import Record
from src.models.response import ResponseSchema

logger = get_logger(__name__)


class FinancialChatSession:
    def __init__(self, record: Record, history_limit: int = 10) -> None:
        self.record = record
        self.state = ConversationHistory(max_turns=history_limit)

        # ✅ MAIN ANALYST AGENT (unchanged)
        self.analyst_agent = FinancialAgentBuilder(
            system_prompt_persona=PersonaStrEnum.ANALYST
        ).build_agent()

        # ✅ NEW: RESOLVER AGENT (separate role)
        self.resolver_agent = FinancialAgentBuilder(
            system_prompt_persona=PersonaStrEnum.RESOLVER
        ).build_agent()

        self.ops = {
            "subtract": lambda a, b: a - b,
            "divide": lambda a, b: a / b,
            "multiply": lambda a, b: a * b,
            "add": lambda a, b: a + b,
            "percentage_change": lambda a, b: (a - b) / b * 100,
        }

        # lightweight base context
        self.state.append("system", self._build_base_context())

    # --------------------------------------------------
    def _build_base_context(self) -> str:
        sections = []

        if getattr(self.record.doc, "pre_text", None):
            sections.append("PRE TEXT:\n" + self.record.doc.pre_text.strip())

        return "DOCUMENT CONTEXT\n\n" + "\n\n".join(sections)

    # --------------------------------------------------
    def _is_bad_resolution(self, text: str) -> bool:
        return (
            text.startswith("{")
            or any(x in text.lower() for x in ["type", "value", "op"])
            or len(text.split()) < 3
        )

    # --------------------------------------------------
    async def _resolve_question(self, question: str) -> str:
        """
        Rewrite question safely (NO reasoning allowed)
        """
        prompt = f"""
Using the conversation history and document context, rewrite the user's question into a clear, standalone question that can be answered using the provided financial data.

DO NOT:
- answer the question
- extract numbers
- return JSON
- perform calculations

Conversation:
{self.state.get_user_messages()}

Question:
{question}

Return ONE rewritten question as plain text.
"""

        output = await self.resolver_agent.run(prompt)
        text = output.output.strip()
        return text

    # --------------------------------------------------
    def _filter_table(self, question: str) -> str:
        """
        Improved metric-aware filtering
        """
        q = question.lower()

        important_terms = [
            "average", "weighted", "fair value", "share",
            "expense", "rate", "cost", "sales", "profit"
        ]

        filtered_lines = []

        for date, row in self.record.doc.table.items():
            row_text = " ".join(f"{k} {v}" for k, v in row.items()).lower()

            if any(term in q for term in important_terms):
                if any(term in row_text for term in important_terms):
                    row_summary = ", ".join(f"{k}: {v}" for k, v in row.items())
                    filtered_lines.append(f"{date}: {row_summary}")

        # fallback
        if not filtered_lines:
            for date, row in self.record.doc.table.items():
                row_summary = ", ".join(f"{k}: {v}" for k, v in row.items())
                filtered_lines.append(f"{date}: {row_summary}")

        return "TABLE:\n" + "\n".join(filtered_lines)

    # --------------------------------------------------
    def _parse_output(self, text: str) -> Dict[str, Any]:
        try:
            return json.loads(text)
        except Exception:
            pass

        # attempt cleanup
        cleaned = text.replace("'", '"')

        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            logger.error(f"Invalid JSON output:\n{text}")
            raise ValueError("No valid JSON found")

        try:
            return json.loads(match.group(0))
        except Exception as e:
            logger.error(f"Still invalid JSON:\n{match.group(0)}")
            raise e

    # --------------------------------------------------
    def _eval_expr(self, expr: Any) -> float:
        if isinstance(expr, (int, float)):
            return float(expr)

        if not isinstance(expr, dict):
            raise ValueError(f"Invalid expr node: {expr}")

        op = expr.get("op")
        if op not in self.ops:
            raise ValueError(f"Unknown operation: {op}")

        left = self._eval_expr(expr["left"])
        right = self._eval_expr(expr["right"])

        return self.ops[op](left, right)

    # --------------------------------------------------
    async def ask(self, question: str) -> ResponseSchema:
        logger.info("User question: %s", question)

        self.state.append("user", question)

        # --------------------------
        # STEP 1: Resolve question
        # --------------------------
        resolved_question = await self._resolve_question(question)
        logger.info("Resolved question: %s", resolved_question)

        # --------------------------
        # STEP 2: Filter table
        # --------------------------
        filtered_table = self._filter_table(resolved_question)

        # --------------------------
        # BUILD CONTEXT (TABLE FIRST 🔥)
        # --------------------------
        context = "DOCUMENT CONTEXT\n\n"
        context += filtered_table

        if getattr(self.record.doc, "pre_text", None):
            context += "\n\nPRE TEXT:\n" + self.record.doc.pre_text.strip()

        # inject memory
        context += "\n\nKNOWN VALUES:\n"
        for msg in reversed(self.state.messages):
            if "LAST_RESULT" in msg["content"]:
                context += msg["content"] + "\n"
                break

        # --------------------------
        # FINAL PROMPT
        # --------------------------
        full_prompt = (
            self.state.flatten()
            + "\n\n"
            + context
            + "\n\nQUESTION:\n"
            + resolved_question
        )

        # --------------------------
        # LLM CALL
        # --------------------------
        output = await self.analyst_agent.run(full_prompt)
        text = output.output

        self.state.append("assistant", text)

        logger.debug("Model output:\n%s", text)

        parsed = self._parse_output(text)

        # --------------------------
        # EXTRACTION
        # --------------------------
        if parsed["type"] == "extract":
            result = float(parsed["value"])

            self.state.append("system", f"LAST_RESULT: {result}")
            self.state.append("system", f"LAST_QUESTION: {resolved_question}")

            return ResponseSchema(reasoning=text, value=result)

        # --------------------------
        # COMPUTE
        # --------------------------
        if parsed["type"] == "compute":
            result = self._eval_expr(parsed["expr"])

            self.state.append("system", f"LAST_RESULT: {result}")
            self.state.append("system", f"LAST_QUESTION: {resolved_question}")

            return ResponseSchema(reasoning=text, value=result)

        raise ValueError(f"Unknown type: {parsed['type']}")