import json
import re
from typing import Any, Dict

from src.agents.financial_agent import FinancialAgentBuilder
from src.chat.converstation_history import ConversationHistory
from src.core.calcualtor import ExpressionCalculator
from src.logger import get_logger
from src.models.persona import PersonaStrEnum
from src.models.record import Record
from src.models.response import ResponseSchema

logger = get_logger(__name__)


class FinancialChatSession:
    def __init__(self, record: Record, history_limit: int = 10) -> None:
        self.record = record

        self.resolver_state = ConversationHistory(max_turns=history_limit)

        self.resolver_agent = FinancialAgentBuilder(
            system_prompt_persona=PersonaStrEnum.RESOLVER
        ).build_agent()

        self.analyst_agent = FinancialAgentBuilder(
            system_prompt_persona=PersonaStrEnum.ANALYST
        ).build_agent()

        self.calculator = ExpressionCalculator()

        self.resolver_state.append("system", self._build_base_context())

    # --------------------------------------------------
    # CONTEXT BUILDING
    # --------------------------------------------------
    def _build_base_context(self) -> str:
        sections = []

        if getattr(self.record.doc, "pre_text", None):
            sections.append("PRE TEXT:\n" + self.record.doc.pre_text.strip())

        if getattr(self.record.doc, "table", None):
            table_lines = []
            for date, row in self.record.doc.table.items():
                row_summary = ", ".join(f"{k}: {v}" for k, v in row.items())
                table_lines.append(f"{date}: {row_summary}")

            sections.append("TABLE:\n" + "\n".join(table_lines))

        return "DOCUMENT CONTEXT\n\n" + "\n\n".join(sections)

    # --------------------------------------------------
    # RESOLVER
    # --------------------------------------------------
    async def _resolve_question(self, question: str) -> str:
        prompt = f"""
Rewrite the user's question into a clear, standalone financial question.

CRITICAL:
- Resolve "it", "this", "that"
- Preserve metric and entity
- Preserve time references

DO NOT:
- answer the question
- compute anything
- extract numbers
- return JSON

Conversation:
{self.resolver_state.flatten()}

Question:
{question}

Return ONLY the rewritten question.
"""

        output = await self.resolver_agent.run(prompt)
        resolved = output.output.strip()

        # Store interaction (resolver only)
        self.resolver_state.append("user", question)
        self.resolver_state.append("assistant", resolved)

        return resolved


    # --------------------------------------------------
    # ANALYST PROMPT (STATELESS)
    # --------------------------------------------------
    def _build_analyst_prompt(self, resolved_question: str) -> str:

        return f"""{self._build_base_context()}

QUESTION:
{resolved_question}

Return ONLY a valid JSON object.
"""

    # --------------------------------------------------
    # SAFE JSON PARSER
    # --------------------------------------------------
    def _parse_output(self, text: str) -> Dict[str, Any]:
        try:
            return json.loads(text)
        except Exception:
            pass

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
    # MAIN ENTRY POINT
    # --------------------------------------------------
    async def ask(self, question: str) -> ResponseSchema:
        logger.info("User question: %s", question)

        # --------------------------
        # STEP 1: Resolve
        # --------------------------
        resolved_question = await self._resolve_question(question)
        logger.info("Resolved question: %s", resolved_question)

        # --------------------------
        # STEP 2: Build prompt
        # --------------------------
        prompt = self._build_analyst_prompt(resolved_question)

        # --------------------------
        # STEP 3: LLM call
        # --------------------------
        output = await self.analyst_agent.run(prompt)
        logger.info("Raw model output: %s", output.output)
        text = output.output

        logger.debug("Model output:\n%s", text)

        parsed = self._parse_output(text)

        # --------------------------
        # STEP 4: Execute result
        # --------------------------
        if parsed["type"] == "extract":
            result = float(parsed["value"])

        elif parsed["type"] == "compute":
            result = self.calculator.evaluate(parsed["expr"])

        else:
            raise ValueError(f"Unknown response type: {parsed['type']}")

        return ResponseSchema(
            reasoning=text,
            value=result,
        )