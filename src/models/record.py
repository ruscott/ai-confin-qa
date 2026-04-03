from typing import Any

from pydantic import BaseModel


class FinancialDoc(BaseModel):
    pre_text: str
    post_text: str
    table: dict[str, dict[str, Any]]


class Record(BaseModel):
    id: str
    doc: FinancialDoc
