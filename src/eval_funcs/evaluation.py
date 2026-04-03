import json
from typing import Any

from config import settings
from src.chat.session import FinancialChatSession
from src.data.loader import load_record
from src.logger import get_logger
from src.models.record import Record

logger = get_logger(__name__)


async def test_record(
    record_id: str, record_doc: Record, record: dict[str, Any]
) -> tuple[float, int, int]:
    """
    Returns:
        accuracy, total_questions, failure_count
    """
    session = FinancialChatSession(record_doc)
    correct_count = 0
    failure_count = 0
    total = len(record["dialogue"]["conv_answers"])

    for idx, expected in enumerate(record["dialogue"]["conv_answers"]):
        question = record["dialogue"]["conv_questions"][idx]

        try:
            generated = await session.ask(question)

            norm_expected = round(float(expected.strip().replace("%", "")), 1)
            result_value = round(float(generated.value), 1)

            if abs(result_value - norm_expected) < 1e-4:
                correct_count += 1
            else:
                logger.error(
                    f"record_id={record_id} question={question} expected={norm_expected} "
                    f"got={result_value} reasoning={generated.reasoning}"
                )

        except Exception as e:
            failure_count += 1
            logger.error(
                f"record_id={record_id} question={question} ERROR={str(e)}"
            )
            continue

    accuracy = correct_count / total if total > 0 else 0.0
    failure_rate = failure_count / total if total > 0 else 0.0

    logger.info(
        f"record_id={record_id} question=SUMMARY total={total} correct={correct_count} "
        f"failures={failure_count} accuracy={accuracy:.4f} failure_rate={failure_rate:.4f}"
    )

    return accuracy, total, failure_count


async def test_all_train_records() -> None:
    file_path = settings.data_path
    with open(file_path) as f:
        data = json.load(f)

    train_records = data.get("train", [])

    if not train_records:
        logger.warning(
            "record_id=N/A question=N/A expected=N/A got=N/A reasoning=No train records found"
        )
        return

    overall_correct = 0
    overall_total = 0
    overall_failures = 0

    for record in train_records[0:1200:120]:
        rec_id = record["id"]
        record_doc = load_record(rec_id)

        acc, total_qs, failures = await test_record(rec_id, record_doc, record)

        overall_correct += int(acc * total_qs)
        overall_total += total_qs
        overall_failures += failures

        logger.info(
            f"record_id={rec_id} question=SUMMARY total={total_qs} "
            f"correct={int(acc*total_qs)} failures={failures} "
            f"accuracy_pct={acc*100:.2f}"
        )

    overall_accuracy = overall_correct / overall_total if overall_total > 0 else 0.0
    overall_failure_rate = (
        overall_failures / overall_total if overall_total > 0 else 0.0
    )

    logger.info(
        f"record_id=ALL question=SUMMARY total={overall_total} correct={overall_correct} "
        f"failures={overall_failures} overall_accuracy_pct={overall_accuracy*100:.2f} "
        f"overall_failure_rate={overall_failure_rate:.4f}"
    )