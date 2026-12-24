
import argparse
import logging
import sys

from sqlalchemy import select

from backend.core.config import settings
from backend.core.database import SessionLocal
from backend.models.document import Document
from backend.services.advanced_retrieval_pipeline import (
    AdvancedRetrievalPipeline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s - %(message)s",
)

logger = logging.getLogger(__name__)


def run_live_retrieval_check(query: str) -> None:
    """Run retrieval against real SQL, Qdrant and model services."""

    if not settings.openai_api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is missing from the application configuration."
        )

    pipeline = AdvancedRetrievalPipeline()

    with SessionLocal() as db:
        # Step 1: Find an existing successfully indexed document.
        statement = (
            select(Document)
            .where(Document.ingestion_status == "indexed")
            .order_by(Document.created_at.desc())
            .limit(1)
        )

        document = db.scalars(statement).first()

        if document is None:
            raise RuntimeError(
                "No indexed documents found. Upload and index a document first."
            )

        tenant_id = document.tenant_id

        logger.info("Found indexed document: %s", document.filename)
        logger.info("Document ID: %s", document.id)
        logger.info("Tenant ID: %s", tenant_id)

        # Step 2: Execute the complete retrieval pipeline.
        response = pipeline.search(
            db,
            query,
            tenant_id=tenant_id,
            top_k=5,
            candidate_multiplier=3,
            rrf_k=60,
            lambda_mult=0.7,
        )

        # Step 3: Validate the response.
        if response["tenant_id"] != tenant_id:
            raise AssertionError("Tenant isolation validation failed.")

        results = response["results"]

        for result in results:
            payload = result.get("payload", {})

            if payload.get("tenant_id") != tenant_id:
                raise AssertionError(
                    "A result from another tenant was returned."
                )

        # Step 4: Print the results.
        print("\n========== LIVE RETRIEVAL RESULT ==========")

        print("Original query:", response["original_query"])
        print("Rewritten query:", response["rewritten_query"])
        print("Rewrite status:", response["rewrite_status"])
        print("Tenant ID:", response["tenant_id"])

        print("Hybrid candidates:", response["hybrid_candidate_count"])
        print("RRF candidates:", response["rrf_candidate_count"])
        print("MMR candidates:", response["mmr_result_count"])
        print("Final results:", response["final_result_count"])

        print("\n========== RETRIEVED CHUNKS ==========")

        for index, result in enumerate(results, start=1):
            payload = result.get("payload", {})

            print(f"\nResult {index}")
            print("Document ID:", payload.get("document_id"))
            print("Chunk ID:", payload.get("chunk_id"))
            print("Cross-Encoder score:", result.get("cross_encoder_score"))
            print("Text:", payload.get("text", "")[:500])

        if not results:
            print("\nNo relevant chunks were retrieved.")

        if response["rewrite_status"] != "success":
            logger.warning(
                "Query rewriting used fallback. Check the application logs "
                "and OpenAI configuration."
            )

        print("\nTenant isolation validation: PASSED")
        print("Live retrieval execution: COMPLETED")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run a live advanced retrieval integration check."
    )

    parser.add_argument(
        "--query",
        required=True,
        help="A question related to an already indexed document.",
    )

    args = parser.parse_args()

    try:
        run_live_retrieval_check(args.query)
    except Exception:
        logger.exception("Live retrieval check failed.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
