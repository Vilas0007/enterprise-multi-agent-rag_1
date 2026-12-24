
import logging
from collections.abc import Callable
from functools import wraps

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from backend.agents.answer_generation_node import (
    create_answer_generation_node,
)
from backend.agents.corrective_query_node import (
    create_corrective_query_node,
)
from backend.agents.document_node import create_document_node
from backend.agents.reflection_node import reflection_node
from backend.agents.retrieval_evaluator_node import (
    create_retrieval_evaluator_node,
)
from backend.agents.retrieval_node import create_retrieval_node
from backend.agents.state import AgentState
from backend.agents.supervisor import supervisor_node
from backend.services.agent_trace_service import (
    finish_node_event,
    start_node_event,
)
from backend.services.answer_generation_service import (
    AnswerGenerationService,
)
from backend.services.query_rewrite_service import QueryRewriteService


logger = logging.getLogger(__name__)


def route_after_supervisor(state: AgentState) -> str:
    """Route the request according to the supervisor decision."""

    selected_agent = state.get("selected_agent")

    if selected_agent == "retrieval":
        return "retrieval"

    if selected_agent == "document":
        return "document"

    return "response"


def route_after_retrieval(state: AgentState) -> str:
    """Continue to evaluation only when retrieval succeeds."""

    if state.get("error"):
        return "response"

    return "evaluator"


def route_after_evaluator(state: AgentState) -> str:
    """Run reflection only when evaluation execution succeeds."""

    if state.get("error"):
        return "response"

    evaluation = state.get("retrieval_evaluation")

    if not isinstance(evaluation, dict):
        return "response"

    if evaluation.get("evaluation_status") != "success":
        return "response"

    return "reflection"


def route_after_reflection(state: AgentState) -> str:
    """Choose answer generation, correction, or safe fallback."""

    if state.get("error"):
        return "response"

    evaluation = state.get("retrieval_evaluation")

    if not isinstance(evaluation, dict):
        return "response"

    if evaluation.get("evaluation_status") != "success":
        return "response"

    if evaluation.get("is_sufficient") is True:
        if state.get("retrieval_results"):
            return "answer_generation"

        return "response"

    if state.get("needs_correction") is True:
        return "corrective_query"

    return "response"


def route_after_corrective_query(state: AgentState) -> str:
    """Retry retrieval only after successful query correction."""

    if state.get("error"):
        return "response"

    if state.get("correction_status") != "success":
        return "response"

    current_query = state.get("current_query")

    if not isinstance(current_query, str) or not current_query.strip():
        return "response"

    return "retrieval"


def initialize_node(state: AgentState, max_retries: int) -> dict:
    """
    Initialize workflow state.

    The max_retries value configured when building the workflow
    is authoritative and cannot be overridden by the input state.
    """

    question = state.get("question")

    return {
        "retry_count": 0,
        "max_retries": max_retries,
        "original_question": question,
        "current_query": question,
        "needs_correction": False,
        "correction_status": "stopped",
    }


def response_node(state: AgentState) -> dict:
    """Build the final response returned by the workflow."""

    selected_agent = state.get("selected_agent")

    if selected_agent == "document":
        return {
            "agent_output": state.get(
                "agent_output",
                {
                    "status": "error",
                    "message": "Document agent did not return a response.",
                    "documents": [],
                },
            )
        }

    if selected_agent == "unsupported":
        return {
            "agent_output": {
                "status": "unsupported",
                "message": (
                    "I could not identify this request. "
                    "Please ask a document-related question."
                ),
            }
        }

    if state.get("error") == "Retrieval evaluation execution failed.":
        evaluation = state.get("retrieval_evaluation", {})

        if not isinstance(evaluation, dict):
            evaluation = {}

        return {
            "agent_output": {
                "status": "insufficient_context",
                "message": (
                    "The retrieved documents could not be evaluated "
                    "successfully. Please try again later."
                ),
                "citations": [],
                "retrieval_metadata": state.get(
                    "retrieval_metadata",
                    {},
                ),
                "retrieval_evaluation": evaluation,
            }
        }

    existing_output = state.get("agent_output")

    if isinstance(existing_output, dict) and existing_output:
        final_output = existing_output.copy()

        if final_output.get("status") == "answered":
            if "answer" not in final_output and "message" in final_output:
                final_output["answer"] = final_output["message"]

            if "message" not in final_output and "answer" in final_output:
                final_output["message"] = final_output["answer"]

        return {"agent_output": final_output}

    if state.get("error"):
        return {
            "agent_output": {
                "status": "error",
                "message": "Unable to process the request at this time.",
                "citations": [],
            }
        }

    evaluation = state.get("retrieval_evaluation", {})

    if not isinstance(evaluation, dict):
        evaluation = {}

    return {
        "agent_output": {
            "status": "insufficient_context",
            "message": (
                "The retrieved documents do not contain enough "
                "verified information to answer confidently."
            ),
            "citations": [],
            "retrieval_metadata": state.get("retrieval_metadata", {}),
            "retrieval_evaluation": evaluation,
        }
    }


def _finish_trace_event_safely(
    db: Session,
    *,
    event_id: int,
    trace_id: str,
    tenant_id: str,
    success: bool,
    error: Exception | None = None,
) -> None:
    """Finish a trace event without interrupting workflow execution."""

    try:
        finish_node_event(
            db,
            event_id=event_id,
            trace_id=trace_id,
            tenant_id=tenant_id,
            success=success,
            error=error,
        )

        # Persist this event independently so later failures do not
        # erase previously recorded workflow activity.
        db.commit()

    except Exception:
        db.rollback()

        logger.warning(
            "Could not finish agent trace event.",
            exc_info=True,
        )


def _with_node_tracing(
    node_name: str,
    node_function: Callable,
    db: Session,
    trace_id: str,
    tenant_id: str,
) -> Callable:
    """
    Wrap a LangGraph node with execution tracing.

    Every invocation creates a separate event. This supports repeated
    node execution during corrective retrieval.
    """

    @wraps(node_function)
    def traced_node(state: AgentState):
        event = None

        try:
            event = start_node_event(
                db,
                trace_id=trace_id,
                tenant_id=tenant_id,
                node_name=node_name,
            )

            db.commit()

        except Exception:
            db.rollback()

            logger.warning(
                "Could not start agent trace event for node '%s'. "
                "The workflow will continue without this event.",
                node_name,
                exc_info=True,
            )

        try:
            result = node_function(state)

        except Exception as error:
            if event is not None:
                _finish_trace_event_safely(
                    db,
                    event_id=event.id,
                    trace_id=trace_id,
                    tenant_id=tenant_id,
                    success=False,
                    error=error,
                )

            # Preserve the original LangGraph exception behavior.
            raise

        if event is not None:
            _finish_trace_event_safely(
                db,
                event_id=event.id,
                trace_id=trace_id,
                tenant_id=tenant_id,
                success=True,
            )

        return result

    return traced_node


def build_agent_workflow(
    db: Session,
    pipeline,
    evaluation_service,
    top_k: int = 5,
    answer_generation_service=None,
    query_rewrite_service=None,
    max_retries: int = 1,
    trace_id: str | None = None,
    trace_tenant_id: str | None = None,
):
    """Build and compile the multi-agent LangGraph workflow."""

    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k <= 0:
        raise ValueError("top_k must be a positive integer.")

    if (
        not isinstance(max_retries, int)
        or isinstance(max_retries, bool)
        or max_retries < 0
    ):
        raise ValueError("max_retries must be a non-negative integer.")

    if answer_generation_service is None:
        answer_generation_service = AnswerGenerationService()

    if query_rewrite_service is None:
        query_rewrite_service = QueryRewriteService()

    if trace_id is not None:
        if not isinstance(trace_id, str) or not trace_id.strip():
            raise ValueError("trace_id must be a non-empty string.")

        if (
            not isinstance(trace_tenant_id, str)
            or not trace_tenant_id.strip()
        ):
            raise ValueError(
                "trace_tenant_id is required when tracing is enabled."
            )

    elif trace_tenant_id is not None:
        raise ValueError(
            "trace_id is required when trace_tenant_id is provided."
        )

    retrieval_node = create_retrieval_node(
        db=db,
        pipeline=pipeline,
        top_k=top_k,
    )

    evaluator_node = create_retrieval_evaluator_node(
        evaluation_service=evaluation_service,
    )

    answer_node = create_answer_generation_node(
        db=db,
        answer_generation_service=answer_generation_service,
    )

    corrective_query_node = create_corrective_query_node(
        query_rewrite_service=query_rewrite_service,
    )

    document_node = create_document_node(db=db)

    graph = StateGraph(AgentState)

    nodes = {
        "initialize": lambda state: initialize_node(state, max_retries),
        "supervisor": supervisor_node,
        "retrieval": retrieval_node,
        "evaluator": evaluator_node,
        "reflection": reflection_node,
        "corrective_query": corrective_query_node,
        "answer_generation": answer_node,
        "document": document_node,
        "response": response_node,
    }

    # Tracing is optional. Without a trace ID, original node functions
    # are registered directly and behavior remains unchanged.
    if trace_id is not None:
        nodes = {
            name: _with_node_tracing(
                node_name=name,
                node_function=node_function,
                db=db,
                trace_id=trace_id,
                tenant_id=trace_tenant_id,
            )
            for name, node_function in nodes.items()
        }

    for node_name, node_function in nodes.items():
        graph.add_node(node_name, node_function)

    graph.add_edge(START, "initialize")
    graph.add_edge("initialize", "supervisor")

    graph.add_conditional_edges(
        "supervisor",
        route_after_supervisor,
        {
            "retrieval": "retrieval",
            "document": "document",
            "response": "response",
        },
    )

    graph.add_conditional_edges(
        "retrieval",
        route_after_retrieval,
        {
            "evaluator": "evaluator",
            "response": "response",
        },
    )

    graph.add_conditional_edges(
        "evaluator",
        route_after_evaluator,
        {
            "reflection": "reflection",
            "response": "response",
        },
    )

    graph.add_conditional_edges(
        "reflection",
        route_after_reflection,
        {
            "answer_generation": "answer_generation",
            "corrective_query": "corrective_query",
            "response": "response",
        },
    )

    graph.add_conditional_edges(
        "corrective_query",
        route_after_corrective_query,
        {
            "retrieval": "retrieval",
            "response": "response",
        },
    )

    graph.add_edge("answer_generation", "response")
    graph.add_edge("document", "response")
    graph.add_edge("response", END)

    return graph.compile()
