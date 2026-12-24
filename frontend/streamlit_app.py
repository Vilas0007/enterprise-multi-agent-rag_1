
"""Main Streamlit application for the Enterprise RAG Platform."""

import streamlit as st

from frontend.config import (
    get_current_user,
    get_token,
    logout,
    set_authenticated,
)
from frontend.services.api_client import (
    APIError,
    get_trace,
    get_traces,
    login,
    register,
    send_chat,
    upload_document,
)


# ---------------------------------------------------------
# 1. APPLICATION CONFIGURATION
# ---------------------------------------------------------

st.set_page_config(
    page_title="Enterprise Multi-Agent RAG",
    page_icon="📚",
    layout="wide",
)

st.title("Enterprise Multi-Agent RAG Assistant")

st.caption(
    "Secure enterprise document assistant powered by "
    "FastAPI, LangGraph and Retrieval-Augmented Generation."
)


# ---------------------------------------------------------
# 2. AUTHENTICATION UI
# ---------------------------------------------------------

def show_authentication() -> None:
    """Display login and registration forms."""

    login_tab, register_tab = st.tabs(
        ["Login", "Create Account"]
    )

    with login_tab:
        with st.form("login_form"):
            email = st.text_input("Email", key="login_email")
            password = st.text_input(
                "Password",
                type="password",
                key="login_password",
            )
            submitted = st.form_submit_button(
                "Login",
                use_container_width=True,
            )

        if submitted:
            if not email.strip() or not password:
                st.error("Enter your email and password.")
            else:
                try:
                    result = login(email.strip(), password)
                    set_authenticated(
                        result["access_token"],
                        result["user"],
                    )
                    st.success("Login successful.")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))

    with register_tab:
        with st.form("register_form"):
            full_name = st.text_input("Full name")
            new_email = st.text_input("Email address")
            new_password = st.text_input(
                "Password (minimum 8 characters)",
                type="password",
            )
            confirm_password = st.text_input(
                "Confirm password",
                type="password",
            )
            submitted = st.form_submit_button(
                "Create Account",
                use_container_width=True,
            )

        if submitted:
            if not full_name.strip():
                st.error("Enter your full name.")
            elif not new_email.strip():
                st.error("Enter your email address.")
            elif new_password != confirm_password:
                st.error("Passwords do not match.")
            elif len(new_password) < 8:
                st.error("Password must contain at least 8 characters.")
            else:
                try:
                    result = register(
                        new_email.strip(),
                        full_name.strip(),
                        new_password,
                    )
                    set_authenticated(
                        result["access_token"],
                        result["user"],
                    )
                    st.success("Account created successfully.")
                    st.rerun()
                except APIError as exc:
                    st.error(str(exc))


# ---------------------------------------------------------
# 3. OBSERVABILITY DASHBOARD
# ---------------------------------------------------------

def show_observability_dashboard(current_user: dict) -> None:
    """Display execution traces and node-level observability."""

    st.subheader("Agent Execution Observability")

    st.write(
        "Monitor agent workflow executions, execution status, "
        "retry attempts, duration and individual node events."
    )

    # Keep dashboard data separate for each authenticated user.
    user_key = (
        f"{current_user.get('id')}:"
        f"{current_user.get('tenant_id')}:"
        f"{current_user.get('email')}"
    )

    if st.session_state.get("observability_user_key") != user_key:
        for key in (
            "observability_trace_list",
            "observability_trace_offset",
            "observability_loaded_offset",
            "observability_selected_trace",
            "observability_detail",
            "observability_loaded_detail_id",
        ):
            st.session_state.pop(key, None)

        st.session_state["observability_user_key"] = user_key

    page_size = 20

    st.session_state.setdefault(
        "observability_trace_offset",
        0,
    )

    refresh_clicked = st.button(
        "Refresh Traces",
        key="refresh_observability",
    )

    if refresh_clicked:
        st.session_state["observability_trace_list"] = None
        st.session_state["observability_detail"] = None

    current_offset = st.session_state[
        "observability_trace_offset"
    ]

    should_fetch = (
        "observability_trace_list" not in st.session_state
        or st.session_state["observability_trace_list"] is None
        or st.session_state.get("observability_loaded_offset")
        != current_offset
    )

    if should_fetch:
        try:
            with st.spinner("Loading execution traces..."):
                trace_data = get_traces(
                    limit=page_size,
                    offset=current_offset,
                )

            # TEMPORARY DEBUGGING
            # Shows the actual response returned by FastAPI.
            st.write("DEBUG - API RESPONSE:", trace_data)
            st.write(
                "DEBUG - RESPONSE TYPE:",
                type(trace_data).__name__,
            )

            st.session_state["observability_trace_list"] = trace_data

            st.session_state["observability_loaded_offset"] = (
                current_offset
            )

            st.session_state["observability_detail"] = None

        except APIError as exc:
            st.error(f"Unable to load execution traces: {exc}")
            st.info(
                "Make sure the FastAPI backend is running "
                "and your account has the chat:use permission."
            )
            return

    trace_data = st.session_state[
        "observability_trace_list"
    ]

    if not isinstance(trace_data, dict):
        st.error("The API returned an invalid trace list.")
        return

    traces = trace_data.get("items", [])
    total = trace_data.get("total", 0)

    if not isinstance(traces, list):
        st.error("The trace list has an invalid format.")
        return

    # -----------------------------------------------------
    # DASHBOARD METRICS
    # -----------------------------------------------------

    st.divider()

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    metric_col1.metric("Total Executions", total)
    metric_col2.metric("Executions on This Page", len(traces))
    metric_col3.metric(
        "Page Number",
        (current_offset // page_size) + 1,
    )

    st.caption(
        "Execution counts represent all records for the total "
        "and only the currently loaded page for the page count."
    )

    st.divider()

    # -----------------------------------------------------
    # TRACE HISTORY
    # -----------------------------------------------------

    st.markdown("### Execution History")

    if not traces:
        st.info(
            "No execution traces found. Send a question through "
            "the Chat tab to generate an execution trace."
        )
        return

    trace_options = {}

    for trace in traces:
        trace_id = trace.get("trace_id")

        if not trace_id:
            continue

        status = trace.get("execution_status", "unknown")
        agent = trace.get("selected_agent", "not selected") or "not selected"

        trace_options[trace_id] = (
            f"{status.upper()} | {agent} | {trace_id[:8]}"
        )

    if not trace_options:
        st.warning("No valid trace IDs were returned.")
        return

    available_trace_ids = list(trace_options.keys())

    selected_trace_id = st.session_state.get(
        "observability_selected_trace"
    )

    if selected_trace_id not in available_trace_ids:
        st.session_state.pop(
            "observability_selected_trace",
            None,
        )

    selected_trace_id = st.selectbox(
        "Select an execution to inspect",
        options=available_trace_ids,
        format_func=lambda trace_id: trace_options[trace_id],
        key="observability_selected_trace",
    )

    summary_rows = []

    for trace in traces:
        summary_rows.append(
            {
                "Trace ID": str(trace.get("trace_id", ""))[:8],
                "Agent": trace.get("selected_agent") or "N/A",
                "Status": trace.get("execution_status", "unknown"),
                "Retries": trace.get("retry_count", 0),
                "Duration (ms)": trace.get("duration_ms"),
                "Started At": trace.get("started_at"),
            }
        )

    st.dataframe(
        summary_rows,
        use_container_width=True,
        hide_index=True,
    )

    # -----------------------------------------------------
    # PAGINATION
    # -----------------------------------------------------

    previous_col, page_col, next_col = st.columns([1, 2, 1])

    with previous_col:
        if st.button(
            "Previous",
            disabled=current_offset == 0,
            key="previous_trace_page",
            use_container_width=True,
        ):
            st.session_state["observability_trace_offset"] = max(
                0,
                current_offset - page_size,
            )
            st.session_state["observability_trace_list"] = None
            st.rerun()

    with page_col:
        st.caption(
            f"Showing {current_offset + 1}–"
            f"{current_offset + len(traces)} of {total} traces"
        )

    with next_col:
        if st.button(
            "Next",
            disabled=current_offset + page_size >= total,
            key="next_trace_page",
            use_container_width=True,
        ):
            st.session_state["observability_trace_offset"] = (
                current_offset + page_size
            )
            st.session_state["observability_trace_list"] = None
            st.rerun()

    # -----------------------------------------------------
    # SELECTED TRACE DETAILS
    # -----------------------------------------------------

    st.divider()
    st.markdown("### Execution Details")

    detail_needs_fetch = (
        st.session_state.get("observability_detail") is None
        or st.session_state.get("observability_loaded_detail_id")
        != selected_trace_id
    )

    if detail_needs_fetch:
        try:
            with st.spinner("Loading execution details..."):
                detail = get_trace(selected_trace_id)

            st.session_state["observability_detail"] = detail
            st.session_state[
                "observability_loaded_detail_id"
            ] = selected_trace_id

        except APIError as exc:
            st.error(f"Unable to load execution details: {exc}")
            return

    detail = st.session_state["observability_detail"]

    if not isinstance(detail, dict):
        st.error("The API returned invalid execution details.")
        return

    detail_col1, detail_col2, detail_col3 = st.columns(3)

    detail_col1.metric(
        "Execution Status",
        detail.get("execution_status", "unknown").upper(),
    )
    detail_col2.metric(
        "Selected Agent",
        detail.get("selected_agent") or "N/A",
    )
    detail_col3.metric(
        "Retry Count",
        detail.get("retry_count", 0),
    )

    st.write("**Trace ID:**", detail.get("trace_id", "N/A"))

    st.write(
        "**Duration:**",
        (
            f"{detail['duration_ms']} ms"
            if detail.get("duration_ms") is not None
            else "Not available"
        ),
    )

    st.write("**Started At:**", detail.get("started_at", "N/A"))
    st.write(
        "**Completed At:**",
        detail.get("completed_at") or "Not completed",
    )

    if detail.get("error_type"):
        st.warning(
            f"Execution error type: {detail['error_type']}"
        )

    # -----------------------------------------------------
    # NODE-LEVEL EXECUTION EVENTS
    # -----------------------------------------------------

    st.divider()
    st.markdown("### Workflow Node Events")

    events = detail.get("events", [])

    if not isinstance(events, list):
        events = []

    if not events:
        st.info("No node-level events are available for this trace.")
    else:
        event_rows = []

        for event in events:
            event_rows.append(
                {
                    "Node": event.get("node_name", "N/A"),
                    "Status": event.get("event_status", "unknown"),
                    "Attempt": event.get("attempt_number", 1),
                    "Duration (ms)": event.get("duration_ms"),
                    "Started At": event.get("started_at"),
                    "Completed At": event.get("completed_at"),
                    "Error Type": event.get("error_type") or "N/A",
                }
            )

        st.dataframe(
            event_rows,
            use_container_width=True,
            hide_index=True,
        )

    st.caption(
        "This dashboard displays execution metadata and workflow "
        "events. It does not expose conversation questions or answers."
    )


# ---------------------------------------------------------
# 4. AUTHENTICATION CHECK
# ---------------------------------------------------------

user = get_current_user()
token = get_token()

if not user or not token:
    show_authentication()
    st.stop()


# ---------------------------------------------------------
# 5. SIDEBAR
# ---------------------------------------------------------

with st.sidebar:
    st.title("Account")

    st.write("**Name:**", user["full_name"])
    st.write("**Email:**", user["email"])

    roles = user.get("roles", [])

    st.write(
        "**Roles:**",
        ", ".join(roles) if roles else "No roles",
    )

    tenant_id = user.get("tenant_id", "")

    st.write(
        "**Tenant:**",
        f"{tenant_id[:8]}..." if tenant_id else "Not available",
    )

    st.divider()

    if st.button("Logout", use_container_width=True):
        logout()
        st.rerun()


# ---------------------------------------------------------
# 6. APPLICATION TABS
# ---------------------------------------------------------

chat_tab, upload_tab, observability_tab, info_tab = st.tabs(
    [
        "Chat",
        "Upload Documents",
        "Observability",
        "Project Information",
    ]
)


# ---------------------------------------------------------
# 7. CHAT INTERFACE
# ---------------------------------------------------------

with chat_tab:
    st.subheader("Ask Your Enterprise Assistant")

    chat_history = st.session_state.setdefault(
        "chat_history",
        [],
    )

    for message in chat_history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

            if message.get("sources"):
                with st.expander("View Sources"):
                    st.json(message["sources"])

    with st.form("chat_form", clear_on_submit=True):
        question = st.text_area(
            "Your question",
            placeholder=(
                "Ask a question about your uploaded "
                "company documents..."
            ),
            max_chars=8000,
        )

        submitted = st.form_submit_button(
            "Send Question",
            type="primary",
        )

    if submitted:
        if not question.strip():
            st.warning("Please enter a question.")
        else:
            st.session_state["chat_history"].append(
                {
                    "role": "user",
                    "content": question.strip(),
                }
            )

            try:
                result = send_chat(
                    question=question.strip(),
                    conversation_id=st.session_state.get(
                        "conversation_id"
                    ),
                )

                st.session_state["conversation_id"] = (
                    result.get("conversation_id")
                )

                answer = result.get(
                    "answer",
                    "The assistant returned an empty response.",
                )

                sources = result.get("sources", [])

                st.session_state["chat_history"].append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )

                st.rerun()

            except APIError as exc:
                st.error(str(exc))


# ---------------------------------------------------------
# 8. DOCUMENT UPLOAD
# ---------------------------------------------------------

with upload_tab:
    st.subheader("Upload Enterprise Documents")

    st.write(
        "Supported formats: PDF, DOCX, CSV and TXT."
    )

    uploaded_file = st.file_uploader(
        "Choose a document",
        type=["pdf", "docx", "csv", "txt"],
    )

    if uploaded_file is not None:
        st.write("**Selected file:**", uploaded_file.name)
        st.write(
            "**File size:**",
            f"{uploaded_file.size / 1024:.2f} KB",
        )

        if st.button("Upload Document", type="primary"):
            try:
                result = upload_document(
                    filename=uploaded_file.name,
                    content=uploaded_file.getvalue(),
                )

                st.success(
                    f"Document uploaded: {result['filename']}"
                )

                st.write("**Document ID:**", result["document_id"])
                st.write(
                    "**Size:**",
                    f"{result['size_bytes']} bytes",
                )
                st.write("**Chunks:**", result["chunk_count"])
                st.write("**Status:**", result["status"])

            except APIError as exc:
                st.error(str(exc))


# ---------------------------------------------------------
# 9. OBSERVABILITY DASHBOARD
# ---------------------------------------------------------

with observability_tab:
    show_observability_dashboard(user)


# ---------------------------------------------------------
# 10. PROJECT INFORMATION
# ---------------------------------------------------------

with info_tab:
    st.subheader("Enterprise RAG Platform")

    st.markdown(
        """
        ### Architecture

        1. **Frontend:** Streamlit user interface.
        2. **Backend:** FastAPI API gateway.
        3. **Security:** JWT authentication, RBAC and tenant isolation.
        4. **Document ingestion:** PDF, DOCX, CSV and TXT processing.
        5. **Embeddings:** OpenAI embedding models and Qdrant indexing.
        6. **Retrieval:** Semantic search, BM25, hybrid search,
           RRF, MMR and reranking.
        7. **Agentic workflow:** LangGraph supervisor,
           retrieval, evaluation and grounded answer generation.
        8. **Observability:** Execution traces, node-level events,
           execution status and retry tracking.

        ### Security

        - Authenticated API requests.
        - JWT-based access tokens.
        - Role-based permissions.
        - Tenant-specific document access.
        - User-specific execution trace access.

        ### Retrieval and generation

        - Retrieve relevant document chunks.
        - Evaluate retrieved context.
        - Generate answers grounded in authorized documents.
        - Return source references when available.
        """
    )

    st.info(
        "The actual availability of each feature depends "
        "on its backend implementation and successful integration."
    )
