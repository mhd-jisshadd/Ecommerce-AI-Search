import json
import subprocess
import sys

import streamlit as st


# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="ERP AI Database Search",
    page_icon="🤖",
    layout="wide"
)


# =====================================================
# CSS
# =====================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #888888;
        margin-bottom: 25px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# =====================================================
# HEADER
# =====================================================

st.markdown(
    '<div class="main-title">🤖 ERP AI Database Search</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Ask a natural-language question about your ERP database.'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# SEARCH INPUT
# =====================================================

st.subheader("🔍 Ask your question")

question = st.text_input(
    "Question",
    placeholder="Where can I find customer city?",
    label_visibility="collapsed"
)


# =====================================================
# SEARCH BUTTON
# =====================================================

search_clicked = st.button(
    "🔎 Search",
    type="primary",
    use_container_width=True
)


# =====================================================
# SEARCH
# =====================================================

if search_clicked:

    # -------------------------------------------------
    # EMPTY QUESTION
    # -------------------------------------------------

    if not question.strip():

        st.warning(
            "⚠️ Please enter a question."
        )

        st.stop()


    # -------------------------------------------------
    # SEARCH ENGINE
    # -------------------------------------------------

    with st.spinner(
        "🔍 Searching ERP database..."
    ):

        try:

            process = subprocess.run(
                [
                    sys.executable,
                    "search_runner.py",
                    question
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace"
            )

        except Exception as e:

            st.error(
                "❌ Could not start AI search engine."
            )

            st.exception(e)

            st.stop()


    # -------------------------------------------------
    # SEARCH ERROR
    # -------------------------------------------------

    if process.returncode != 0:

        st.error(
            "❌ AI search failed."
        )

        st.code(
            process.stderr
        )

        st.stop()


    # -------------------------------------------------
    # READ OUTPUT
    # -------------------------------------------------

    output = process.stdout

    try:

        start_marker = "RESULT_JSON_START"
        end_marker = "RESULT_JSON_END"

        json_text = output.split(
            start_marker,
            1
        )[1].split(
            end_marker,
            1
        )[0].strip()

        data = json.loads(
            json_text
        )

    except Exception as e:

        st.error(
            "❌ Could not read AI search result."
        )

        st.code(output)

        st.exception(e)

        st.stop()


    # -------------------------------------------------
    # RESULTS
    # -------------------------------------------------

    results = data.get(
        "results",
        []
    )

    values = data.get(
        "values",
        []
    )


    # -------------------------------------------------
    # NO RESULT
    # -------------------------------------------------

    if not results:

        st.error(
            "❌ No matching database field found."
        )

        st.stop()


    # =================================================
    # BEST RESULT
    # =================================================

    result = results[0]

    table_name = result["table"]

    column_name = result["column"]

    data_type = result["data_type"]

    path = result["path"]

    semantic_score = float(
        result["semantic_score"]
    )

    keyword_score = float(
        result["keyword_score"]
    )

    final_score = float(
        result["score"]
    )


    # =================================================
    # SUCCESS
    # =================================================

    st.success(
        "✅ Matching database field found!"
    )


    # =================================================
    # DATABASE LOCATION
    # =================================================

    st.subheader(
        "📌 Database Location"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Table",
            table_name
        )

    with col2:

        st.metric(
            "Column",
            column_name
        )

    with col3:

        st.metric(
            "Type",
            data_type
        )


    # =================================================
    # SEARCH SCORES
    # =================================================

    st.subheader(
        "📊 Search Scores"
    )

    score1, score2, score3 = st.columns(3)

    with score1:

        st.metric(
            "AI Score",
            f"{semantic_score:.4f}"
        )

    with score2:

        st.metric(
            "Keyword Score",
            f"{keyword_score:.4f}"
        )

    with score3:

        st.metric(
            "Final Score",
            f"{final_score:.4f}"
        )


    # =================================================
    # DATABASE PATH
    # =================================================

    st.subheader(
        "🛣️ Full Database Path"
    )

    st.code(
        path,
        language="text"
    )


    # =================================================
    # ACTUAL VALUES
    # =================================================

    st.subheader(
        "📋 Actual Values"
    )

    if values:

        value_columns = st.columns(4)

        for i, value in enumerate(values):

            with value_columns[i % 4]:

                st.write(
                    f"• {value}"
                )

    else:

        st.info(
            "No values found."
        )


    # =================================================
    # OTHER MATCHING FIELDS
    # =================================================

    if len(results) > 1:

        st.divider()

        st.subheader(
            "🔎 Other Matching Fields"
        )

        for i, item in enumerate(
            results[1:],
            start=2
        ):

            score = float(
                item["score"]
            )

            with st.expander(
                f"{i}. "
                f"{item['table']} → "
                f"{item['column']} "
                f"(Score: {score:.4f})"
            ):

                st.write(
                    f"**Table:** "
                    f"{item['table']}"
                )

                st.write(
                    f"**Column:** "
                    f"{item['column']}"
                )

                st.write(
                    f"**Type:** "
                    f"{item['data_type']}"
                )

                st.write(
                    f"**Path:** "
                    f"{item['path']}"
                )

                st.write(
                    f"**AI Score:** "
                    f"{float(item['semantic_score']):.4f}"
                )

                st.write(
                    f"**Keyword Score:** "
                    f"{float(item['keyword_score']):.4f}"
                )

                st.write(
                    f"**Final Score:** "
                    f"{score:.4f}"
                )


# =====================================================
# FOOTER
# =====================================================

st.divider()

st.caption(
    "Powered by Sentence Transformers • FAISS • Hybrid Search"
)