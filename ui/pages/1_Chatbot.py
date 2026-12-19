import streamlit as st

from common import api_post, disclaimer_box, lang, setup_page, t

setup_page("chat_title", "💬")
L = lang()
st.caption(t("chat_intro"))

EXAMPLES = {
    "fr": ["Quels sont les symptômes du paludisme ?", "Les antibiotiques marchent-ils contre la grippe ?",
           "Que faire en cas de déshydratation ?"],
    "en": ["What are the symptoms of dengue?", "When should I call emergency services?", "How to manage a fever?"],
    "ar": ["ما هي أعراض السكري؟", "كيف أعالج الجفاف؟", "متى يجب الاتصال بالطوارئ؟"],
}

if "chat" not in st.session_state:
    st.session_state.chat = []

c1, c2 = st.columns([4, 1])
with c1:
    ex_cols = st.columns(3)
    for col, q in zip(ex_cols, EXAMPLES[L]):
        if col.button(q, width="stretch"):
            st.session_state.pending = q
with c2:
    if st.button(t("clear"), width="stretch"):
        st.session_state.chat = []
        st.rerun()


def show_answer(msg):
    if msg.get("emergency"):
        st.error(msg["content"].split("\n\n")[0], icon="🚨")
        body = "\n\n".join(msg["content"].split("\n\n")[1:])
    else:
        body = msg["content"]
    st.markdown(body)
    if msg.get("sources"):
        with st.expander(f"{t('sources')} ({len(msg['sources'])}) · {t('mode_' + msg['mode'])}"):
            for s in msg["sources"]:
                link = f" — [{s['url']}]({s['url']})" if s.get("url") else ""
                st.markdown(f"**[{s['n']}] {s['title']}**  \n{s.get('origin') or s['source']}{link}")
                st.caption(s["excerpt"])


for m in st.session_state.chat:
    with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🩺"):
        show_answer(m) if m["role"] == "assistant" else st.markdown(m["content"])

question = st.chat_input(t("chat_placeholder")) or st.session_state.pop("pending", None)
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat[-6:]]
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(question)
    with st.chat_message("assistant", avatar="🩺"):
        with st.spinner("..."):
            res = api_post("/chat", {"question": question, "lang": L, "history": history})
        if res:
            msg = {"role": "assistant", "content": res["answer"], "sources": res["sources"], "mode": res["mode"],
                   "emergency": res["emergency"]}
            show_answer(msg)
            st.session_state.chat.append(msg)
            st.session_state.disclaimer = res["disclaimer"]

disclaimer_box(st.session_state.get("disclaimer", {
    "fr": "MedAssist-AI ne remplace pas un médecin.", "en": "MedAssist-AI does not replace a doctor.",
    "ar": "MedAssist-AI لا يغني عن الطبيب."}[L]))
