import groq
import streamlit as st

from shopping_agent import Session, confirm_order, describe_image, respond

st.set_page_config(page_title="AI Shopping Assistant", page_icon="🛒")
st.title("🛒 AI Shopping Assistant")
st.caption("Give me a goal and a budget. I'll search, compare reviews and build your cart. You approve the order.")

state = st.session_state
state.setdefault("messages", [])
state.setdefault("shop", Session())
shop = state.shop

def show(message):
    with st.chat_message(message["role"]):
        if message.get("steps"):
            with st.expander("What I did"):
                for step in message["steps"]:
                    st.write("• " + step)
        st.markdown(message["content"].replace("$", r"\$"))

def friendly_error(error):
    if isinstance(error, groq.RateLimitError):
        wait = error.response.headers.get("retry-after", "60")
        return f"The free API limit was reached. Please try again in about {wait} seconds."
    return "I couldn't reach the AI service. Please try again."

for message in state.messages:
    show(message)

