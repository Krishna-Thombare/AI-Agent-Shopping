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

prompt = st.chat_input("e.g. Organic breakfast for a week under $40")

with st.sidebar:
    st.header("Shop by image")
    uploaded = st.file_uploader("Product photo", type=["jpg", "jpeg", "png", "webp"])
    if uploaded:
        st.image(uploaded)
        if st.button("Find similar products"):
            try:
                with st.spinner("Looking at the photo…"):
                    words = describe_image(uploaded.getvalue(), uploaded.type)
                if words:
                    prompt = f"Find products like this: {words}"
                else:
                    st.warning("That doesn't look like a grocery product.")
            except groq.APIError as error:
                st.error(friendly_error(error))
