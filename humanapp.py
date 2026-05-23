import streamlit as st
from langgraph.prebuilt import ToolNode
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.graph.message import add_messages
from langchain_community.tools import DuckDuckGoSearchResults
from langchain_core.tools import tool
from langgraph.types import Command, interrupt
from typing import TypedDict, Annotated
import dotenv
import time

dotenv.load_dotenv()

st.set_page_config(
    page_title="TradeBot",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@300;400;500&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

html, body, .stApp {
    background: #0a0a0f;
    font-family: 'IBM Plex Sans', sans-serif;
    color: #e2e2e2;
}

.stApp { background: #0a0a0f; }

/* Hide streamlit UI chrome */
#MainMenu, footer, header, .stDeployButton { display: none !important; }
.block-container { padding: 0 !important; max-width: 100% !important; }

/* ─── Layout ─── */
.app-shell {
    display: flex;
    flex-direction: column;
    height: 100vh;
    max-width: 860px;
    margin: 0 auto;
    padding: 0 20px;
}

/* ─── Header ─── */
.top-bar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 18px 0 14px;
    border-bottom: 1px solid #1e1e2e;
}
.logo {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 15px;
    font-weight: 600;
    color: #00ff9d;
    letter-spacing: 0.08em;
}
.logo span { color: #4a4a6a; }
.user-pill {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #4a4a6a;
    background: #12121e;
    border: 1px solid #1e1e2e;
    padding: 4px 10px;
    border-radius: 20px;
}
.user-pill b { color: #7c7caa; }

/* ─── Chat area ─── */
.chat-scroll {
    flex: 1;
    overflow-y: auto;
    padding: 24px 0 12px;
    display: flex;
    flex-direction: column;
    gap: 16px;
}
.chat-scroll::-webkit-scrollbar { width: 3px; }
.chat-scroll::-webkit-scrollbar-track { background: transparent; }
.chat-scroll::-webkit-scrollbar-thumb { background: #1e1e2e; border-radius: 2px; }

/* ─── Message bubbles ─── */
.msg-row { display: flex; gap: 10px; align-items: flex-start; }
.msg-row.user { flex-direction: row-reverse; }

.avatar {
    width: 28px; height: 28px;
    border-radius: 6px;
    display: flex; align-items: center; justify-content: center;
    font-size: 12px; font-weight: 600; flex-shrink: 0;
    font-family: 'IBM Plex Mono', monospace;
}
.avatar.ai { background: #0d2e1e; color: #00ff9d; border: 1px solid #00ff9d33; }
.avatar.user { background: #1a1a2e; color: #7c7cff; border: 1px solid #7c7cff33; }

.bubble {
    max-width: 72%;
    padding: 10px 14px;
    border-radius: 12px;
    font-size: 14px;
    line-height: 1.6;
}
.bubble.ai {
    background: #12121e;
    border: 1px solid #1e1e2e;
    color: #c8c8d8;
    border-top-left-radius: 3px;
}
.bubble.user {
    background: #0d1a3a;
    border: 1px solid #1e2e5a;
    color: #a0b4e8;
    border-top-right-radius: 3px;
}

/* ─── Tool call indicator ─── */
.tool-badge {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    background: #1a0d2e;
    border: 1px solid #7c3aed44;
    color: #a78bfa;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    padding: 5px 10px;
    border-radius: 20px;
    margin-bottom: 6px;
}
.tool-badge.purchase {
    background: #1a1a0d;
    border-color: #eab30844;
    color: #fbbf24;
}
.tool-badge.search {
    background: #0d1a1a;
    border-color: #06b6d444;
    color: #22d3ee;
}
.spinner {
    width: 10px; height: 10px;
    border: 1.5px solid currentColor;
    border-top-color: transparent;
    border-radius: 50%;
    display: inline-block;
    animation: spin 0.7s linear infinite;
}
@keyframes spin { to { transform: rotate(360deg); } }

/* ─── Approval card ─── */
.approval-card {
    background: #12100a;
    border: 1px solid #eab30855;
    border-left: 3px solid #f59e0b;
    border-radius: 10px;
    padding: 14px 16px;
    margin: 8px 0;
}
.approval-title {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #f59e0b;
    letter-spacing: 0.1em;
    margin-bottom: 8px;
    text-transform: uppercase;
}
.approval-detail {
    font-size: 13px;
    color: #c8b580;
    margin-bottom: 12px;
}
.approval-detail b { color: #fbbf24; }
.btn-row { display: flex; gap: 8px; }
.btn-approve {
    background: #064e3b; color: #34d399;
    border: 1px solid #34d39944; border-radius: 6px;
    padding: 6px 16px; font-size: 13px; cursor: pointer;
    font-family: 'IBM Plex Mono', monospace;
    transition: all 0.15s;
}
.btn-approve:hover { background: #065f46; border-color: #34d399; }
.btn-reject {
    background: #450a0a; color: #f87171;
    border: 1px solid #f8717144; border-radius: 6px;
    padding: 6px 16px; font-size: 13px; cursor: pointer;
    font-family: 'IBM Plex Mono', monospace;
    transition: all 0.15s;
}
.btn-reject:hover { background: #5c1010; border-color: #f87171; }

/* ─── System messages ─── */
.sys-msg {
    text-align: center;
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #2e2e4e;
    padding: 4px 0;
}

/* ─── Input bar ─── */
.input-bar {
    padding: 14px 0 20px;
    border-top: 1px solid #1e1e2e;
}

/* Override streamlit inputs */
.stTextInput > div > div > input {
    background: #12121e !important;
    border: 1px solid #1e1e2e !important;
    border-radius: 10px !important;
    color: #e2e2e2 !important;
    font-family: 'IBM Plex Sans', sans-serif !important;
    font-size: 14px !important;
    padding: 12px 16px !important;
    caret-color: #00ff9d;
}
.stTextInput > div > div > input:focus {
    border-color: #00ff9d44 !important;
    box-shadow: 0 0 0 2px #00ff9d11 !important;
}
.stTextInput > div > div > input::placeholder { color: #2e2e4e !important; }

.stButton > button {
    background: #00ff9d11 !important;
    border: 1px solid #00ff9d33 !important;
    color: #00ff9d !important;
    font-family: 'IBM Plex Mono', monospace !important;
    font-size: 12px !important;
    border-radius: 8px !important;
    padding: 10px 20px !important;
    transition: all 0.15s !important;
    width: 100%;
}
.stButton > button:hover {
    background: #00ff9d22 !important;
    border-color: #00ff9d66 !important;
}

/* Login screen */
.login-wrap {
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    height: 100vh; gap: 20px;
}
.login-logo {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 32px; font-weight: 600;
    color: #00ff9d; letter-spacing: 0.1em;
}
.login-sub {
    font-size: 13px; color: #4a4a6a;
    font-family: 'IBM Plex Mono', monospace;
    margin-top: -12px;
}
.login-box {
    background: #12121e;
    border: 1px solid #1e1e2e;
    border-radius: 14px;
    padding: 28px 32px;
    width: 340px;
    display: flex; flex-direction: column; gap: 14px;
}
</style>
""", unsafe_allow_html=True)


# ─── LangGraph setup ───────────────────────────────────────────────

class chatSate(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]

@tool
def Purchase_stock(quantity: int, symbole: str) -> dict:
    """Simulates a stock purchase with human-in-the-loop approval."""
    decision = interrupt({
        "type": "Approval",
        "messages": f"Give approval to purchase {symbole}'s share --> {quantity} [y/n]",
        "symbol": symbole,
        "quantity": quantity
    })
    if decision.lower() in ['yes', 'y']:
        return {'messages': f"{symbole}'s {quantity} stock is Purchased ✅"}
    else:
        return {'messages': f"{symbole}'s {quantity} stock is Not Purchased ❌"}

search_tool = DuckDuckGoSearchResults()
tool_list = [Purchase_stock, search_tool]

llm = ChatOpenAI()
llm_with_tool = llm.bind_tools(tool_list)
tool_node = ToolNode(tool_list)

def chatNode(state: chatSate):
    result = llm_with_tool.invoke(state['messages'])
    return {'messages': [result]}

def should_continue(state: chatSate):
    last = state['messages'][-1]
    if hasattr(last, 'tool_calls') and last.tool_calls:
        return "tools"
    return END

@st.cache_resource
def build_graph():
    builder = StateGraph(chatSate)
    builder.add_node('chat_node', chatNode)
    builder.add_node('tools', tool_node)
    builder.add_edge(START, 'chat_node')
    builder.add_conditional_edges('chat_node', should_continue)
    builder.add_edge('tools', 'chat_node')
    return builder.compile(checkpointer=InMemorySaver())

wf = build_graph()


# ─── Session state ─────────────────────────────────────────────────

if 'logged_in' not in st.session_state:
    st.session_state.logged_in = False
if 'username' not in st.session_state:
    st.session_state.username = ""
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'pending_approval' not in st.session_state:
    st.session_state.pending_approval = None
if 'tool_running' not in st.session_state:
    st.session_state.tool_running = False


# ─── Login screen ──────────────────────────────────────────────────

if not st.session_state.logged_in:
    st.markdown("""
    <div class='login-wrap'>
        <div class='login-logo'>TRADEBOT</div>
        <div class='login-sub'>// AI-powered stock assistant</div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([1, 1.2, 1])
    with col2:
        username = st.text_input("", placeholder="Enter username to start...", label_visibility="collapsed")
        if st.button("LAUNCH →") and username.strip():
            st.session_state.username = username.strip()
            st.session_state.logged_in = True
            st.session_state.chat_history = []
            st.rerun()
    st.stop()


# ─── Main chat UI ──────────────────────────────────────────────────

username = st.session_state.username
config = {"configurable": {"thread_id": username}}

st.markdown(f"""
<div class='top-bar'>
    <div class='logo'>TRADE<span>BOT</span></div>
    <div class='user-pill'>session: <b>{username}</b></div>
</div>
""", unsafe_allow_html=True)

# ─── Chat history render ───────────────────────────────────────────

chat_container = st.container()

with chat_container:
    if not st.session_state.chat_history:
        st.markdown("<div class='sys-msg'>── session started ──</div>", unsafe_allow_html=True)

    for msg in st.session_state.chat_history:
        role = msg['role']
        content = msg['content']
        tool_calls = msg.get('tool_calls', [])
        is_approval = msg.get('is_approval', False)
        approved = msg.get('approved', None)

        if role == 'user':
            st.markdown(f"""
            <div class='msg-row user'>
                <div class='avatar user'>U</div>
                <div class='bubble user'>{content}</div>
            </div>
            """, unsafe_allow_html=True)

        elif role == 'ai':
            tool_badges = ""
            for tc in tool_calls:
                if tc['name'] == 'Purchase_stock':
                    tool_badges += f"<div class='tool-badge purchase'><span class='spinner'></span> calling purchase_stock({tc['args'].get('symbole','?')}, qty={tc['args'].get('quantity','?')})</div>"
                elif 'search' in tc['name'].lower():
                    tool_badges += f"<div class='tool-badge search'><span class='spinner'></span> calling web_search</div>"

            bubble_content = tool_badges
            if content:
                bubble_content += content

            if bubble_content:
                st.markdown(f"""
                <div class='msg-row'>
                    <div class='avatar ai'>AI</div>
                    <div class='bubble ai'>{bubble_content}</div>
                </div>
                """, unsafe_allow_html=True)

        elif role == 'tool_result':
            st.markdown(f"""
            <div class='msg-row'>
                <div class='avatar ai'>⚙</div>
                <div class='bubble ai'>{content}</div>
            </div>
            """, unsafe_allow_html=True)

        elif role == 'approval_done':
            color = "#34d399" if approved else "#f87171"
            label = "APPROVED ✓" if approved else "REJECTED ✗"
            st.markdown(f"""
            <div class='sys-msg' style='color:{color}'>{label} — {content}</div>
            """, unsafe_allow_html=True)

    # ─── Pending approval card ─────────────────────────────────────
    if st.session_state.pending_approval:
        pa = st.session_state.pending_approval
        st.markdown(f"""
        <div class='approval-card'>
            <div class='approval-title'>⚠ Human Approval Required</div>
            <div class='approval-detail'>
                Purchase <b>{pa['quantity']} shares</b> of <b>{pa['symbol']}</b>
            </div>
        </div>
        """, unsafe_allow_html=True)

        col_y, col_n, col_sp = st.columns([1, 1, 2])
        with col_y:
            if st.button("✓ Approve", key="approve_btn"):
                st.session_state.chat_history.append({
                    'role': 'approval_done',
                    'content': f"Purchase {pa['quantity']} shares of {pa['symbol']}",
                    'approved': True
                })
                st.session_state.pending_approval = None
                with st.spinner("Executing trade..."):
                    result = wf.invoke(Command(resume="y"), config=config)
                final_msg = result['messages'][-1].content
                st.session_state.chat_history.append({
                    'role': 'tool_result',
                    'content': final_msg
                })
                st.rerun()

        with col_n:
            if st.button("✗ Reject", key="reject_btn"):
                st.session_state.chat_history.append({
                    'role': 'approval_done',
                    'content': f"Purchase {pa['quantity']} shares of {pa['symbol']}",
                    'approved': False
                })
                st.session_state.pending_approval = None
                with st.spinner("Cancelling..."):
                    result = wf.invoke(Command(resume="n"), config=config)
                final_msg = result['messages'][-1].content
                st.session_state.chat_history.append({
                    'role': 'tool_result',
                    'content': final_msg
                })
                st.rerun()


# ─── Input bar ────────────────────────────────────────────────────

st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)

if not st.session_state.pending_approval:
    col_input, col_btn = st.columns([5, 1])
    with col_input:
        user_input = st.text_input(
            "", placeholder="Ask anything or say 'buy 10 shares of AAPL'...",
            label_visibility="collapsed", key="user_input"
        )
    with col_btn:
        send = st.button("SEND →", key="send_btn")

    if send and user_input.strip():
        st.session_state.chat_history.append({
            'role': 'user',
            'content': user_input
        })

        initial_state = {'messages': [HumanMessage(content=user_input)]}

        with st.spinner("Thinking..."):
            result = wf.invoke(initial_state, config=config)

        last_msg = result['messages'][-1]

        # Check tool calls on AI message
        ai_msgs = [m for m in result['messages'] if isinstance(m, AIMessage)]
        tool_calls_info = []
        if ai_msgs:
            last_ai = ai_msgs[-1]
            if hasattr(last_ai, 'tool_calls') and last_ai.tool_calls:
                tool_calls_info = last_ai.tool_calls

        # Check interrupt
        if '__interrupt__' in result:
            interrupt_val = result['__interrupt__'][0].value
            st.session_state.chat_history.append({
                'role': 'ai',
                'content': '',
                'tool_calls': tool_calls_info
            })
            st.session_state.pending_approval = {
                'symbol': interrupt_val.get('symbol', '?'),
                'quantity': interrupt_val.get('quantity', '?')
            }
        else:
            st.session_state.chat_history.append({
                'role': 'ai',
                'content': last_msg.content,
                'tool_calls': tool_calls_info
            })

        st.rerun()
else:
    st.markdown("<div style='color:#4a4a6a; font-size:13px; font-family:IBM Plex Mono; padding:10px 0'>⏸ Waiting for approval before accepting new messages...</div>", unsafe_allow_html=True)