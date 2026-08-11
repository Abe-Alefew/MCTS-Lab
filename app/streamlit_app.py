"""Interactive Streamlit front end for MCTS Lab.

Run from the repository root after installing the package:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from mcts_lab.core.search import MCTS, SearchConfig
from mcts_lab.environments.clinic_scheduling import ClinicEnvironment
from mcts_lab.environments.tictactoe import EMPTY, TicTacToeEnvironment

ROOT = Path(__file__).resolve().parents[1]

st.set_page_config(page_title="MCTS Lab", page_icon="🌳", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1250px;}
      div[data-testid="stMetric"] {background: #101827; border: 1px solid #24466d; padding: 1rem; border-radius: 12px;}
      .math-note {background:#0f1b2d; border-left:4px solid #28c7fa; padding:1rem; border-radius:8px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🌳 MCTS Lab")
st.caption("Pure Monte Carlo Tree Search — no neural networks, no symmetry cache, no transposition table")


def make_ttt_engine(simulations: int, exploration: float, seed: int, trace_count: int = 0) -> tuple[TicTacToeEnvironment, MCTS]:
    environment = TicTacToeEnvironment()
    engine = MCTS(
        environment,
        SearchConfig(
            simulations=simulations,
            exploration_constant=exploration,
            tree_reuse=True,
            random_seed=seed,
            trace_simulations=trace_count,
        ),
    )
    return environment, engine


def reset_game(simulations: int, exploration: float, seed: int) -> None:
    environment, engine = make_ttt_engine(simulations, exploration, seed, 1)
    state = environment.initial_state()
    engine.set_root(state)
    st.session_state.ttt_environment = environment
    st.session_state.ttt_engine = engine
    st.session_state.ttt_state = state
    st.session_state.ttt_last_result = None
    st.session_state.ttt_last_stats = []


tab_play, tab_tree, tab_uct, tab_clinic, tab_notes = st.tabs(
    ["🎮 Tic-Tac-Toe", "🌲 Tree inspector", "⚖️ UCT lab", "🏥 Clinic scheduler", "📘 Concepts"]
)

with st.sidebar:
    st.header("Search controls")
    simulations = st.slider("Simulations per decision", 10, 5_000, 1_000, 10)
    exploration = st.slider("Exploration constant c", 0.0, 3.0, 2**0.5, 0.05)
    seed = st.number_input("Random seed", value=42, step=1)
    st.divider()
    st.markdown("**Enabled engineering choices**")
    st.success("✓ Legal-action masking")
    st.success("✓ Tree reuse")
    st.info("Symmetry and transpositions intentionally omitted")


with tab_play:
    if "ttt_state" not in st.session_state:
        reset_game(simulations, exploration, int(seed))

    top_left, top_right = st.columns([1, 1.1])
    with top_left:
        st.subheader("Board")
        environment: TicTacToeEnvironment = st.session_state.ttt_environment
        state = st.session_state.ttt_state
        for row in range(3):
            columns = st.columns(3)
            for col in range(3):
                index = row * 3 + col
                cell = state.board[index]
                label = cell if cell != EMPTY else str(index + 1)
                disabled = cell != EMPTY or environment.is_terminal(state)
                if columns[col].button(label, key=f"cell-{index}", disabled=disabled, use_container_width=True):
                    next_state = environment.next_state(state, index)
                    st.session_state.ttt_engine.advance_root(index, next_state)
                    st.session_state.ttt_state = next_state
                    st.session_state.ttt_last_result = None
                    st.rerun()

        controls = st.columns(2)
        if controls[0].button("✨ Let MCTS move", disabled=environment.is_terminal(state), use_container_width=True):
            result = st.session_state.ttt_engine.search(state)
            # Capture statistics before root promotion. After the real move, the
            # engine correctly points at the reused child rather than this root.
            st.session_state.ttt_last_stats = st.session_state.ttt_engine.root_statistics()
            next_state = environment.next_state(state, result.action)
            st.session_state.ttt_last_result = result
            st.session_state.ttt_engine.advance_root(result.action, next_state)
            st.session_state.ttt_state = next_state
            st.rerun()
        if controls[1].button("↻ New game", use_container_width=True):
            reset_game(simulations, exploration, int(seed))
            st.rerun()

        if environment.is_terminal(state):
            winner = environment.winner(state)
            st.success(f"Winner: {winner}" if winner else "Draw")
        else:
            st.info(f"{state.turn} to move. Click a cell or let MCTS choose.")

    with top_right:
        st.subheader("Latest decision")
        result = st.session_state.ttt_last_result
        if result is None:
            st.write("Ask MCTS to move to populate decision metrics.")
        else:
            metrics = st.columns(3)
            metrics[0].metric("Simulations", f"{result.simulations:,}")
            metrics[1].metric("Root value", f"{result.root_value:+.3f}")
            metrics[2].metric("Search time", f"{result.elapsed_seconds:.3f}s")
            st.dataframe(pd.DataFrame(st.session_state.ttt_last_stats), use_container_width=True)


with tab_tree:
    st.subheader("Inspect a search without playing it")
    board_text = st.text_input("Position", value="X.O/.../...", help="Use X, O and . with optional / separators")
    trace_count = st.slider("Detailed simulations to retain", 1, 25, 5)
    if st.button("Build and inspect tree", type="primary"):
        try:
            environment, inspector = make_ttt_engine(simulations, exploration, int(seed), trace_count)
            board = environment.parse_state(board_text)
            result = inspector.search(board)
            st.session_state.inspector = inspector
            st.session_state.inspector_result = result
            st.session_state.inspector_error = None
        except ValueError as exc:
            st.session_state.inspector_error = str(exc)

    if st.session_state.get("inspector_error"):
        st.error(st.session_state.inspector_error)
    inspector_result = st.session_state.get("inspector_result")
    inspector = st.session_state.get("inspector")
    if inspector_result is not None and inspector is not None:
        st.success(f"Selected {inspector.environment.action_label(inspector_result.action)}")
        st.dataframe(pd.DataFrame(inspector.root_statistics()), use_container_width=True, hide_index=True)
        if inspector_result.traces:
            trace_index = st.selectbox("Simulation trace", range(1, len(inspector_result.traces) + 1))
            trace = inspector_result.traces[trace_index - 1]
            left, right = st.columns(2)
            left.markdown("**Selection path**")
            left.code("\n→ ".join(trace.selected_path), language=None)
            left.markdown(f"**Expanded:** {trace.expanded_action or 'terminal leaf'}")
            right.markdown("**Random rollout**")
            right.code(" → ".join(trace.rollout_actions) or "terminal/cutoff", language=None)
            right.markdown(f"**Leaf value:** `{trace.leaf_value:+.3f}`")
            st.markdown("**Backup updates (leaf to root)**")
            st.dataframe(pd.DataFrame([asdict(update) for update in trace.updates]), use_container_width=True)


with tab_uct:
    st.subheader("UCT score explorer")
    st.latex(r"UCT(s,a)=Q(s,a)+c\sqrt{\frac{\ln N(s)}{N(s,a)}}")
    q = st.slider("Empirical mean Q(s,a)", -1.0, 1.0, 0.25, 0.01)
    parent_n = st.slider("Parent visits N(s)", 2, 10_000, 100)
    child_n = st.slider("Child visits N(s,a)", 1, parent_n, min(10, parent_n))
    import math

    bonus = exploration * math.sqrt(math.log(parent_n) / child_n)
    cols = st.columns(3)
    cols[0].metric("Exploitation Q", f"{q:+.3f}")
    cols[1].metric("Exploration bonus", f"{bonus:.3f}")
    cols[2].metric("UCT total", f"{q + bonus:.3f}")
    st.markdown(
        '<div class="math-note"><b>Intuition:</b> Q rewards evidence of quality. The square-root term rewards uncertainty. '
        "More child visits shrink uncertainty; more parent visits slowly revive neglected alternatives.</div>",
        unsafe_allow_html=True,
    )


with tab_clinic:
    st.subheader("Synthetic clinic operations scheduler")
    st.warning("Teaching simulator only: no real patient data and no medical recommendations.")
    config_path = st.text_input("Configuration", str(ROOT / "configs" / "clinic.yaml"))
    clinic_method = st.radio("Planning method", ["mcts", "greedy", "random"], horizontal=True)
    if st.button("Create schedule", type="primary"):
        try:
            environment = ClinicEnvironment.from_yaml(config_path)
            state = environment.initial_state()
            engine = MCTS(
                environment,
                SearchConfig(
                    simulations=simulations,
                    exploration_constant=exploration,
                    tree_reuse=True,
                    random_seed=int(seed),
                ),
            )
            engine.set_root(state)
            import random

            rng = random.Random(int(seed))
            while not environment.is_terminal(state):
                if clinic_method == "mcts":
                    action = engine.search(state).action
                elif clinic_method == "greedy":
                    action = environment.greedy_action(state)
                else:
                    action = rng.choice(list(environment.legal_actions(state)))
                next_state = environment.next_state(state, action)
                engine.advance_root(action, next_state)
                state = next_state
            st.session_state.clinic_rows = environment.schedule_rows(state)
            st.session_state.clinic_metrics = environment.reward_metrics(state)
            st.session_state.clinic_error = None
        except (OSError, ValueError, KeyError, TypeError) as exc:
            st.session_state.clinic_error = str(exc)

    if st.session_state.get("clinic_error"):
        st.error(st.session_state.clinic_error)
    if st.session_state.get("clinic_rows"):
        st.dataframe(pd.DataFrame(st.session_state.clinic_rows), use_container_width=True, hide_index=True)
        metrics = st.session_state.clinic_metrics
        cols = st.columns(4)
        cols[0].metric("Scheduled", f"{metrics['scheduled']:.0f}")
        cols[1].metric("Deferred", f"{metrics['deferred']:.0f}")
        cols[2].metric("Raw score", f"{metrics['raw_score']:.3f}")
        cols[3].metric("Normalized reward", f"{metrics['normalized_reward']:+.3f}")
        st.dataframe(pd.DataFrame([metrics]), use_container_width=True, hide_index=True)


with tab_notes:
    st.subheader("The four phases implemented here")
    st.markdown(
        """
        1. **Selection** follows the largest UCT score through fully expanded nodes.
        2. **Expansion** adds exactly one untried legal action.
        3. **Rollout** samples legal actions uniformly until a terminal state.
        4. **Backup** updates visits and values from leaf to root.

        Each node stores `Q = W / N` from the perspective of the player to move at that node.
        For Tic-Tac-Toe, the sign flips at every parent step because the game is zero-sum.
        Clinic scheduling is single-agent, so its backed-up value never changes sign.

        **Tree reuse:** after a real decision, the matching child is promoted to root. Its visits,
        values, and descendants are preserved. If the observed child was never expanded, the engine
        safely creates a new tree.
        """
    )
