"""
Step 4: play against the bot on a clickable board in your browser.

    streamlit run app.py

How Streamlit works: every click runs this whole file again from the top.
Anything we want to remember (the board, the selected square...) must be
kept in st.session_state.
"""

import time
from pathlib import Path

import chess
import streamlit as st

import chess_bot

MODEL_FILE = Path(__file__).parent / "value_net.pt"

# ︎ asks the browser to draw plain symbols, not emoji.
SYMBOLS = {
    "K": "♔", "Q": "♕", "R": "♖", "B": "♗", "N": "♘", "P": "♙",
    "k": "♚", "q": "♛", "r": "♜", "b": "♝", "n": "♞", "p": "♟",
}


def symbol(piece):
    return SYMBOLS[piece.symbol()] + "️"


# عکس واقعی مهره‌ها (ست cburnett از lichess) — به‌جای ایموجی، تا رنگشون درست باشه:
# مهره سیاه مشکی، سفید سفید؛ سرباز سیاه دیگه بنفش نمی‌شه.
_BASE = "https://raw.githubusercontent.com/lichess-org/lila/master/public/piece/cburnett"
PIECE_URLS = {letter: f"{_BASE}/w{letter}.svg" for letter in "KQRBNP"}
PIECE_URLS.update({letter.lower(): f"{_BASE}/b{letter}.svg" for letter in "KQRBNP"})


def piece_img(piece, size=24):
    """عکس SVG مهره برای لیست مهره‌های گرفته‌شده."""
    return (f'<img src="{PIECE_URLS[piece.symbol()]}" width="{size}" '
            f'height="{size}" style="vertical-align:middle">')


# ---------------------------------------------------------------------------
# The bot
# ---------------------------------------------------------------------------

@st.cache_resource  # load the network once, not on every click
def load_bot(model_changed_at):
    """Return (scoring function, name). Falls back to the v1 bot."""
    if model_changed_at is not None:
        try:
            from chess_bot_nn import make_nn_evaluate
            from value_net import load_model
            return make_nn_evaluate(load_model(MODEL_FILE)), "Neural network bot"
        except Exception as error:  # e.g. torch missing or damaged file
            st.warning(f"Could not load the network ({error}). Using v1.")
    return chess_bot.evaluate, "v1 bot (material counting)"


# ---------------------------------------------------------------------------
# Remembering the game, and reacting to clicks
# ---------------------------------------------------------------------------

def new_game():
    st.session_state.board = chess.Board()
    st.session_state.selected = None   # square of the piece you clicked
    st.session_state.promotion = None  # (from, to) while we ask which piece


def my_color():
    return chess.WHITE if st.session_state.color == "White" else chess.BLACK


def on_square_click(square):
    board = st.session_state.board
    selected = st.session_state.selected
    st.session_state.promotion = None

    # Ignore clicks when the game is over or the bot is still thinking.
    if chess_bot.game_result(board) or board.turn != my_color():
        return

    # Legal moves from the selected piece to the clicked square.
    # (A promotion gives four of them: one per piece.)
    moves = [m for m in board.legal_moves
             if m.from_square == selected and m.to_square == square]
    piece = board.piece_at(square)

    if square == selected:                        # click again = cancel
        st.session_state.selected = None
    elif moves and moves[0].promotion:            # ask which piece first
        st.session_state.promotion = (selected, square)
    elif moves:                                   # a normal legal move
        board.push(moves[0])
        st.session_state.selected = None
    elif piece and piece.color == my_color():     # select one of my pieces
        st.session_state.selected = square
    else:
        st.session_state.selected = None


def on_promote(piece_type):
    from_square, to_square = st.session_state.promotion
    move = chess.Move(from_square, to_square, promotion=piece_type)
    if move in st.session_state.board.legal_moves:
        st.session_state.board.push(move)
    st.session_state.selected = None
    st.session_state.promotion = None


def can_undo():
    # If you are Black, the first move belongs to the bot.
    needed = 1 if my_color() == chess.WHITE else 2
    return len(st.session_state.board.move_stack) >= needed


def on_undo():
    """Take back moves until it is your turn again (your move + bot reply)."""
    board = st.session_state.board
    if can_undo():
        board.pop()
        while board.turn != my_color():
            board.pop()
    st.session_state.selected = None
    st.session_state.promotion = None


# ---------------------------------------------------------------------------
# Information about the game
# ---------------------------------------------------------------------------

def replay(board):
    """Replay the game to get move names and captured pieces."""
    temp = board.root()  # the starting position
    names, captured = [], {chess.WHITE: [], chess.BLACK: []}

    for move in board.move_stack:
        names.append(temp.san(move))  # e.g. e4, Nf3, O-O
        if temp.is_capture(move):
            if temp.is_en_passant(move):  # the pawn is not on the target square
                victim = chess.Piece(chess.PAWN, not temp.turn)
            else:
                victim = temp.piece_at(move.to_square)
            captured[victim.color].append(victim)
        temp.push(move)

    return names, captured


def status_message(board):
    result = chess_bot.game_result(board)
    if board.is_checkmate():
        winner = chess.WHITE if result == "1-0" else chess.BLACK
        name = "White" if winner == chess.WHITE else "Black"
        who = "you win! 🎉" if winner == my_color() else "the bot wins."
        return f"Checkmate: {name} wins, {who}"
    if board.is_stalemate():
        return "Stalemate: it is a draw."
    if board.is_insufficient_material():
        return "Draw: not enough pieces left to checkmate."
    if board.is_repetition(3):
        return "Draw: the same position happened three times."
    if result:
        return "Draw: fifty moves without a capture or pawn move."

    turn = "Your move." if board.turn == my_color() else "The bot is thinking..."
    return f"Check! {turn}" if board.is_check() else turn


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------

def board_css(board):
    """Colors for the 64 buttons. A button with key "sq_e4" has the CSS
    class "st-key-sq_e4", so we can paint each square separately."""
    selected = st.session_state.selected
    targets = {m.to_square for m in board.legal_moves
               if m.from_square == selected}
    last = board.peek() if board.move_stack else None
    # Looking from your side: White sees rank 1 at the bottom, Black rank 8.
    left_file = 0 if my_color() == chess.WHITE else 7
    bottom_rank = 0 if my_color() == chess.WHITE else 7

    css = """
    .st-key-board { width: min(92vw, 640px); margin: 0 auto; border: 8px solid #6b4226; border-radius: 6px; box-shadow: 0 4px 14px rgba(0,0,0,0.25); overflow: hidden; }
    .st-key-board, .st-key-board [data-testid="stVerticalBlock"] {
        gap: 0 !important; }
    .st-key-board [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important; gap: 0 !important; }  /* phones too */
    .st-key-board [data-testid="stColumn"] {
        min-width: 0 !important; flex: 1 1 0 !important; }
    .st-key-board button {
        position: relative; width: 100%; aspect-ratio: 1; min-height: 0;
        padding: 0 !important; border: none !important;
        border-radius: 0 !important; color: #111 !important; }
    .st-key-board button p {
        font-size: min(11vw, 58px) !important; line-height: 1 !important; }
    .st-key-board button::before, .st-key-board button::after {
        position: absolute; font-size: 10px; color: #333; }
    .st-key-board button::before { top: 1px; left: 2px; }
    .st-key-board button::after { bottom: 1px; right: 2px; }
    """

    if st.session_state.get("fullscreen"):
        # تمام‌صفحه: صفحه روی همه‌چیز میاد، با دکمه خروج که همیشه دیده می‌شه
        css += """
    .st-key-board { position: fixed !important; inset: 0 !important; z-index: 9999 !important;
        width: 100% !important; max-width: none !important; margin: 0 !important;
        background: #1e1e1e !important; border: none !important; border-radius: 0 !important;
        box-shadow: none !important; overflow: auto !important; padding: 16px 0 32px !important; }
    .st-key-board [data-testid="stHorizontalBlock"] { width: min(92vmin, 880px) !important; margin: 0 auto !important; }
    .st-key-board .st-key-fs_exit button { width: auto !important; aspect-ratio: auto !important;
        font-size: 16px !important; padding: 8px 14px !important; margin: 0 0 12px 16px !important;
        border-radius: 8px !important; background: #444 !important; color: #fff !important;
        position: sticky !important; top: 12px !important; z-index: 1 !important; }
    .st-key-board .st-key-fs_exit button p { font-size: 16px !important; line-height: 1.4 !important; }
    """

    for square in chess.SQUARES:
        name = chess.square_name(square)
        file, rank = chess.square_file(square), chess.square_rank(square)
        color = "#f0d9b5" if (file + rank) % 2 else "#b58863"  # light / dark
        if last and square in (last.from_square, last.to_square):
            color = "#cdd26a"                       # last move
        if square in targets:
            color = "#7fc97f"                       # you can move here
        if square == selected:
            color = "#6fa8dc"                       # your selected piece
        if board.is_check() and square == board.king(board.turn):
            color = "#e06666"                       # king in check
        piece = board.piece_at(square)
        if piece:
            url = PIECE_URLS[piece.symbol()]
            css += (f'.st-key-sq_{name} button {{ background: {color} '
                    f'url("{url}") no-repeat center / 88% !important; }}\n')
        else:
            css += f".st-key-sq_{name} button {{ background: {color} !important; }}\n"

        if file == left_file:    # rank number on the left edge
            css += f'.st-key-sq_{name} button::before {{ content: "{rank + 1}"; }}\n'
        if rank == bottom_rank:  # file letter along the bottom
            css += f'.st-key-sq_{name} button::after {{ content: "{name[0]}"; }}\n'

    return f"<style>{css}</style>", targets


def draw_board(board):
    css, targets = board_css(board)
    st.markdown(css, unsafe_allow_html=True)

    ranks, files = list(range(7, -1, -1)), list(range(8))
    if my_color() == chess.BLACK:  # turn the board around
        ranks.reverse()
        files.reverse()

    with st.container(key="board"):
        if st.session_state.get("fullscreen"):
            if st.button("✕ خروج از تمام‌صفحه", key="fs_exit"):
                st.session_state.fullscreen = False
        for rank in ranks:
            for column, file in zip(st.columns(8), files):
                square = chess.square(file, rank)
                piece = board.piece_at(square)
                if piece:
                    label = " "  # مهره با عکس SVG از CSS کشیده می‌شه
                else:
                    label = "•" if square in targets else " "
                column.button(label, key=f"sq_{chess.square_name(square)}",
                              on_click=on_square_click, args=(square,),
                              width="stretch")


def draw_promotion_choice():
    st.write("**Promote your pawn to:**")
    choices = [("Queen", chess.QUEEN), ("Rook", chess.ROOK),
               ("Bishop", chess.BISHOP), ("Knight", chess.KNIGHT)]
    for column, (name, piece_type) in zip(st.columns(4), choices):
        column.button(name, on_click=on_promote, args=(piece_type,),
                      width="stretch")


def draw_info(board):
    names, captured = replay(board)

    st.subheader("Captured pieces")
    for color, label in ((chess.WHITE, "White pieces lost"),
                         (chess.BLACK, "Black pieces lost")):
        pieces = " ".join(piece_img(p) for p in captured[color]) or "none"
        st.markdown(f"{label}: {pieces}", unsafe_allow_html=True)

    st.subheader("Moves")
    lines = []
    for i in range(0, len(names), 2):  # one line per White + Black pair
        lines.append(f"{i // 2 + 1}. " + "  ".join(names[i:i + 2]))
    st.text("\n".join(lines) or "No moves yet.")


# ---------------------------------------------------------------------------
# The page (runs top to bottom after every click)
# ---------------------------------------------------------------------------

st.set_page_config(page_title="Chess Bot", page_icon="♞")
st.title("Play my chess bot")

if "board" not in st.session_state:
    new_game()
    st.session_state.fullscreen = False
board = st.session_state.board

changed_at = MODEL_FILE.stat().st_mtime if MODEL_FILE.exists() else None
evaluate_fn, bot_name = load_bot(changed_at)

with st.sidebar:
    st.radio("Your color", ["White", "Black"], key="color", on_change=new_game)
    depth = st.radio("Difficulty (search depth)", [1, 2, 3 ,4 ,5], index=1,
                     horizontal=True)
    st.button("New game", on_click=new_game, width="stretch")
    st.button("Undo", on_click=on_undo, disabled=not can_undo(),
              width="stretch")
    if st.button("تمام‌صفحه", width="stretch"):
        st.session_state.fullscreen = True
    st.caption(f"Opponent: {bot_name}")

status = st.empty()  # a slot we can fill with the current status
status.info(status_message(board))
if st.session_state.promotion:
    draw_promotion_choice()
draw_board(board)
draw_info(board)

# The bot goes LAST, so your own move is already on screen while it thinks.
if board.turn != my_color() and not chess_bot.game_result(board):
    with st.spinner("The bot is thinking..."):
        time.sleep(0.5)  # a short pause so you can follow the game
        move = chess_bot.choose_move(board.copy(), depth, evaluate_fn)
    board.push(move)
    st.rerun()           # draw the board again with the bot's move
